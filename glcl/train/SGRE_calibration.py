"""Train SGRE with GLCL supervision on both prediction heads."""

from contextlib import contextmanager
from types import SimpleNamespace

import hydra
import torch
from loguru import logger
from tensorboardX import SummaryWriter
from torch import nn

from glcl.model.factory import create_model
from glcl.model.SSGRL import build_ssgrl, compute_prototype, update_feature
from glcl.utils.checkpoint import load_weights, save_checkpoint
from glcl.utils.dataloader import get_data_loader
from glcl.utils.label_smoothing_glcl import label_smoothing_dynamic
from glcl.utils.metrics import AverageMeter, AveragePrecisionMeter, Compute_mAP_VOC2012
from glcl.utils.util import (
    get_loss_fn,
    get_lr,
    get_lr_scheduler,
    get_optimizer,
    prepare_env,
)


class EMA:
    """Track trainable SGRE parameters while sharing the model's running buffers."""

    def __init__(self, model, saved=None, decay=0.9997):
        self.decay = decay
        self.params = {
            name: p for name, p in model.named_parameters() if p.requires_grad
        }
        self.shadow = {}
        for name, param in self.params.items():
            value = param if saved is None else saved[name]
            if value.shape != param.shape:
                raise ValueError(f"Incompatible EMA parameter {name}")
            self.shadow[name] = value.detach().to(param.device).clone()

    @torch.no_grad()
    def update(self):
        for name, param in self.params.items():
            self.shadow[name] = (1 - self.decay) * param + self.decay * self.shadow[
                name
            ]

    @contextmanager
    def applied(self):
        originals = {name: param.data for name, param in self.params.items()}
        try:
            for name, param in self.params.items():
                param.data = self.shadow[name]
            yield
        finally:
            for name, param in self.params.items():
                param.data = originals[name]


class _GLCLAuxiliaryRunner(nn.Module):
    """Replicate the full feature banks; split only examples across GPUs."""

    def __init__(self, auxiliary):
        super().__init__()
        self.auxiliary = auxiliary

    def forward(self, inputs, features=None, epsilon=None, temperature=None):
        with torch.no_grad():
            if features is None:
                return self.auxiliary(inputs, only_feature=True)
            local_i, global_i = self.auxiliary.label_smoothing(
                inputs, self.auxiliary.pos_feature, features, epsilon, temperature
            )
            local_p, global_p = self.auxiliary.label_smoothing(
                inputs, self.auxiliary.prototype, features, epsilon, temperature
            )
            return local_i, global_i, local_p, global_p


@hydra.main(version_base=None, config_path="config", config_name="sgre_config")
def main(cfg):
    device = prepare_env(cfg, "SGRE")
    opts = cfg.model
    train_loader, val_loader = get_data_loader(cfg)
    if not len(val_loader) or (not cfg.evaluate and not len(train_loader)):
        raise ValueError(
            "No complete batches available. Check the dataset and batch_size."
        )

    pretrained = not opts.resume_model
    model = create_model(
        opts.name,
        cfg=SimpleNamespace(**opts, num_classes=cfg.dataset.class_nums),
        pretrained=pretrained,
    )
    saved_ema = None
    if opts.resume_model:
        saved_ema, saved_epoch = load_weights(model, opts.resume_model, cfg, opts.name)
        if not cfg.evaluate and cfg.start_epoch == 0 and saved_epoch is not None:
            cfg.start_epoch = saved_epoch + 1
    model.to(device)
    criterion = get_loss_fn(cfg)
    ema = EMA(model, saved_ema, decay=cfg.ema_decay)
    del saved_ema
    if cfg.evaluate:
        return validate(model, val_loader, device, criterion, cfg, ema)

    # Freeze the SSGRL parameters. Its positive feature bank still updates each batch.
    auxiliary = build_ssgrl(cfg, train_loader, pretrained=False)
    load_weights(auxiliary, opts.aux_model, cfg, "SSGRL")
    auxiliary.to(device).requires_grad_(False).eval()
    if auxiliary.prototype.abs().sum().item() < 1e-6:
        compute_prototype(auxiliary, train_loader, cfg)
    runner = model
    auxiliary_runner = _GLCLAuxiliaryRunner(auxiliary)
    if torch.cuda.device_count() > 1:
        runner = nn.DataParallel(model)
        auxiliary_runner = nn.DataParallel(auxiliary_runner)

    optimizer = get_optimizer(model.parameters(), cfg)
    scheduler = get_lr_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))
    writer = SummaryWriter(f"exp/summary/{cfg.post}")
    best_map = float("-inf")
    try:
        for epoch in range(cfg.start_epoch, cfg.start_epoch + cfg.epochs):
            stats = train(
                runner,
                auxiliary,
                auxiliary_runner,
                ema,
                train_loader,
                optimizer,
                criterion,
                cfg,
                epoch,
                device,
                scheduler,
            )
            metrics = validate(model, val_loader, device, criterion, cfg, ema)
            for key, value in {**stats, **metrics}.items():
                writer.add_scalar(key, value, epoch)
            writer.flush()

            score = metrics["ema_mAP"]
            improved = score > best_map
            best_map = max(best_map, score)
            save_checkpoint(cfg, model, epoch, best_map, improved, ema)
            logger.info("Epoch {} completed. Best EMA mAP {:.5f}", epoch, best_map)
    finally:
        writer.close()


def train(
    runner,
    auxiliary,
    auxiliary_runner,
    ema,
    train_loader,
    optimizer,
    criterion,
    cfg,
    epoch,
    device,
    scheduler,
):
    opts = cfg.model
    runner.train()
    losses = AverageMeter()
    main_losses, aux_losses = AverageMeter(), AverageMeter()

    for index, batch in enumerate(train_loader):
        inputs = batch["input"].to(device)
        observed = batch["partial_labels"].float().to(device)
        labels = batch["full_labels"].float().to(device)
        lr = get_lr(optimizer)
        optimizer.zero_grad()

        with torch.no_grad():
            features = auxiliary_runner(inputs)
            # Update once on the primary device before replicating the memories.
            update_feature(auxiliary, features, observed, opts.inter_example_nums)
            if epoch < opts.generate_label_epoch:
                targets = (label_smoothing_dynamic(cfg, labels, epoch=epoch),)
            else:
                local_i, global_i, local_p, global_p = auxiliary_runner(
                    labels, features, opts.eps, opts.temperature
                )
                targets = (local_i, local_p, global_i, global_p)

        outputs = runner(inputs)
        main_loss = torch.stack(
            [criterion(outputs["logits"], t) for t in targets]
        ).mean()
        aux_loss = torch.stack(
            [criterion(outputs["logits1"], t) for t in targets]
        ).mean()
        loss = main_loss + opts.lamda * aux_loss
        main_losses.update(main_loss.item(), inputs.size(0))
        aux_losses.update(aux_loss.item(), inputs.size(0))

        loss.backward()
        optimizer.step()
        scheduler.step()
        ema.update()
        losses.update(loss.item(), inputs.size(0))
        if index % cfg.print_freq == 0:
            logger.info(
                "Epoch {} batch {}/{} loss {:.5f} LR {:.3g}",
                epoch,
                index,
                len(train_loader),
                losses.avg,
                lr,
            )
    return dict(
        Loss=losses.avg, LR=lr, Loss_Main=main_losses.avg, Loss_Aux=aux_losses.avg
    )


@torch.no_grad()
def validate(model, val_loader, device, criterion, cfg, ema):
    model.eval()
    meter = AveragePrecisionMeter()
    losses = AverageMeter()
    raw_scores = []
    for batch in val_loader:
        inputs = batch["input"].to(device)
        target = (batch["full_labels"] > 0).float().to(device)
        logits = model(inputs)["logits"]
        losses.update(criterion(logits, target).mean().item(), inputs.size(0))
        raw_scores.append(logits.cpu())
        with ema.applied():
            logits = model(inputs)["logits"]
        meter.add(logits, target)
    metrics = meter.summary()
    metrics["Val_Loss"] = losses.avg
    # Report calibration on EMA predictions. Retain raw mAP for comparison.
    metrics["ema_mAP"] = metrics["mAP"]
    targets = torch.cat(meter.targets)
    raw = torch.cat((torch.cat(raw_scores), targets.float()), dim=1).numpy()
    metrics["mAP"] = float(Compute_mAP_VOC2012(raw, targets.size(1)))
    logger.info("Validation {}", metrics)
    return metrics


if __name__ == "__main__":
    main()
