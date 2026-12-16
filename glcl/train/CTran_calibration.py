"""Train C-Tran with soft targets from a frozen SSGRL model."""

import hydra
import torch
from loguru import logger
from tensorboardX import SummaryWriter
from torch import nn

from glcl.model.CTran import CTranModel
from glcl.model.SSGRL import build_ssgrl, compute_prototype, update_feature
from glcl.utils.checkpoint import load_weights, save_checkpoint
from glcl.utils.dataloader import get_data_loader
from glcl.utils.label_smoothing_glcl import label_smoothing_dynamic
from glcl.utils.metrics import AverageMeter, AveragePrecisionMeter
from glcl.utils.util import (
    get_loss_fn,
    get_lr,
    get_lr_scheduler,
    get_optimizer,
    prepare_env,
)


@hydra.main(version_base=None, config_path="config", config_name="ctran_config")
def main(cfg):
    device = prepare_env(cfg, "CTran")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    opts = cfg.model
    train_loader, val_loader = get_data_loader(cfg)
    if not len(val_loader) or (not cfg.evaluate and not len(train_loader)):
        raise ValueError(
            "No complete batches available. Check the dataset and batch_size."
        )

    pretrained = not opts.resume_model
    model = CTranModel(
        cfg.dataset.class_nums,
        layers=opts.layers,
        heads=opts.heads,
        dropout=opts.dropout,
        pretrained_backbone=pretrained,
    )
    if opts.resume_model:
        _, saved_epoch = load_weights(model, opts.resume_model, cfg, opts.name)
        if not cfg.evaluate and cfg.start_epoch == 0 and saved_epoch is not None:
            cfg.start_epoch = saved_epoch + 1
    model.to(device)
    criterion = get_loss_fn(cfg, reduction="none")
    if cfg.evaluate:
        return validate(model, val_loader, device, criterion, cfg)

    # Freeze the SSGRL parameters. Its positive feature bank still updates each batch.
    auxiliary = build_ssgrl(cfg, train_loader, pretrained=False)
    load_weights(auxiliary, opts.aux_model, cfg, "SSGRL")
    auxiliary.to(device).requires_grad_(False).eval()
    compute_prototype(auxiliary, train_loader, cfg)

    optimizer = get_optimizer(model.parameters(), cfg)
    scheduler = get_lr_scheduler(optimizer, cfg)
    writer = SummaryWriter(f"exp/summary/{cfg.post}")
    best_map = float("-inf")
    try:
        for epoch in range(cfg.start_epoch, cfg.start_epoch + cfg.epochs):
            stats = train(
                model, auxiliary, train_loader, optimizer, criterion, cfg, epoch, device
            )
            scheduler.step()
            metrics = validate(model, val_loader, device, criterion, cfg)
            for key, value in {**stats, **metrics}.items():
                writer.add_scalar(key, value, epoch)
            writer.flush()

            score = metrics["mAP"]
            improved = score > best_map
            best_map = max(best_map, score)
            save_checkpoint(cfg, model, epoch, best_map, improved)
            logger.info("Epoch {} completed. Best mAP {:.5f}", epoch, best_map)
    finally:
        writer.close()


def train(model, auxiliary, train_loader, optimizer, criterion, cfg, epoch, device):
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    opts = cfg.model
    model.train()
    losses = AverageMeter()

    for index, batch in enumerate(train_loader):
        inputs = batch["input"].to(device)
        observed = batch["partial_labels"].float().to(device)
        labels = batch["full_labels"].float().to(device)
        lr = get_lr(optimizer)
        optimizer.zero_grad()
        logits, _, _ = model(inputs, batch["mask"].to(device))
        with torch.no_grad():
            features = auxiliary(inputs, only_feature=True)
            update_feature(auxiliary, features, observed, opts.inter_example_nums)

        if epoch < opts.generate_label_epoch:
            targets = label_smoothing_dynamic(cfg, labels, epoch=epoch)
            loss = criterion(logits, targets).mean()
        else:
            # FELCL and GCL contribute equally within each of the two memories.
            local_i, global_i = auxiliary.label_smoothing(
                labels, auxiliary.pos_feature, features, opts.eps, opts.temperature
            )
            local_p, global_p = auxiliary.label_smoothing(
                labels, auxiliary.prototype, features, opts.eps, opts.temperature
            )
            instance_loss = (
                criterion(logits, local_i) + criterion(logits, global_i)
            ) / 2
            prototype_loss = (
                criterion(logits, local_p) + criterion(logits, global_p)
            ) / 2
            loss = ((instance_loss + prototype_loss) / 2).mean()

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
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
    return dict(Loss=losses.avg, LR=lr)


@torch.no_grad()
def validate(model, val_loader, device, criterion, cfg):
    model.eval()
    meter = AveragePrecisionMeter()
    losses = AverageMeter()
    for batch in val_loader:
        inputs = batch["input"].to(device)
        target = (batch["partial_labels"] > 0).float().to(device)
        logits = model(inputs, batch["mask"].to(device))[0]
        losses.update(criterion(logits, target).mean().item(), inputs.size(0))
        meter.add(logits, target)
    metrics = meter.summary()
    metrics["Val_Loss"] = losses.avg
    logger.info("Validation {}", metrics)
    return metrics


if __name__ == "__main__":
    main()
