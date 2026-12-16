"""Train GLCL jointly with the SSGRL recognition network."""

from pathlib import Path

import hydra
import numpy as np
import torch
from loguru import logger
from tensorboardX import SummaryWriter

from glcl.model.SSGRL import build_ssgrl, compute_prototype, update_feature
from glcl.utils.checkpoint import load_weights, save_checkpoint
from glcl.utils.dataloader import get_data_loader
from glcl.utils.label_smoothing_glcl import label_smoothing_dynamic
from glcl.utils.loss import InstanceContrastiveLoss
from glcl.utils.metrics import AverageMeter, AveragePrecisionMeter
from glcl.utils.util import (
    get_loss_fn,
    get_lr,
    get_lr_scheduler,
    get_optimizer,
    prepare_env,
)


@hydra.main(version_base=None, config_path="config", config_name="config")
def main(cfg):
    device = prepare_env(cfg, "SSGRL")
    opts = cfg.model
    train_loader, val_loader = get_data_loader(cfg)
    if not len(val_loader) or (not cfg.evaluate and not len(train_loader)):
        raise ValueError(
            "No complete batches available. Check the dataset and batch_size."
        )

    pretrained = not opts.resume_model
    model = build_ssgrl(cfg, train_loader, pretrained=pretrained)
    if opts.resume_model:
        _, saved_epoch = load_weights(model, opts.resume_model, cfg, opts.name)
        if not cfg.evaluate and cfg.start_epoch == 0 and saved_epoch is not None:
            cfg.start_epoch = saved_epoch + 1
    model.to(device)
    criterion = get_loss_fn(cfg)
    if cfg.evaluate:
        return validate(model, val_loader, device, criterion, cfg)

    contrastive = InstanceContrastiveLoss(
        cfg.batch_size, reduce=True, size_average=True
    )

    optimizer = get_optimizer(model.parameters(), cfg)
    scheduler = get_lr_scheduler(optimizer, cfg)
    writer = SummaryWriter(f"exp/summary/{cfg.post}")
    best_map = float("-inf")
    try:
        for epoch in range(cfg.start_epoch, cfg.start_epoch + cfg.epochs):
            if (
                epoch >= opts.generate_label_epoch
                and epoch % opts.compute_prototype_epoch == 0
                and (epoch == opts.generate_label_epoch or opts.use_recompute_prototype)
            ):
                logger.info("Recomputing class prototypes at epoch {}", epoch)
                compute_prototype(model, train_loader, cfg)
            stats = train(
                model,
                contrastive,
                train_loader,
                optimizer,
                criterion,
                cfg,
                epoch,
                device,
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


def train(model, contrastive, train_loader, optimizer, criterion, cfg, epoch, device):
    opts = cfg.model
    model.train()
    losses = AverageMeter()
    base_losses, contrastive_losses = AverageMeter(), AverageMeter()

    for index, batch in enumerate(train_loader):
        inputs = batch["input"].to(device)
        observed = batch["partial_labels"].float().to(device)
        labels = batch["full_labels"].float().to(device)
        lr = get_lr(optimizer)
        optimizer.zero_grad()
        logits, features = model(inputs)
        update_feature(model, features, observed, opts.inter_example_nums)

        if epoch < opts.generate_label_epoch:
            targets = label_smoothing_dynamic(cfg, labels, epoch=epoch)
            base_loss = criterion(logits, targets).mean()
        else:
            # FELCL and GCL contribute equally within each of the two memories.
            local_i, global_i = model.label_smoothing(
                labels, model.pos_feature, features, opts.eps, opts.temperature
            )
            local_p, global_p = model.label_smoothing(
                labels, model.prototype, features, opts.eps, opts.temperature
            )
            instance_loss = (
                criterion(logits, local_i) + criterion(logits, global_i)
            ) / 2
            prototype_loss = (
                criterion(logits, local_p) + criterion(logits, global_p)
            ) / 2
            base_loss = ((instance_loss + prototype_loss) / 2).mean()

        extra = opts.inter_distance_weight * contrastive(features, observed)
        if epoch == 0:
            extra = extra * index / len(train_loader)
        loss = base_loss + extra
        base_losses.update(base_loss.item(), inputs.size(0))
        contrastive_losses.update(extra.item(), inputs.size(0))

        loss.backward()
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
    return dict(
        Loss=losses.avg,
        LR=lr,
        Loss_Base=base_losses.avg,
        Loss_Plus=contrastive_losses.avg,
    )


@torch.no_grad()
def validate(model, val_loader, device, criterion, cfg):
    model.eval()
    meter = AveragePrecisionMeter()
    losses = AverageMeter()
    full_targets = []
    for batch in val_loader:
        inputs = batch["input"].to(device)
        target = (batch["partial_labels"] > 0).float().to(device)
        logits = model(inputs)[0]
        losses.update(criterion(logits, target).mean().item(), inputs.size(0))
        if cfg.evaluate:
            full_targets.append((batch["full_labels"] > 0).long().cpu())
        meter.add(logits, target)
    metrics = meter.summary()
    metrics["Val_Loss"] = losses.avg
    if cfg.evaluate:
        directory = Path("exp/output")
        directory.mkdir(parents=True, exist_ok=True)
        scores, _ = meter.tensors()
        np.savez(
            directory / f"{cfg.post}.npz",
            probs=scores.sigmoid().numpy(),
            targets=torch.cat(full_targets).numpy(),
        )
    logger.info("Validation {}", metrics)
    return metrics


if __name__ == "__main__":
    main()
