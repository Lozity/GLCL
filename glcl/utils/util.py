"""Run configuration and optimization helpers for GLCL."""

import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from omegaconf import OmegaConf


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_env(cfg, name):
    options = cfg.model
    if name != options.name:
        raise ValueError(f"Use the {options.name} training entry for this model.")
    if cfg.evaluate and not options.resume_model:
        raise ValueError(
            "Evaluation requires model.resume_model=/path/to/checkpoint.pth"
        )
    if not cfg.evaluate and name != "SSGRL" and not options.aux_model:
        raise ValueError(
            "Training requires model.aux_model=/path/to/ssgrl/checkpoint_best.pth"
        )
    for path in (
        options.resume_model,
        options.get("aux_model") if not cfg.evaluate else None,
    ):
        if path and not Path(path).is_file():
            raise FileNotFoundError(path)
    setup_seed(cfg.seed)
    if not cfg.post:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        cfg.post = f"{name}_{cfg.dataset.name}_glcl_{cfg.seed}_{stamp}"
    logger.add(f"exp/log/{cfg.post}.log")
    logger.info("Run {}\n{}", cfg.post, OmegaConf.to_yaml(cfg, resolve=True))
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_optimizer(params, cfg):
    optimizers = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}
    return optimizers[cfg.optimizer](
        (p for p in params if p.requires_grad), lr=cfg.lr, weight_decay=cfg.weight_decay
    )


def get_lr_scheduler(optimizer, cfg, steps_per_epoch=None):
    if cfg.lr_scheduler == "StepLR" and steps_per_epoch is None:
        return torch.optim.lr_scheduler.StepLR(
            optimizer, cfg.step_epoch, gamma=cfg.gamma
        )
    if cfg.lr_scheduler == "OneCycleLR" and steps_per_epoch is not None:
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.lr,
            steps_per_epoch=steps_per_epoch,
            epochs=cfg.max_epochs,
            pct_start=cfg.pct_start,
        )
    raise ValueError(f"Unexpected scheduler {cfg.lr_scheduler} for {cfg.model.name}")


def get_loss_fn(cfg, reduction="mean"):
    if cfg.model.loss != "bce":
        raise ValueError("GLCL requires loss=bce")
    return torch.nn.BCEWithLogitsLoss(reduction=reduction)


def get_lr(optimizer):
    return optimizer.param_groups[0]["lr"]
