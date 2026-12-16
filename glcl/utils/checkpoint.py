"""Checkpoint I/O for the three GLCL training entries."""

from pathlib import Path
from shutil import copyfile

import torch
from loguru import logger


def load_weights(model, path, cfg, model_name):
    """Load model weights and return any SGRE moving averages and saved epoch."""
    checkpoint = torch.load(path, map_location="cpu")
    for key, expected in (
        ("model_name", model_name),
        ("dataset", cfg.dataset.name),
        ("calibration_variant", "glcl"),
    ):
        if key in checkpoint and checkpoint[key] != expected:
            raise ValueError(f"{path} has {key}={checkpoint[key]}, expected {expected}")
    state = {
        k.removeprefix("module."): v
        for k, v in checkpoint.get("state_dict", checkpoint).items()
    }
    # Earlier SSGRL checkpoints can contain unused target-generator layers.
    expected_keys = model.state_dict().keys()
    unused = [
        key
        for key in state
        if key.startswith("label_smoothing.") and key not in expected_keys
    ]
    if unused:
        logger.warning("Ignoring {} obsolete target-generator tensors", len(unused))
        for key in unused:
            del state[key]
    model.load_state_dict(state, strict=True)
    ema = checkpoint.get("ema_state_dict")
    if ema is not None:
        ema = {k.removeprefix("module."): v for k, v in ema.items()}
    return ema, checkpoint.get("epoch")


def save_checkpoint(cfg, model, epoch, best_map, improved, ema=None):
    directory = Path(cfg.save_path) / cfg.post
    directory.mkdir(parents=True, exist_ok=True)
    state = dict(
        epoch=epoch,
        state_dict=model.state_dict(),
        best_mAP=best_map,
        model_name=cfg.model.name,
        dataset=cfg.dataset.name,
        calibration_variant="glcl",
    )
    if ema is not None:
        state["ema_state_dict"] = ema.shadow
    path = directory / (
        f"checkpoint_epoch_{epoch}.pth"
        if cfg.save_all_checkpoints
        else "checkpoint_last.pth"
    )
    torch.save(state, path)
    if improved:
        copyfile(path, directory / "checkpoint_best.pth")
