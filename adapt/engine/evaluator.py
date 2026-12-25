from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from adapt.losses.intent_loss import CompositeIntentLoss
from adapt.models.adapt import ADAPT


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def autocast(device: torch.device, enabled: bool) -> torch.autocast:
    
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


@torch.inference_mode()
def predict(
    model: ADAPT, loader: DataLoader, device: torch.device, amp: bool, criterion: CompositeIntentLoss | None = None
) -> dict[str, Any]:
   
    was_training = model.training
    model.eval()
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("index", "prob", "label", "mask", "attention", "gate")}
    loss_sum, count = 0.0, 0
    for batch in loader:
        batch = to_device(batch, device)
        with autocast(device, amp):
            out = model(batch)
        if criterion is not None:
            loss = criterion(out["logit"], batch["label"], model.tff.head_weights())["loss"]
            loss_sum, count = loss_sum + loss.item() * len(batch["label"]), count + len(batch["label"])
        for key, value in (
            ("index", batch["index"]),
            ("prob", out["prob"]),
            ("label", batch["label"]),
            ("mask", out["scma_mask"]),
            ("attention", out["scma_attention"]),
            ("gate", out["routing_gate"]),
        ):
            parts[key].append(value.cpu().numpy())
    model.train(was_training)
    result: dict[str, Any] = {k: np.concatenate(v) for k, v in parts.items()}
    result["label"] = result["label"].astype(int)
    if criterion is not None:
        result["loss"] = loss_sum / count
    return result
