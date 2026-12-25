
from __future__ import annotations

import math
import re
from typing import Any

import torch

from adapt.models.adapt import ADAPT


def backbone_depth(name: str, blocks_per_stage: list[int]) -> int:

    if name.startswith("norm."):
        return 0
    match = re.match(r"layers\.(\d+)\.(?:blocks\.(\d+)|downsample)\.", name)
    if not match:
        raise ValueError(f"Cannot place backbone parameter '{name}'")
    stage, block = int(match.group(1)), int(match.group(2) or 0)  # a stage's downsampling goes with its first block
    return sum(blocks_per_stage[stage:]) - block - 1


def build_optimizer(model: ADAPT, cfg: dict[str, Any]) -> torch.optim.AdamW:

    train = cfg["train"]
    blocks = [len(layer.blocks) for layer in model.vfe.backbone.layers]
    groups: dict[tuple[str, bool], dict[str, Any]] = {}

    def add(name: str, param: torch.nn.Parameter, lr: float) -> None:
        exempt = getattr(param, "_no_weight_decay", False)  # set by the official Mamba module on A_log and D
        key = (name + ("/no_decay" if exempt else ""), exempt)
        decay = 0.0 if exempt else train["weight_decay"]
        groups.setdefault(key, {"params": [], "lr": lr, "weight_decay": decay, "name": key[0]})["params"].append(param)

    for name, param in model.named_parameters():
        if not name.startswith("vfe.backbone."):
            add("new_modules", param, train["lr"])
            continue
        name = name.removeprefix("vfe.backbone.")
        if name.startswith(("layers.2.", "layers.3.", "norm.")):
            depth = backbone_depth(name, blocks)
            add(f"backbone/depth{depth}", param, train["backbone_lr"] * train["layer_decay"] ** depth)
    return torch.optim.AdamW(groups.values())


def warmup_cosine(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_fraction: float):
    warmup = max(1, round(total_steps * warmup_fraction))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: warmup_cosine(step, total_steps, warmup))
