
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_frequency_weights(labels: list[int]) -> tuple[float, float]:
    """w_c = M / (2 n_c), from the training labels."""
    counts = [labels.count(0), labels.count(1)]
    if min(counts) == 0:
        raise ValueError(f"Both classes are needed to compute class weights, got counts {counts}")
    return len(labels) / (2 * counts[0]), len(labels) / (2 * counts[1])


class CompositeIntentLoss(nn.Module):

    def __init__(self, class_weights: tuple[float, float], mu: float = 1e-3) -> None:
        super().__init__()
        self.mu = mu
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))

    def forward(
        self, logit: torch.Tensor, target: torch.Tensor, head_weights: list[torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type=logit.device.type, enabled=False):
            target = target.float()
            weight = self.class_weights[target.long()]
            # reduction="mean" divides by B, not by the sum of the weights, as Eq. 26 does.
            intent = F.binary_cross_entropy_with_logits(logit.float(), target, weight=weight, reduction="mean")
            reg = sum(w.float().pow(2).sum() for w in head_weights)
            return {"loss": intent + self.mu * reg, "intent": intent, "reg": reg}
