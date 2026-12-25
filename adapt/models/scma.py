
from __future__ import annotations

import torch
import torch.nn as nn


class SparseCrossModalAttention(nn.Module):

    num_streams = 3

    def __init__(self, in_dim: int = 256, proj_dim: int = 128, top_k: int = 2) -> None:
        super().__init__()
        if not 1 <= top_k <= self.num_streams:
            raise ValueError(f"top_k must be in [1, {self.num_streams}], got {top_k}")
        self.top_k = top_k
        self.scale = proj_dim**-0.5
        self.q, self.k, self.v = (
            nn.ModuleList(nn.Linear(in_dim, proj_dim, bias=False) for _ in range(self.num_streams)) for _ in range(3)
        )

    def forward(
        self, fl: torch.Tensor, fg: torch.Tensor, fm: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        streams = (fl, fg, fm)

        def project(layers: nn.ModuleList) -> torch.Tensor:
            """Each stream has its own projection. Result: [B, N, 3, d_p]."""
            return torch.stack([layer(x) for layer, x in zip(layers, streams, strict=True)], dim=2)

        q, k, v = project(self.q), project(self.k), project(self.v)

        with torch.autocast(device_type=q.device.type, enabled=False):  # dot products can overflow fp16
            scores = q.float() @ k.float().transpose(-1, -2) * self.scale  # [B, N, 3, 3]
            keep = scores.topk(self.top_k, dim=-1).indices
            mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, keep, True)
            attention = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
            fused = (attention @ v.float()).flatten(2)  # [B, N, 3 * d_p]
        return fused, {"scores": scores, "mask": mask, "attention": attention}
