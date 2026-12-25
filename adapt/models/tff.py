
from __future__ import annotations

import torch
import torch.nn as nn


class TemporalFeatureFusion(nn.Module):

    def __init__(
        self,
        seq_len: int = 16,
        embed_dim: int = 384,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        head_dim: int = 128,
        head_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        # Built one by one, because nn.TransformerEncoder deep-copies one layer and all would start with equal weights.
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                embed_dim, num_heads, int(embed_dim * mlp_ratio), dropout, "gelu", batch_first=True, norm_first=True
            )
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, head_dim)
        self.head_dropout = nn.Dropout(head_dropout)
        self.fc2 = nn.Linear(head_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] + 1 != self.pos_embed.shape[1]:
            raise ValueError(f"Expected {self.pos_embed.shape[1] - 1} frames, got {x.shape[1]}")
        h = torch.cat([self.cls_token.expand(x.shape[0], -1, -1).to(x.dtype), x], dim=1) + self.pos_embed
        for layer in self.layers:
            h = layer(h)
        cls = self.norm(h)[:, 0]
        return self.fc2(self.head_dropout(torch.relu(self.fc1(cls)))).squeeze(-1)

    def head_weights(self) -> list[torch.Tensor]:
        return [self.fc1.weight, self.fc2.weight]
