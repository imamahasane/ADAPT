
from __future__ import annotations

import torch
import torch.nn as nn


def _mamba_layer(implementation: str, **kwargs) -> nn.Module:
    if implementation == "official":
        try:
            from mamba_ssm import Mamba
        except ImportError as exc:
            raise ImportError(
                "model.mfe.implementation is 'official' but mamba-ssm cannot be imported "
                f"({exc}). Install it as described in docs/KAGGLE.md. The code does not fall back to another encoder."
            ) from exc
        return Mamba(**kwargs)
    if implementation == "reference":
        from adapt.models.mamba_reference import ReferenceMamba

        return ReferenceMamba(**kwargs)
    raise ValueError(f"Unknown Mamba implementation '{implementation}'")


class MotionFeatureEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int = 41,
        model_dim: int = 256,
        n_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        implementation: str = "official",
        encoder: str = "mamba",
        seq_len: int = 16,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.encoder = encoder
        self.embed = nn.Linear(input_dim, model_dim, bias=False)
        self.embed_norm = nn.LayerNorm(model_dim)
        if encoder == "mamba":
            self.layers = nn.ModuleList(
                _mamba_layer(implementation, d_model=model_dim, d_state=d_state, d_conv=d_conv, expand=expand)
                for _ in range(n_layers)
            )
        elif encoder == "transformer":
            self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, model_dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            self.layers = nn.ModuleList(
                nn.TransformerEncoderLayer(model_dim, 8, 4 * model_dim, 0.1, "gelu", batch_first=True, norm_first=True)
                for _ in range(n_layers)
            )
        else:
            raise ValueError(f"Unknown motion encoder '{encoder}'")
        self.out_norm = nn.LayerNorm(model_dim)

    def forward(self, speed: torch.Tensor, bbox: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        motion = torch.cat([speed, bbox, pose], dim=-1)
        if motion.shape[-1] != self.input_dim:
            raise ValueError(f"Motion vector has {motion.shape[-1]} values, expected {self.input_dim}")
        h = self.embed_norm(self.embed(motion))
        if self.encoder == "transformer":
            h = h + self.pos_embed
            for layer in self.layers:
                h = layer(h)
        else:
            for layer in self.layers:
                h = layer(h) + h
        return self.out_norm(h)
