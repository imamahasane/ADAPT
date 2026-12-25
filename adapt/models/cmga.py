
from __future__ import annotations

import torch
import torch.nn as nn


class CMGCA(nn.Module):

    def __init__(self, channels: int = 256, reduction: int = 16) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, target: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        descriptor = guide.mean(dim=(2, 3)) + guide.amax(dim=(2, 3))
        return target * self.mlp(descriptor)[:, :, None, None]


class CMGSA(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=3, padding=1)

    def forward(self, target: torch.Tensor, guide: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        descriptor = torch.cat([guide.mean(dim=1, keepdim=True), guide.amax(dim=1, keepdim=True)], dim=1)
        return target * torch.sigmoid(self.conv(descriptor)) + residual


def _conv_bn_relu(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class CMGAF(nn.Module):

    def __init__(self, channels: int = 256) -> None:
        super().__init__()
        self.additive = _conv_bn_relu(channels, channels // 2)
        self.multiplicative = _conv_bn_relu(channels, channels // 2)

    def forward(self, fi: torch.Tensor, fj: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.additive(fi + fj), self.multiplicative(fi * fj)], dim=1)


class CMGAPair(nn.Module):

    def __init__(self, channels: int = 256, reduction: int = 16) -> None:
        super().__init__()
        self.channel = CMGCA(channels, reduction)
        self.spatial = CMGSA()
        self.fusion = CMGAF(channels)

    def forward(self, fi: torch.Tensor, fj: torch.Tensor) -> torch.Tensor:
        fi_ch, fj_ch = self.channel(fi, fj), self.channel(fj, fi)
        fi_sp, fj_sp = self.spatial(fi_ch, fj_ch, fi), self.spatial(fj_ch, fi_ch, fj)
        return self.fusion(fi_sp, fj_sp)


class CMGA(nn.Module):

    def __init__(self, channels: int = 256, reduction: int = 16, routing: str = "adaptive") -> None:
        super().__init__()
        if routing not in ("adaptive", "fixed"):
            raise ValueError(f"Unknown routing '{routing}'")
        self.routing = routing
        self.local_pair = CMGAPair(channels, reduction)
        self.global_pair = CMGAPair(channels, reduction)
        self.gate = nn.Linear(2 * channels, 2, bias=False) if routing == "adaptive" else None
        self.out_proj = nn.Linear(channels, channels, bias=False)

    def forward(self, feats: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n = feats["rgb"].shape[:2]
        flat = {k: v.flatten(0, 1) for k, v in feats.items()}
        f_local = self.local_pair(flat["rgb"], flat["local_depth"]).mean(dim=(2, 3))
        f_global = self.global_pair(flat["global_semantic"], flat["global_depth"]).mean(dim=(2, 3))

        if self.gate is None:
            g = f_local.new_full((b * n, 2), 0.5)
        else:
            g = torch.softmax(self.gate(torch.cat([f_local, f_global], dim=-1)).float(), dim=-1)
        fl = self.out_proj(g[:, :1] * f_local + g[:, 1:] * f_global)
        fg = f_local + f_global
        return fl.unflatten(0, (b, n)), fg.unflatten(0, (b, n)), g.unflatten(0, (b, n))
