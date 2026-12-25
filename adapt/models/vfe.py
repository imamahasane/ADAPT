
from __future__ import annotations

from pathlib import Path

import timm
import torch
import torch.nn as nn

VISUAL_MODALITIES = ("rgb", "local_depth", "global_semantic", "global_depth")

# Stage index -> stage is trainable in fine-tuning stage 2. Swin stages 1-2 are layers.0-1 in timm.
_TRAINABLE_PREFIXES = ("layers.2.", "layers.3.", "norm.")


class VisualFeatureEncoder(nn.Module):
    """[B, N, 3, 256, 256] per modality -> [B, N, 256, 8, 8] per modality (Eq. 2-3)."""

    def __init__(
        self,
        model_name: str = "swinv2_tiny_window16_256",
        out_dim: int = 256,
        pretrained: bool = True,
        checkpoint_path: str | None = None,
        drop_path_rate: float = 0.1,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
       
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained and not checkpoint_path,
            num_classes=0,
            global_pool="",
            drop_path_rate=drop_path_rate,
        )
        self.feature_dim = self.backbone.num_features
        if checkpoint_path:
            self._load_backbone(Path(checkpoint_path))
        self.proj = nn.Sequential(
            nn.Conv2d(self.feature_dim, out_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
        )
        if grad_checkpointing:
            for layer in self.backbone.layers[2:]:
                layer.grad_checkpointing = True
        self.stage = 1
        self.set_stage(1)

    def _load_backbone(self, path: Path) -> None:
        
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(path))
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
            state = state.get("model", state)
        state = timm.models.swin_transformer_v2.checkpoint_filter_fn(state, self.backbone)
        state = {k: v for k, v in state.items() if not k.startswith("head.")}
        missing, unexpected = self.backbone.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"{path} does not match the backbone. missing={missing[:5]} unexpected={unexpected[:5]}")

    def set_stage(self, stage: int) -> None:
        """Stage 1 freezes the backbone; stage 2 trains its last two hierarchical stages (Sec. 2.6)."""
        if stage not in (1, 2):
            raise ValueError(f"Unknown fine-tuning stage {stage}")
        self.stage = stage
        for name, param in self.backbone.named_parameters():
            param.requires_grad = stage == 2 and name.startswith(_TRAINABLE_PREFIXES)
        self.train(self.training)

    def train(self, mode: bool = True) -> VisualFeatureEncoder:
       
        super().train(mode)
        self.backbone.eval()
        if mode and self.stage == 2:
            for layer in self.backbone.layers[2:]:
                layer.train()
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """[M, 3, H, W] -> [M, 256, H/32, W/32]."""
        feats = self.backbone.forward_features(x)  # timm Swin-V2 returns channels last: [M, h, w, 768]
        if feats.ndim != 4 or feats.shape[-1] != self.feature_dim:
            raise RuntimeError(f"Expected [M, h, w, {self.feature_dim}] from the backbone, got {tuple(feats.shape)}")
        return self.proj(feats.permute(0, 3, 1, 2).contiguous())

    def forward(self, images: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # One pass per modality keeps BatchNorm statistics as in Eq. 2 and peak memory low.
        out = {}
        for name in VISUAL_MODALITIES:
            x = images[name]
            b, n = x.shape[:2]
            feats = self.encode(x.flatten(0, 1))
            out[name] = feats.unflatten(0, (b, n))
        return out
