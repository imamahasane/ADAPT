
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from adapt.models.cmga import CMGA
from adapt.models.mfe import MotionFeatureEncoder
from adapt.models.scma import SparseCrossModalAttention
from adapt.models.tff import TemporalFeatureFusion
from adapt.models.vfe import VISUAL_MODALITIES, VisualFeatureEncoder


class ADAPT(nn.Module):
    def __init__(self, vfe: dict, cmga: dict, mfe: dict, scma: dict, tff: dict, seq_len: int = 16) -> None:
        super().__init__()
        self.vfe = VisualFeatureEncoder(**vfe)
        self.cmga = CMGA(**cmga)
        self.mfe = MotionFeatureEncoder(seq_len=seq_len, **mfe)
        self.scma = SparseCrossModalAttention(**scma)
        self.tff = TemporalFeatureFusion(seq_len=seq_len, **tff)

    def set_stage(self, stage: int) -> None:
        self.vfe.set_stage(stage)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        features = self.vfe({name: batch[name] for name in VISUAL_MODALITIES})
        fl, fg, gate = self.cmga(features)
        fm = self.mfe(batch["speed"], batch["bbox"], batch["pose"])
        fused, attention = self.scma(fl, fg, fm)
        logit = self.tff(fused).float()
        return {
            "logit": logit,
            "prob": torch.sigmoid(logit),
            "routing_gate": gate,
            "scma_mask": attention["mask"],
            "scma_attention": attention["attention"],
        }


def build_model(cfg: dict[str, Any], load_pretrained: bool = True) -> ADAPT:

    model_cfg = {k: dict(v) for k, v in cfg["model"].items()}
    if not load_pretrained:
        model_cfg["vfe"].update(pretrained=False, checkpoint_path=None)
    return ADAPT(**model_cfg, seq_len=cfg["data"]["observation_len"])
