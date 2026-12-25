from itertools import pairwise

import pytest

from adapt.engine.optim import backbone_depth, build_optimizer, warmup_cosine
from adapt.models import build_model


def test_schedule():
    total, warmup = 1000, 50
    lrs = [warmup_cosine(s, total, warmup) for s in range(total)]
    assert lrs[0] == pytest.approx(1 / 50) and lrs[49] == 1.0 and max(lrs) == 1.0
    assert all(a < b for a, b in pairwise(lrs[:50]))
    assert all(a >= b for a, b in pairwise(lrs[50:]))
    assert lrs[525] == pytest.approx(0.5) and warmup_cosine(total, total, warmup) == pytest.approx(0)


def test_backbone_depth():
    blocks = [2, 2, 6, 2]
    names = [
        "norm.weight",
        "layers.3.blocks.1.x",
        "layers.3.blocks.0.x",
        "layers.3.downsample.x",
        "layers.2.blocks.5.x",
        "layers.2.blocks.0.x",
    ]
    assert [backbone_depth(n, blocks) for n in names] == [0, 0, 1, 1, 2, 7]


def test_parameter_groups(cfg):
    model = build_model(cfg)
    groups = {g["name"]: g for g in build_optimizer(model, cfg).param_groups}
    assert groups["new_modules"]["lr"] == 1e-4 and groups["new_modules"]["weight_decay"] == 0.01
    assert groups["backbone/depth0"]["lr"] == pytest.approx(1e-5)
    assert groups["backbone/depth7"]["lr"] == pytest.approx(1e-5 * 0.8**7)
    assert len(groups["new_modules/no_decay"]["params"]) == 4  # A_log and D of two Mamba layers
    grouped = {id(p) for g in groups.values() for p in g["params"]}
    frozen = {
        id(p) for n, p in model.vfe.backbone.named_parameters() if n.startswith(("patch_embed", "layers.0", "layers.1"))
    }
    assert not grouped & frozen and grouped | frozen == {id(p) for p in model.parameters()}
