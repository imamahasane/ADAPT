import pytest
import torch
from conftest import make_batch

from adapt.losses.intent_loss import CompositeIntentLoss
from adapt.models import build_model


def test_full_forward_backward_and_parameter_count(cfg):
    model = build_model(cfg).train()
    count = {n: sum(p.numel() for p in m.parameters()) for n, m in model.named_children()}
    assert count == {"vfe": 27_775_274, "cmga": 1_264_198, "mfe": 887_040, "scma": 294_912, "tff": 7_154_945}

    model.set_stage(2)
    batch = make_batch(1)
    out = model(batch)
    assert out["prob"].shape == (1,) and 0 < out["prob"].item() < 1
    assert out["scma_mask"].shape == (1, 16, 3, 3) and out["routing_gate"].shape == (1, 16, 2)
    CompositeIntentLoss((1.0, 1.0))(out["logit"], batch["label"], model.tff.head_weights())["loss"].backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
        else:
            assert p.grad is None, name


@pytest.mark.parametrize(
    "override", [{"mfe": {"encoder": "transformer"}}, {"scma": {"top_k": 3}}, {"cmga": {"routing": "fixed"}}]
)
def test_ablation_variants_run(cfg, override):
    for section, values in override.items():
        cfg["model"][section].update(values)
    with torch.no_grad():
        assert build_model(cfg).eval()(make_batch(1))["prob"].shape == (1,)


def test_fixed_seed_reproduces_predictions(cfg):
    batch, probs = make_batch(1), []
    for _ in range(2):
        torch.manual_seed(7)
        with torch.no_grad():
            probs.append(build_model(cfg).eval()(batch)["prob"])
    assert torch.equal(*probs)
