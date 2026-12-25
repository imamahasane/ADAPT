import pytest
import torch

from adapt.losses.intent_loss import CompositeIntentLoss, inverse_frequency_weights


def test_inverse_frequency_weights():
    assert inverse_frequency_weights([1, 0, 0, 0]) == (4 / 6, 4 / 2)
    with pytest.raises(ValueError):
        inverse_frequency_weights([1, 1])


def test_matches_equations_25_to_27():
    logit, y = torch.randn(8), torch.randint(0, 2, (8,)).float()
    weights = [torch.randn(4, 3), torch.randn(1, 4)]
    out = CompositeIntentLoss((0.7, 1.9), mu=1e-3)(logit, y, weights)
    p, w = torch.sigmoid(logit), torch.where(y == 1, 1.9, 0.7)
    intent = -(w * (y * p.log() + (1 - y) * (1 - p).log())).sum() / 8
    reg = sum((m**2).sum() for m in weights)
    assert torch.allclose(out["intent"], intent) and torch.allclose(out["loss"], intent + 1e-3 * reg)


def test_finite_for_confident_mistakes_in_half_precision():
    out = CompositeIntentLoss((1.0, 1.0))(
        torch.tensor([30.0], dtype=torch.float16), torch.tensor([0.0]), [torch.zeros(1)]
    )
    assert torch.allclose(out["loss"], torch.tensor(30.0))
