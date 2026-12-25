import pytest
import torch

from adapt.models.tff import TemporalFeatureFusion


def test_configuration_and_output():
    m = TemporalFeatureFusion().eval()
    assert m(torch.randn(3, 16, 384)).shape == (3,)
    assert len(m.layers) == 4 and m.layers[0].self_attn.num_heads == 8
    assert m.layers[0].linear1.out_features == 1536 and m.layers[0].dropout.p == 0.1 and m.head_dropout.p == 0.3
    assert m.pos_embed.shape == (1, 17, 384) and 0.015 < m.pos_embed.std() < 0.025
    assert not torch.equal(m.layers[0].linear1.weight, m.layers[1].linear1.weight)


def test_cls_token_sees_every_frame_and_their_order():
    m = TemporalFeatureFusion().eval()
    x = torch.randn(1, 16, 384, requires_grad=True)
    m(x).sum().backward()
    assert torch.all(x.grad.abs().sum(-1) > 0)
    with torch.no_grad():
        assert not torch.allclose(m(x), m(x.flip(1)))


def test_wrong_length_is_rejected():
    with pytest.raises(ValueError, match="16 frames"):
        TemporalFeatureFusion()(torch.randn(1, 8, 384))


def test_head_weights_exclude_biases():
    assert [tuple(w.shape) for w in TemporalFeatureFusion().head_weights()] == [(128, 384), (1, 128)]
