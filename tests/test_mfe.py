import pytest
import torch

from adapt.models.mamba_reference import ReferenceMamba
from adapt.models.mfe import MotionFeatureEncoder


def _motion(b=2):
    return torch.rand(b, 16, 1), torch.rand(b, 16, 4), torch.rand(b, 16, 36)


def test_shape_and_equations_4_to_6():
    m = MotionFeatureEncoder(implementation="reference")
    x = _motion()
    h = m.embed_norm(m.embed(torch.cat(x, -1)))
    for layer in m.layers:
        h = layer(h) + h
    out = m(*x)
    assert out.shape == (2, 16, 256) and torch.allclose(out, m.out_norm(h))
    assert m.embed.weight.shape == (256, 41) and m.embed.bias is None and len(m.layers) == 2


def test_mamba_is_causal():
    m = ReferenceMamba(256)
    x = torch.randn(1, 16, 256)
    y = x.clone()
    y[:, 10:] += 1
    a, b = m(x), m(y)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-6) and not torch.allclose(a[:, 10:], b[:, 10:])


def test_official_is_never_replaced_silently():
    try:
        import mamba_ssm  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="does not fall back"):
            MotionFeatureEncoder(implementation="official")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the official Mamba kernel needs CUDA")
def test_reference_equals_official():
    mamba_ssm = pytest.importorskip("mamba_ssm")
    official = mamba_ssm.Mamba(d_model=256, d_state=16, d_conv=4, expand=2).cuda()
    reference = ReferenceMamba(256).cuda()
    reference.load_state_dict(official.state_dict(), strict=True)
    x = torch.randn(2, 16, 256, device="cuda")
    assert torch.allclose(official(x), reference(x), atol=1e-4)


def test_transformer_variant():
    m = MotionFeatureEncoder(encoder="transformer")
    assert m(*_motion()).shape == (2, 16, 256)


def test_wrong_pose_size_is_rejected():
    with pytest.raises(ValueError, match="41"):
        MotionFeatureEncoder(implementation="reference")(
            torch.rand(1, 16, 1), torch.rand(1, 16, 4), torch.rand(1, 16, 34)
        )
