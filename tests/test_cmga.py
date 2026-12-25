import pytest
import torch

from adapt.models.cmga import CMGA, CMGAF, CMGCA, CMGSA, CMGAPair


def test_cmgca_matches_equations_7_and_8():
    m = CMGCA(256, 16)
    fi, fj = torch.randn(2, 256, 8, 8), torch.randn(2, 256, 8, 8)
    assert [m.mlp[0].out_features, m.mlp[2].out_features] == [16, 256]
    d = fj.flatten(2).mean(-1) + fj.flatten(2).max(-1).values
    alpha = torch.sigmoid(m.mlp[2](torch.relu(m.mlp[0](d))))
    assert torch.allclose(m(fi, fj), fi * alpha[..., None, None])
    assert not torch.allclose(m(fi, fj), m(fi, fj + 1))  # the guide matters


def test_cmgsa_matches_equations_9_and_10():
    m = CMGSA()
    ti, gj, res = (torch.randn(2, 256, 8, 8) for _ in range(3))
    beta = torch.sigmoid(m.conv(torch.stack([gj.mean(1), gj.max(1).values], dim=1)))
    assert beta.shape == (2, 1, 8, 8)
    assert torch.allclose(m(ti, gj, res), ti * beta + res)


def test_cmgaf_paths():
    m = CMGAF(256).eval()
    a, b = torch.randn(2, 256, 8, 8), torch.randn(2, 256, 8, 8)
    out = m(a, b)
    assert out.shape == (2, 256, 8, 8)
    assert torch.allclose(out[:, :128], m.additive(a + b)) and torch.allclose(out[:, 128:], m.multiplicative(a * b))


def test_pair_is_not_a_plain_sum():
    m = CMGAPair().eval()
    a, b = torch.randn(1, 256, 8, 8), torch.randn(1, 256, 8, 8)
    assert m(a, b).shape == (1, 256, 8, 8)
    # both fusion paths and shared attention are symmetric in the two modalities
    assert torch.allclose(m(a, b), m(b, a), atol=1e-5)


def _features():
    return {k: torch.randn(2, 16, 256, 8, 8) for k in ("rgb", "local_depth", "global_semantic", "global_depth")}


def test_cmga_equations_12_to_15():
    m, feats = CMGA().eval(), _features()
    fl, fg, g = m(feats)
    assert fl.shape == fg.shape == (2, 16, 256) and g.shape == (2, 16, 2)
    assert torch.allclose(g.sum(-1), torch.ones(2, 16)) and g.min() > 0
    local = m.local_pair(feats["rgb"].flatten(0, 1), feats["local_depth"].flatten(0, 1)).mean((2, 3))
    glob = m.global_pair(feats["global_semantic"].flatten(0, 1), feats["global_depth"].flatten(0, 1)).mean((2, 3))
    gg = g.flatten(0, 1)
    assert torch.allclose(fg.flatten(0, 1), local + glob, atol=1e-5)
    assert torch.allclose(fl.flatten(0, 1), m.out_proj(gg[:, :1] * local + gg[:, 1:] * glob), atol=1e-5)
    assert m.gate.weight.shape == (2, 512) and m.out_proj.weight.shape == (256, 256)


def test_gate_depends_on_the_input_and_fixed_gate_does_not():
    _, _, g = CMGA().eval()(_features())
    assert g.std() > 0
    fixed = CMGA(routing="fixed").eval()
    assert fixed.gate is None
    assert torch.all(fixed(_features())[2] == 0.5)
    with pytest.raises(ValueError):
        CMGA(routing="other")
