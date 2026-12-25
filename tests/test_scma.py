import torch

from adapt.models.scma import SparseCrossModalAttention


def _streams(scale=1.0):
    return [torch.randn(2, 16, 256) * scale for _ in range(3)]


def test_shapes_and_exactly_two_keys_per_query():
    out, aux = SparseCrossModalAttention()(*_streams())
    assert out.shape == (2, 16, 384)
    assert aux["mask"].shape == aux["attention"].shape == (2, 16, 3, 3)
    assert torch.all(aux["mask"].sum(-1) == 2)


def test_rows_sum_to_one_and_dropped_key_is_the_lowest_score():
    _, aux = SparseCrossModalAttention()(*_streams())
    a = aux["attention"]
    assert torch.allclose(a.sum(-1), torch.ones(2, 16, 3))
    assert torch.all(a[~aux["mask"]] == 0) and torch.all(a[aux["mask"]] > 0)
    assert torch.equal((~aux["mask"]).int().argmax(-1), aux["scores"].argmin(-1))


def test_matches_equations_17_to_21():
    m, s = SparseCrossModalAttention(), _streams()
    out, aux = m(*s)
    b, n = 1, 7
    for i in range(3):
        score = torch.stack([m.q[i](s[i][b, n]) @ m.k[j](s[j][b, n]) / 128**0.5 for j in range(3)])
        weight = torch.exp(score) * aux["mask"][b, n, i]
        weight = weight / weight.sum()
        expected = sum(weight[j] * m.v[j](s[j][b, n]) for j in range(3))
        assert torch.allclose(out[b, n, i * 128 : (i + 1) * 128], expected, atol=1e-5)


def test_projections_are_per_stream_and_receive_gradient():
    m = SparseCrossModalAttention()
    assert len({id(p) for p in m.parameters()}) == 9
    m(*_streams())[0].sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_stable_for_extreme_inputs():
    m = SparseCrossModalAttention()
    for scale in (0.0, 1e4):
        out, aux = m(*_streams(scale))
        assert torch.isfinite(out).all() and torch.all(aux["mask"].sum(-1) == 2)


def test_dense_variant_keeps_all_keys():
    _, aux = SparseCrossModalAttention(top_k=3)(*_streams())
    assert aux["mask"].all()
