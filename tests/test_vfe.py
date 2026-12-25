import pytest
import torch

from adapt.models.vfe import VISUAL_MODALITIES, VisualFeatureEncoder


@pytest.fixture(scope="module")
def vfe():
    return VisualFeatureEncoder(pretrained=False)


def test_backbone_matches_paper_configuration(vfe):
    b = vfe.backbone
    assert [len(layer.blocks) for layer in b.layers] == [2, 2, 6, 2]
    assert [layer.blocks[0].attn.num_heads for layer in b.layers] == [3, 6, 12, 24]
    assert b.num_features == 768
    assert sum(p.numel() for p in b.parameters()) == 27_578_154  # "approximately 28 million"


def test_output_shapes_and_single_shared_backbone(vfe):
    vfe.eval()
    x = torch.randn(1, 2, 3, 256, 256)
    with torch.no_grad():
        out = vfe(dict.fromkeys(VISUAL_MODALITIES, x))
    assert all(out[k].shape == (1, 2, 256, 8, 8) for k in VISUAL_MODALITIES)
    # identical input through every modality gives identical features only if the weights are shared
    assert all(torch.equal(out["rgb"], out[k]) for k in VISUAL_MODALITIES)


def test_spatial_layout_is_preserved(vfe):
    """Eq. 2 must project channels, not confuse them with the 8x8 grid."""
    vfe.eval()
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        nhwc = vfe.backbone.forward_features(x)
        manual = vfe.proj(torch.einsum("bhwc->bchw", nhwc))
        assert torch.allclose(vfe.encode(x), manual)


def test_freezing_schedule(vfe):
    vfe.set_stage(1)
    assert not any(p.requires_grad for p in vfe.backbone.parameters())
    assert all(p.requires_grad for p in vfe.proj.parameters())
    vfe.set_stage(2)
    trainable = {n for n, p in vfe.backbone.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith(("layers.2.", "layers.3.", "norm.")) for n in trainable)
    assert any(n.startswith("layers.2.") for n in trainable) and any(n.startswith("layers.3.") for n in trainable)
    vfe.set_stage(1)


def test_frozen_parts_stay_in_eval_mode(vfe):
    vfe.set_stage(1)
    vfe.train()
    assert not any(m.training for m in vfe.backbone.modules())
    assert vfe.proj.training
    vfe.set_stage(2)
    vfe.train()
    assert not vfe.backbone.layers[0].training and not vfe.backbone.layers[1].training
    assert vfe.backbone.layers[2].training and vfe.backbone.layers[3].training
    vfe.set_stage(1)
