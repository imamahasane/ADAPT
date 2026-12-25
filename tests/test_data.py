import copy

import pytest
import torch
from torch.utils.data import DataLoader

from adapt.data.dataset import PedestrianClipDataset
from adapt.data.loaders import ResumableSampler
from adapt.data.manifest import load_manifest, validate_images, validate_sample, validate_splits
from adapt.data.transforms import ClipAugmentation, flip_boxes, flip_pose
from synthetic import make_dataset


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("data"))


def test_shapes_and_normalisation(root):
    batch = next(iter(DataLoader(PedestrianClipDataset(root / "train.jsonl", root), batch_size=2, num_workers=1)))
    for key in ("rgb", "local_depth", "global_semantic", "global_depth"):
        assert batch[key].shape == (2, 16, 3, 256, 256) and batch[key].dtype == torch.float32
    assert [batch[k].shape[-1] for k in ("speed", "bbox", "pose")] == [1, 4, 36]
    depth = batch["local_depth"][0, 0] * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    depth = depth + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    assert torch.allclose(depth[0], depth[1], atol=1e-5) and torch.allclose(depth[0], depth[2], atol=1e-5)


def test_validation_finds_each_kind_of_error(root):
    good = load_manifest(root / "train.jsonl")[0]
    assert validate_sample(good) == []

    def broken(**changes):
        return " ".join(validate_sample({**copy.deepcopy(good), **changes}))

    assert "label" in broken(label=2)
    assert "TTE" in broken(tte=2.5)
    assert "consecutive" in broken(frames=[*range(10, 25), 40])
    assert "15 entries" in broken(rgb_paths=good["rgb_paths"][:15])
    assert "not aligned" in broken(global_depth_paths=good["global_depth_paths"][::-1])
    assert "pose is not 16x36" in broken(pose=[[0.0] * 34] * 16)
    assert "NaN" in broken(speed=[float("nan")] * 16)
    assert "outside" in broken(speed=[30.0] * 16)
    assert "zero or negative" in broken(bbox=[[0.5, 0.5, 0.4, 0.6]] * 16)
    assert "missing fields" in " ".join(validate_sample({k: v for k, v in good.items() if k != "pose"}))


def test_leakage_and_missing_files_are_found(root):
    train, val = load_manifest(root / "train.jsonl"), load_manifest(root / "val.jsonl")
    assert validate_splits({"train": train, "val": val})["problems"] == []
    assert any("leakage" in p for p in validate_splits({"train": train, "val": [*val, train[0]]})["problems"])
    ghost = {**train[0], "rgb_paths": ["local/none/00010_rgb.jpg"]}
    assert validate_images(train, root) == [] and len(validate_images([ghost], root)) == 1


def test_flip_is_an_involution_and_swaps_sides():
    pose = torch.rand(16, 36) * 0.8 + 0.1
    pose[3, 4:6] = 0  # missing right shoulder
    flipped = flip_pose(pose)
    assert torch.allclose(flip_pose(flipped), pose)
    assert (
        torch.allclose(flipped[0, 10], 1 - pose[0, 4]) and flipped[0, 11] == pose[0, 5]
    )  # right shoulder -> left slot
    assert torch.all(flipped[3, 10:12] == 0)
    box = torch.tensor([[0.1, 0.2, 0.3, 0.9]])
    assert torch.allclose(flip_boxes(box), torch.tensor([[0.7, 0.2, 0.9, 0.9]]))


def test_flip_is_consistent_over_modalities_and_frames(root):
    aug = ClipAugmentation(flip_p=1.0, color_jitter=0, bbox_noise_std=0, pose_noise_std=0, modality_drop_p=0)
    plain, flipped = (PedestrianClipDataset(root / "train.jsonl", root, augment=a)[0] for a in (None, aug))
    for key in ("rgb", "local_depth", "global_semantic", "global_depth"):
        assert torch.equal(plain[key].flip(-1), flipped[key])


def test_augmentation_is_reproducible_and_changes_with_the_epoch(root):
    ds = PedestrianClipDataset(root / "train.jsonl", root, augment=ClipAugmentation(), seed=1)
    a, b = ds[0], ds[0]
    ds.set_epoch(1)
    c = ds[0]
    assert all(torch.equal(a[k], b[k]) for k in a) and not torch.equal(a["bbox"], c["bbox"])


def test_modality_dropping_keeps_an_image():
    aug = ClipAugmentation(modality_drop_p=1.0)
    assert "rgb" not in aug.choose_dropped(torch.Generator().manual_seed(0))


def test_sampler_resumes_and_covers_all_ranks():
    s = ResumableSampler(10, seed=1)
    s.set_position(3)
    full = list(s)
    s.set_position(3, skip=4)
    assert sorted(full) == list(range(10)) and list(s) == full[4:] and len(s) == 6
    s.set_position(4)
    assert list(s) != full
    ranks = [ResumableSampler(10, 1, rank=r, world_size=3) for r in range(3)]
    assert len({len(list(r)) for r in ranks}) == 1 and set().union(*map(set, ranks)) == set(range(10))
