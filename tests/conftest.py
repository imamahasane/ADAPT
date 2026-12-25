from pathlib import Path

import pytest
import torch

from adapt.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture
def cfg():
    return load_config(
        ROOT / "configs/base.yaml",
        {"model": {"vfe": {"pretrained": False, "checkpoint_path": None}, "mfe": {"implementation": "reference"}}},
    )


def make_batch(b: int = 1, n: int = 16, size: int = 256) -> dict[str, torch.Tensor]:
    batch = {k: torch.randn(b, n, 3, size, size) for k in ("rgb", "local_depth", "global_semantic", "global_depth")}
    batch.update(speed=torch.rand(b, n, 1), bbox=torch.rand(b, n, 4), pose=torch.rand(b, n, 36))
    batch["label"] = torch.tensor([i % 2 for i in range(b)], dtype=torch.float32)
    return batch
