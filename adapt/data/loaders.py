
from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import torch
from torch.utils.data import DataLoader, Sampler

from adapt.data.dataset import PedestrianClipDataset
from adapt.data.transforms import ClipAugmentation


class ResumableSampler(Sampler[int]):

    def __init__(self, size: int, seed: int, rank: int = 0, world_size: int = 1, weights: list[float] | None = None) -> None:
        self.size, self.seed, self.rank, self.world_size, self.weights = size, seed, rank, world_size, weights
        self.per_rank = math.ceil(size / world_size)
        self.epoch = self.skip = 0

    def set_position(self, epoch: int, skip: int = 0) -> None:
        self.epoch, self.skip = epoch, skip

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator().manual_seed(self.seed * 100_003 + self.epoch)
        if self.weights is None:
            order = torch.randperm(self.size, generator=g).tolist()
        else:
            order = torch.multinomial(torch.tensor(self.weights), self.size, replacement=True, generator=g).tolist()
        order += order[: self.per_rank * self.world_size - self.size]
        return iter(order[self.rank :: self.world_size][self.skip :])

    def __len__(self) -> int:
        return self.per_rank - self.skip


def build_dataset(cfg: dict[str, Any], split: str, train: bool = False) -> PedestrianClipDataset:
    data = cfg["data"]
    if not data["root"] or not data[f"{split}_manifest"]:
        raise ValueError(f"Set data.root and data.{split}_manifest in the config or with --set")
    return PedestrianClipDataset(
        data[f"{split}_manifest"],
        data["root"],
        augment=ClipAugmentation(**data["augment"]) if train else None,
        image_size=data["image_size"],
        length=data["observation_len"],
        seed=cfg["seed"],
    )


def eval_loader(cfg: dict[str, Any], dataset: PedestrianClipDataset) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=cfg["eval"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator(),  # keeps evaluation from touching the training random state
    )
