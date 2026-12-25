

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from adapt.data.manifest import ManifestError, load_manifest, validate_sample
from adapt.data.transforms import ClipAugmentation, normalize

_IMAGE_SOURCES = {
    "rgb": "rgb_paths",
    "local_depth": "local_depth_paths",
    "global_semantic": "global_semantic_paths",
    "global_depth": "global_depth_paths",
}


class PedestrianClipDataset(Dataset):

    def __init__(
        self,
        manifest: str | Path,
        root: str | Path,
        augment: ClipAugmentation | None = None,
        image_size: int = 256,
        length: int = 16,
        seed: int = 0,
    ) -> None:
        self.samples = load_manifest(manifest)
        self.root = Path(root)
        self.augment = augment
        self.image_size = image_size
        self.seed = seed
        self.epoch = 0
        problems = [f"{s.get('sample_id')}: {p}" for s in self.samples for p in validate_sample(s, length)]
        if problems:
            raise ManifestError(f"{manifest} has {len(problems)} problems, first: {problems[:3]}")

    @property
    def labels(self) -> list[int]:
        return [s["label"] for s in self.samples]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.samples)

    def _images(self, paths: list[str]) -> torch.Tensor:
        frames = []
        for path in paths:
            with Image.open(self.root / path) as image:
                if image.size != (self.image_size, self.image_size):
                    raise ManifestError(f"{path} is {image.size}, expected {self.image_size} px")
                frames.append(np.asarray(image.convert("RGB")))  # grey depth is replicated to three channels
        return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div_(255)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.samples[index]
        sample = {name: self._images(record[key]) for name, key in _IMAGE_SOURCES.items()}
        sample["speed"] = torch.tensor(record["speed"], dtype=torch.float32).view(-1, 1)
        sample["bbox"] = torch.tensor(record["bbox"], dtype=torch.float32)
        sample["pose"] = torch.tensor(record["pose"], dtype=torch.float32)

        dropped: list[str] = []
        if self.augment is not None:
            generator = torch.Generator().manual_seed(hash((self.seed, self.epoch, index)) & 0x7FFFFFFFFFFFFFFF)
            sample = self.augment(sample, generator)
            dropped = self.augment.choose_dropped(generator)
        for name in _IMAGE_SOURCES:
            sample[name] = normalize(sample[name])
        for name in dropped:  # after normalisation, so that zero is the mean image
            sample[name] = torch.zeros_like(sample[name])

        sample["label"] = torch.tensor(float(record["label"]))
        sample["index"] = torch.tensor(index)
        return sample
