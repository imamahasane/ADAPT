

from __future__ import annotations

from dataclasses import dataclass

import torch

from adapt.models.vfe import VISUAL_MODALITIES
from adapt.preprocessing.pose import FLIP_ORDER

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
_GREY = torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1)


def normalize(images: torch.Tensor) -> torch.Tensor:
    return (images - IMAGENET_MEAN) / IMAGENET_STD


def flip_boxes(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack([1 - x2, y1, 1 - x1, y2], dim=-1)


def flip_pose(pose: torch.Tensor) -> torch.Tensor:
    
    joints = pose.unflatten(-1, (18, 2))[..., FLIP_ORDER, :].clone()
    present = (joints != 0).any(-1)
    joints[..., 0] = torch.where(present, 1 - joints[..., 0], joints[..., 0])
    return joints.flatten(-2)


def color_jitter(rgb: torch.Tensor, strength: float, generator: torch.Generator) -> torch.Tensor:
    brightness, contrast, saturation = (1 + strength * (2 * torch.rand(3, generator=generator) - 1)).tolist()
    rgb = (rgb * brightness).clamp(0, 1)
    mean = (rgb * _GREY).sum(1, keepdim=True).mean((-2, -1), keepdim=True)
    rgb = (mean + (rgb - mean) * contrast).clamp(0, 1)
    grey = (rgb * _GREY).sum(1, keepdim=True)
    return (grey + (rgb - grey) * saturation).clamp(0, 1)


@dataclass
class ClipAugmentation:

    flip_p: float = 0.5
    color_jitter: float = 0.1
    bbox_noise_std: float = 0.01
    pose_noise_std: float = 0.01
    modality_drop_p: float = 0.1

    def __call__(self, sample: dict[str, torch.Tensor], generator: torch.Generator) -> dict[str, torch.Tensor]:

        def chance(p: float) -> bool:
            return torch.rand((), generator=generator).item() < p

        if chance(self.flip_p):
            for key in VISUAL_MODALITIES:
                sample[key] = sample[key].flip(-1)
            sample["bbox"], sample["pose"] = flip_boxes(sample["bbox"]), flip_pose(sample["pose"])
        if self.color_jitter > 0:
            sample["rgb"] = color_jitter(sample["rgb"], self.color_jitter, generator)
        if self.bbox_noise_std > 0:
            noise = torch.randn(sample["bbox"].shape, generator=generator) * self.bbox_noise_std
            sample["bbox"] = (sample["bbox"] + noise).clamp(0, 1)
        if self.pose_noise_std > 0:
            noise = torch.randn(sample["pose"].shape, generator=generator) * self.pose_noise_std
            sample["pose"] = torch.where(sample["pose"] != 0, (sample["pose"] + noise).clamp(0, 1), sample["pose"])
        return sample

    def choose_dropped(self, generator: torch.Generator) -> list[str]:
        names = [*VISUAL_MODALITIES, "speed", "bbox", "pose"]
        dropped = [n for n, r in zip(names, torch.rand(len(names), generator=generator), strict=True) if r < self.modality_drop_p]
        if all(n in dropped for n in VISUAL_MODALITIES):
            dropped.remove("rgb")
        return dropped
