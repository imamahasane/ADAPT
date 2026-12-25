
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SIZE = 256
# Official colours of the 19 Cityscapes training classes, in class order (road, sidewalk, building, ...).
CITYSCAPES_PALETTE = np.array(
    [
        [128, 64, 128],
        [244, 35, 232],
        [70, 70, 70],
        [102, 102, 156],
        [190, 153, 153],
        [153, 153, 153],
        [250, 170, 30],
        [220, 220, 0],
        [107, 142, 35],
        [152, 251, 152],
        [70, 130, 180],
        [220, 20, 60],
        [255, 0, 0],
        [0, 0, 142],
        [0, 0, 70],
        [0, 60, 100],
        [0, 80, 100],
        [0, 0, 230],
        [119, 11, 32],
    ],
    dtype=np.uint8,
)


def global_paths(video: str, frame: int) -> dict[str, str]:
    stem = f"global/{video}/{frame:05d}"
    return {"semantic": f"{stem}_semantic.png", "depth": f"{stem}_depth.png"}


def local_paths(video: str, pedestrian: str, frame: int) -> dict[str, str]:
    stem = f"local/{video}/{pedestrian}/{frame:05d}"
    return {"rgb": f"{stem}_rgb.jpg", "depth": f"{stem}_depth.png"}


def read_frames(video_file: Path, wanted: set[int]) -> Iterator[tuple[int, np.ndarray]]:
    """Decode sequentially, because seeking is not frame-accurate in many mp4 files. Yields RGB frames."""
    import cv2

    capture = cv2.VideoCapture(str(video_file))
    if not capture.isOpened():
        raise OSError(f"Cannot open {video_file}")
    remaining, index = set(wanted), 0
    try:
        while remaining:
            if not capture.grab():
                raise OSError(f"{video_file} ended at frame {index}; still missing {sorted(remaining)[:5]}")
            if index in remaining:
                ok, frame = capture.retrieve()
                if not ok:
                    raise OSError(f"Cannot decode frame {index} of {video_file}")
                remaining.remove(index)
                yield index, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            index += 1
    finally:
        capture.release()


def crop_box(box: list[float], width: int, height: int, context: float = 1.0) -> tuple[int, int, int, int]:
    """Integer crop around the box centre, scaled by `context` and clipped to the image."""
    x1, y1, x2, y2 = box
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * context, (y2 - y1) * context
    left, top = max(0, int(np.floor(cx - w / 2))), max(0, int(np.floor(cy - h / 2)))
    right, bottom = min(width, int(np.ceil(cx + w / 2))), min(height, int(np.ceil(cy + h / 2)))
    if right - left < 2 or bottom - top < 2:
        raise ValueError(f"Box {box} is empty inside a {width}x{height} image")
    return left, top, right, bottom


class ModalityGenerator:
    """Runs the pretrained segmentation and depth networks on video frames."""

    def __init__(self, segmentation_model: str, depth_model: str, device: str) -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation, SegformerForSemanticSegmentation

        self.device = torch.device(device)
        self.seg_processor = AutoImageProcessor.from_pretrained(segmentation_model)
        self.seg = SegformerForSemanticSegmentation.from_pretrained(segmentation_model).to(self.device).eval()
        self.depth_processor = AutoImageProcessor.from_pretrained(depth_model)
        self.depth = AutoModelForDepthEstimation.from_pretrained(depth_model).to(self.device).eval()

    @torch.inference_mode()
    def semantic(self, frames: list[np.ndarray]) -> np.ndarray:
        inputs = self.seg_processor(images=frames, return_tensors="pt").to(self.device)
        logits = self.seg(**inputs).logits
        labels = F.interpolate(logits, size=(SIZE, SIZE), mode="bilinear", align_corners=False).argmax(1)
        return CITYSCAPES_PALETTE[labels.cpu().numpy()]

    @torch.inference_mode()
    def full_depth(self, frames: list[np.ndarray]) -> np.ndarray:
        """Relative inverse depth at frame resolution, scaled per frame to 0-255 (near = bright)."""
        inputs = self.depth_processor(images=frames, return_tensors="pt").to(self.device)
        depth = self.depth(**inputs).predicted_depth.unsqueeze(1).float()
        depth = F.interpolate(depth, size=frames[0].shape[:2], mode="bilinear", align_corners=False)[:, 0]
        low, high = depth.amin((1, 2), keepdim=True), depth.amax((1, 2), keepdim=True)
        return ((depth - low) / (high - low).clamp(min=1e-6) * 255).round().byte().cpu().numpy()


def _save(image: np.ndarray, path: Path, **kwargs) -> None:
    """Write under a temporary name first, so an interrupted run never leaves a damaged file that looks finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"partial_{path.name}")
    Image.fromarray(image).save(partial, **kwargs)
    partial.replace(path)


def process_video(
    video: str,
    video_file: Path,
    boxes: dict[int, dict[str, list[float]]],
    out: Path,
    generator: ModalityGenerator,
    batch_size: int = 4,
    context: float = 1.0,
) -> int:

    def done(frame: int) -> bool:
        files = list(global_paths(video, frame).values())
        files += [p for ped in boxes[frame] for p in local_paths(video, ped, frame).values()]
        return all((out / f).exists() for f in files)

    wanted = {f for f in boxes if not done(f)}
    if not wanted:
        return 0

    def flush(batch: list[tuple[int, np.ndarray]]) -> None:
        images = [image for _, image in batch]
        semantics, depths = generator.semantic(images), generator.full_depth(images)
        for (frame, image), semantic, depth in zip(batch, semantics, depths, strict=True):
            height, width = image.shape[:2]
            depth_image = Image.fromarray(depth)
            for pedestrian, box in boxes[frame].items():
                area = crop_box(box, width, height, context)
                paths = local_paths(video, pedestrian, frame)
                rgb = Image.fromarray(image).crop(area).resize((SIZE, SIZE), Image.BILINEAR)
                _save(np.asarray(rgb), out / paths["rgb"], quality=95)
                _save(np.asarray(depth_image.crop(area).resize((SIZE, SIZE), Image.BILINEAR)), out / paths["depth"])
            paths = global_paths(video, frame)
            _save(semantic, out / paths["semantic"])
            _save(np.asarray(depth_image.resize((SIZE, SIZE), Image.BILINEAR)), out / paths["depth"])

    batch: list[tuple[int, np.ndarray]] = []
    for item in read_frames(video_file, wanted):
        batch.append(item)
        if len(batch) == batch_size:
            flush(batch)
            batch = []
    if batch:
        flush(batch)
    return len(wanted)
