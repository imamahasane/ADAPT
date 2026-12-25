
from pathlib import Path

import numpy as np
from PIL import Image

from adapt.data.manifest import save_manifest


def make_dataset(
    root: Path, sizes=(("train", 6), ("val", 4), ("test", 4)), image_size: int = 256, length: int = 16
) -> Path:
    rng = np.random.default_rng(0)
    video = 0
    for split, count in sizes:
        samples = []
        for i in range(count):
            video += 1
            vid, ped, label, frames = f"video_{video:04d}", f"0_{video}_1b", i % 2, list(range(10, 10 + length))
            record = {
                "sample_id": f"jaad/{vid}/{ped}/00010",
                "dataset": "jaad_beh",
                "video_id": vid,
                "pedestrian_id": ped,
                "label": label,
                "tte": 1.5,
                "frames": frames,
                "speed": [0.25] * length,
                "bbox": [[0.4 + 0.01 * label, 0.4, 0.5 + 0.01 * label, 0.7]] * length,
                "pose": rng.uniform(0.1, 0.9, (length, 36)).round(4).tolist(),
            }
            for key, folder, name in (
                ("rgb_paths", f"local/{vid}/{ped}", "rgb.jpg"),
                ("local_depth_paths", f"local/{vid}/{ped}", "depth.png"),
                ("global_semantic_paths", f"global/{vid}", "semantic.png"),
                ("global_depth_paths", f"global/{vid}", "depth.png"),
            ):
                record[key] = [f"{folder}/{f:05d}_{name}" for f in frames]
                (root / folder).mkdir(parents=True, exist_ok=True)
                for path in record[key]:
                    shape = (image_size, image_size) if "depth" in name else (image_size, image_size, 3)
                    pixels = np.full(shape, 60 + 100 * label, dtype=np.uint8)
                    pixels[: image_size // 2, : image_size // 4] = rng.integers(0, 255)
                    Image.fromarray(pixels).save(root / path)
            samples.append(record)
        save_manifest(samples, root / f"{split}.jsonl")
    return root
