
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

IMAGE_KEYS = ("rgb_paths", "local_depth_paths", "global_semantic_paths", "global_depth_paths")
MOTION_DIMS = {"speed": 1, "bbox": 4, "pose": 36}
REQUIRED = ("sample_id", "dataset", "video_id", "pedestrian_id", "label", "tte", "frames", *IMAGE_KEYS, *MOTION_DIMS)


class ManifestError(ValueError):
    """A manifest or one of its records is invalid."""


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}. Create it with scripts/prepare_data.py.")
    samples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not samples:
        raise ManifestError(f"{path} is empty")
    return samples


def save_manifest(samples: list[dict[str, Any]], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8")


def manifest_info(path: str | Path) -> dict[str, Any]:
    samples = load_manifest(path)
    labels = Counter(s["label"] for s in samples)
    return {
        "path": str(path),
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "clips": len(samples),
        "not_crossing": labels[0],
        "crossing": labels[1],
        "videos": len({s["video_id"] for s in samples}),
        "pedestrians": len({(s["video_id"], s["pedestrian_id"]) for s in samples}),
    }


def validate_sample(s: dict[str, Any], length: int = 16) -> list[str]:
    """Problems in one record, without touching image files."""
    missing = [k for k in REQUIRED if k not in s]
    if missing:
        return [f"missing fields {missing}"]
    problems = []
    if s["label"] not in (0, 1):
        problems.append(f"label {s['label']!r} is not 0 or 1")
    if not 1.0 - 1e-6 <= s["tte"] <= 2.0 + 1e-6:
        problems.append(f"TTE {s['tte']} s is outside [1, 2]")
    if len(s["frames"]) != length or [f - s["frames"][0] for f in s["frames"]] != list(range(length)):
        problems.append(f"frames are not {length} consecutive numbers")
    for key in IMAGE_KEYS:
        if len(s[key]) != length:
            problems.append(f"{key} has {len(s[key])} entries, expected {length}")
            continue
        # Every modality must point at the same frame at each time step.
        numbers = [re.match(r"(\d+)_", Path(p).name) for p in s[key]]
        if [int(m.group(1)) if m else None for m in numbers] != s["frames"]:
            problems.append(f"{key} is not aligned with frames")
    for key, dim in MOTION_DIMS.items():
        rows = [[r] if isinstance(r, (int, float)) else r for r in s[key]]
        if len(rows) != length or any(len(r) != dim for r in rows):
            problems.append(f"{key} is not {length}x{dim}")
        elif not all(math.isfinite(v) for r in rows for v in r):
            problems.append(f"{key} contains NaN or infinite values")
        elif not all(0 <= v <= 1 for r in rows for v in r):
            problems.append(f"{key} has values outside [0, 1]")
        elif key == "bbox" and any(r[2] <= r[0] or r[3] <= r[1] for r in rows):
            problems.append("bbox has zero or negative size")
    return problems


def validate_images(samples: list[dict[str, Any]], root: Path, size: int = 256) -> list[str]:
    from PIL import Image

    problems = []
    for path in sorted({p for s in samples for k in IMAGE_KEYS for p in s[k]}):
        try:
            with Image.open(root / path) as image:
                image.load()  # detects truncated files, not just missing ones
                if image.size != (size, size):
                    problems.append(f"{path}: size {image.size}, expected {(size, size)}")
        except OSError as exc:
            problems.append(f"{path}: {exc}")
    return problems


def validate_splits(splits: dict[str, list[dict[str, Any]]], length: int = 16) -> dict[str, Any]:
    """Check every record, both classes per split, and that no video or sample is shared between splits."""
    problems: list[str] = []
    for name, samples in splits.items():
        for s in samples:
            problems += [f"{name}: {s.get('sample_id', '?')}: {p}" for p in validate_sample(s, length)]
        if {s.get("label") for s in samples} != {0, 1}:
            problems.append(f"{name}: both classes are required")
        repeated = [i for i, n in Counter(s.get("sample_id") for s in samples).items() if n > 1]
        if repeated:
            problems.append(f"{name}: duplicate sample ids {repeated[:3]}")
        if len({s.get("dataset") for s in samples}) > 1:
            problems.append(f"{name}: mixes datasets")
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = {s["video_id"] for s in splits[a]} & {s["video_id"] for s in splits[b]}
            if shared:
                problems.append(f"data leakage: {a} and {b} share videos {sorted(shared)[:3]}")
    # Missing pose is legal (the benchmark has gaps) but worth knowing.
    no_pose = {
        name: round(sum(not any(row) for s in samples for row in s["pose"]) / max(1, length * len(samples)), 4)
        for name, samples in splits.items()
        if all("pose" in s for s in samples)
    }
    return {"problems": problems, "frames_without_pose": no_pose}
