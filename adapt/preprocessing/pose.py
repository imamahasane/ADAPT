
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

JOINTS = (
    "nose",
    "neck",
    "r_shoulder",
    "r_elbow",
    "r_wrist",
    "l_shoulder",
    "l_elbow",
    "l_wrist",
    "r_hip",
    "r_knee",
    "r_ankle",
    "l_hip",
    "l_knee",
    "l_ankle",
    "l_eye",
    "r_eye",
    "l_ear",
    "r_ear",
)
# Position of each joint after a horizontal flip; same map as `flip_pose` in the benchmark code.
FLIP_ORDER = [0, 1, 5, 6, 7, 2, 3, 4, 11, 12, 13, 8, 9, 10, 15, 14, 17, 16]
POSE_DIM = 2 * len(JOINTS)


class _PlainUnpickler(pickle.Unpickler):

    _ALLOWED = {
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"Unexpected object {module}.{name} in pose file")
        return np.dtype if name == "dtype" else np.float64(0).__reduce__()[0]


class PoseStore:
    def __init__(self, folder: Path, dataset: str) -> None:
        self.dataset = dataset
        self.folder = Path(folder)
        self._sets: dict[str, dict] = {}

    def _load(self, set_id: str) -> dict:
        if set_id not in self._sets:
            with (self.folder / f"pose_{set_id}.pkl").open("rb") as f:
                self._sets[set_id] = _PlainUnpickler(f).load()
        return self._sets[set_id]

    def get(self, video: str, pedestrian: str, frame: int) -> list[float]:
        """36 values; all zero when the benchmark has no detection for this frame."""
        set_id, _, name = video.rpartition("/")
        poses = self._load(set_id or "set01").get(name, {})
        pose = poses.get(f"{frame:05d}_{pedestrian}")
        if pose is None:
            return [0.0] * POSE_DIM
        if len(pose) != POSE_DIM:
            raise ValueError(f"Pose for {video} {pedestrian} frame {frame} has {len(pose)} values, expected {POSE_DIM}")
        return [float(v) for v in pose]
