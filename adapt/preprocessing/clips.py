
from __future__ import annotations

import random
from dataclasses import dataclass

from adapt.preprocessing.tracks import Track

FPS = 30


@dataclass
class Clip:
    track: Track
    start: int  # index into track.frames
    length: int
    tte_frames: int

    @property
    def frames(self) -> list[int]:
        return self.track.frames[self.start : self.start + self.length]

    @property
    def sample_id(self) -> str:
        t = self.track
        return f"{t.dataset}/{t.video}/{t.pedestrian}/{self.frames[0]:05d}"


def extract_clips(
    track: Track,
    length: int = 16,
    overlap: float = 0.8,
    tte_seconds: tuple[float, float] = (1.0, 2.0),
    min_track: int | None = None,
) -> list[Clip]:

    stride = max(1, int(length * (1 - overlap) + 1e-9))
    tte_min, tte_max = (round(s * FPS) for s in tte_seconds)
    n = len(track.frames)
    if n < (length + tte_max if min_track is None else min_track):
        return []
    clips = []
    for start in range(max(0, n - length - tte_max), n - length - tte_min + 1, stride):
        window = track.frames[start : start + length]
        tte = track.frames[-1] - window[-1]
        if window[-1] - window[0] == length - 1 and tte_min <= tte <= tte_max:
            clips.append(Clip(track, start, length, tte))
    return clips


def pilot_subset(tracks: list[Track], n_clips: int, clips_per_track: int, seed: int, **kwargs) -> list[Clip]:

    rng = random.Random(seed)
    by_label: dict[int, list[list[Clip]]] = {0: [], 1: []}
    for track in tracks:
        clips = extract_clips(track, **kwargs)
        if clips:
            first = rng.randrange(max(1, len(clips) - clips_per_track + 1))
            by_label[track.label].append(clips[first : first + clips_per_track])
    totals = {c: len(v) for c, v in by_label.items()}
    if not all(totals.values()):
        raise ValueError(f"A pilot needs both classes, found tracks per class {totals}")
    chosen = []
    for label, groups in by_label.items():
        want = max(clips_per_track, round(n_clips * totals[label] / sum(totals.values())))
        rng.shuffle(groups)
        # one pedestrian per video first, so that the subset is not dominated by a few crowded videos
        seen: dict[str, int] = {}
        ranked = []
        for group in groups:
            video = group[0].track.video
            ranked.append((seen.get(video, 0), len(ranked), group))
            seen[video] = seen.get(video, 0) + 1
        picked: list[Clip] = []
        for _, _, group in sorted(ranked, key=lambda r: r[:2]):
            if len(picked) >= want:
                break
            picked += group[: want - len(picked)]
        chosen += picked
    return chosen
