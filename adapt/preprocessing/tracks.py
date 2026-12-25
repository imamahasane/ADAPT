
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

# Official JAAD codes. The paper encodes the action as a number scaled to [0, 1] (Sec. 3.1).
JAAD_DRIVER_ACTIONS = {"stopped": 0, "moving_slow": 1, "moving_fast": 2, "decelerating": 3, "accelerating": 4}
PIE_MAX_SPEED_KMH = 70.0

PIE_SPLITS = {"train": ("set01", "set02", "set06"), "val": ("set04", "set05"), "test": ("set03",)}
JAAD_SPLIT_SIZES = {"train": 177, "val": 29, "test": 117}


@dataclass
class Track:
    """One pedestrian up to and including the event frame."""

    dataset: str
    video: str  # "video_0001" or "set01/video_0001"
    pedestrian: str
    label: int
    frames: list[int]
    boxes: list[list[float]]  # x1, y1, x2, y2 in pixels
    speed: list[float]  # already scaled to [0, 1]
    width: int
    height: int


def _boxes(track: ET.Element) -> tuple[list[int], list[list[float]]]:
    visible = [b for b in track.findall("box") if b.get("outside") != "1"]
    frames = [int(b.get("frame")) for b in visible]
    return frames, [[float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")] for b in visible]


def _track_id(track: ET.Element) -> str:
    return track.find("box").find("attribute[@name='id']").text


def _size(root: ET.Element) -> tuple[int, int]:
    size = root.find("meta/task/original_size")
    return int(size.find("width").text), int(size.find("height").text)


def read_jaad_split(annotation_root: Path, split: str) -> list[str]:
    videos = (annotation_root / "split_ids" / "default" / f"{split}.txt").read_text().split()
    if len(videos) != JAAD_SPLIT_SIZES[split]:
        raise ValueError(
            f"JAAD {split} split has {len(videos)} videos, the protocol requires {JAAD_SPLIT_SIZES[split]}"
        )
    return videos


def read_jaad_video(annotation_root: Path, video: str, subset: str) -> list[Track]:

    if subset not in ("beh", "all"):
        raise ValueError(f"Unknown JAAD subset '{subset}'")
    root = ET.parse(annotation_root / "annotations" / f"{video}.xml").getroot()
    attributes = {
        p.get("id"): p.attrib
        for p in ET.parse(annotation_root / "annotations_attributes" / f"{video}_attributes.xml").getroot()
    }
    vehicle = {
        int(f.get("id")): JAAD_DRIVER_ACTIONS[f.get("action")] / max(JAAD_DRIVER_ACTIONS.values())
        for f in ET.parse(annotation_root / "annotations_vehicle" / f"{video}_vehicle.xml").getroot()
    }
    width, height = _size(root)

    tracks = []
    for element in root.findall("track"):
        pid = _track_id(element)
        behavioural = pid.endswith("b")
        if pid.endswith("p") or (subset == "beh" and not behavioural):  # "p" marks groups of people
            continue
        frames, boxes = _boxes(element)
        event = int(attributes[pid]["crossing_point"]) if behavioural else -1
        # Without an annotated event the official interface stops two frames before the end of the track.
        end = len(frames) - 2 if event == -1 else frames.index(event) + 1
        label = int(behavioural and int(attributes[pid]["crossing"]) > 0)
        frames, boxes = frames[:end], boxes[:end]
        speed = [vehicle[f] for f in frames]
        tracks.append(Track("jaad", video, pid, label, frames, boxes, speed, width, height))
    return tracks


def read_pie_videos(annotation_root: Path, split: str) -> list[str]:
    videos = []
    for set_id in PIE_SPLITS[split]:
        files = sorted((annotation_root / "annotations" / set_id).glob("*_annt.xml"))
        if not files:
            raise FileNotFoundError(f"No PIE annotations for {set_id} under {annotation_root / 'annotations'}")
        videos += [f"{set_id}/{f.name.removesuffix('_annt.xml')}" for f in files]
    return videos


def read_pie_video(annotation_root: Path, video: str) -> list[Track]:
    root = ET.parse(annotation_root / "annotations" / f"{video}_annt.xml").getroot()
    attributes = {
        p.get("id"): p.attrib
        for p in ET.parse(annotation_root / "annotations_attributes" / f"{video}_attributes.xml").getroot()
    }
    obd = {
        int(f.get("id")): float(f.get("OBD_speed"))
        for f in ET.parse(annotation_root / "annotations_vehicle" / f"{video}_obd.xml").getroot().findall("frame")
    }
    width, height = _size(root)
    tracks = []
    for element in root.findall("track"):
        if element.get("label") != "pedestrian":
            continue
        pid = _track_id(element)
        frames, boxes = _boxes(element)
        end = frames.index(int(attributes[pid]["crossing_point"])) + 1
        frames, boxes = frames[:end], boxes[:end]
        speed = [min(max(obd[f], 0.0), PIE_MAX_SPEED_KMH) / PIE_MAX_SPEED_KMH for f in frames]
        label = int(int(attributes[pid]["crossing"]) > 0)
        tracks.append(Track("pie", video, pid, label, frames, boxes, speed, width, height))
    return tracks


def read_split(dataset: str, annotation_root: Path, split: str) -> list[Track]:
    """dataset: jaad_beh, jaad_all or pie."""
    if dataset == "pie":
        return [t for v in read_pie_videos(annotation_root, split) for t in read_pie_video(annotation_root, v)]
    if dataset in ("jaad_beh", "jaad_all"):
        subset = dataset.removeprefix("jaad_")
        return [t for v in read_jaad_split(annotation_root, split) for t in read_jaad_video(annotation_root, v, subset)]
    raise ValueError(f"Unknown dataset '{dataset}'")
