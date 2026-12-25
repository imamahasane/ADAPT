import pickle

import numpy as np
import pytest

from adapt.preprocessing.clips import extract_clips, pilot_subset
from adapt.preprocessing.modalities import crop_box
from adapt.preprocessing.pose import FLIP_ORDER, JOINTS, PoseStore
from adapt.preprocessing.tracks import Track, read_jaad_video, read_pie_video


def _track(n, label=1, video="video_0001", frames=None):
    frames = frames or list(range(100, 100 + n))
    return Track(
        "jaad", video, "0_1_1b", label, frames, [[10, 10, 50, 90]] * len(frames), [0.5] * len(frames), 1920, 1080
    )


def test_clip_protocol():
    clips = extract_clips(_track(200))
    assert [c.tte_frames for c in clips] == list(range(60, 29, -3))  # 1-2 s at 30 fps, stride 3
    assert all(len(c.frames) == 16 and c.frames[-1] + c.tte_frames == 299 for c in clips)
    assert len(extract_clips(_track(76))) == 11 and extract_clips(_track(75)) == []


def test_windows_with_missing_frames_are_skipped():
    frames = [f for f in range(200) if f != 130]
    assert all(130 not in range(c.frames[0], c.frames[-1] + 1) for c in extract_clips(_track(0, frames=frames)))


def test_pilot_subset_is_stratified_and_deterministic():
    tracks = [_track(120, label=int(i % 4 > 0), video=f"video_{i:04d}") for i in range(40)]
    a, b = (pilot_subset(tracks, 40, 4, seed=3) for _ in range(2))
    assert [c.sample_id for c in a] == [c.sample_id for c in b]
    assert len(a) == 40 and sum(c.track.label for c in a) == 30


BOX = '<box frame="{f}" outside="{o}" xtl="10" ytl="20" xbr="30" ybr="80"><attribute name="id">{i}</attribute></box>'
META = "<meta><task><original_size><width>1920</width><height>1080</height></original_size></task></meta>"


def _tracks_xml(items):
    body = "".join(
        f'<track label="{label}">' + "".join(BOX.format(f=f, o=int(f in hidden), i=pid) for f in range(n)) + "</track>"
        for label, pid, n, hidden in items
    )
    return f"<annotations>{META}{body}</annotations>"


def test_jaad_parser(tmp_path):
    for d in ("annotations", "annotations_attributes", "annotations_vehicle"):
        (tmp_path / d).mkdir()
    (tmp_path / "annotations/video_0001.xml").write_text(
        _tracks_xml(
            [
                ("pedestrian", "0_1_1b", 100, ()),
                ("pedestrian", "0_1_2b", 50, (0, 1)),
                ("ped", "0_1_3", 40, ()),
                ("people", "0_1_4p", 40, ()),
            ]
        )
    )
    (tmp_path / "annotations_attributes/video_0001_attributes.xml").write_text(
        '<a><pedestrian id="0_1_1b" crossing="1" crossing_point="90"/>'
        '<pedestrian id="0_1_2b" crossing="-1" crossing_point="-1"/></a>'
    )
    actions = ["stopped", "moving_slow", "moving_fast", "decelerating", "accelerating"]
    (tmp_path / "annotations_vehicle/video_0001_vehicle.xml").write_text(
        "<v>" + "".join(f'<frame id="{i}" action="{actions[i % 5]}"/>' for i in range(100)) + "</v>"
    )
    beh, everyone = read_jaad_video(tmp_path, "video_0001", "beh"), read_jaad_video(tmp_path, "video_0001", "all")
    assert [(t.pedestrian, t.label, t.frames[0], t.frames[-1]) for t in beh] == [
        ("0_1_1b", 1, 0, 90),
        ("0_1_2b", 0, 2, 47),
    ]
    assert [t.pedestrian for t in everyone] == ["0_1_1b", "0_1_2b", "0_1_3"] and everyone[2].label == 0
    assert beh[0].speed[:5] == [0, 0.25, 0.5, 0.75, 1.0]


def test_pie_parser(tmp_path):
    for d in ("annotations", "annotations_attributes", "annotations_vehicle"):
        (tmp_path / d / "set01").mkdir(parents=True)
    (tmp_path / "annotations/set01/video_0001_annt.xml").write_text(
        _tracks_xml([("pedestrian", "1_1_1", 100, ()), ("vehicle", "1_1_v", 9, ())])
    )
    (tmp_path / "annotations_attributes/set01/video_0001_attributes.xml").write_text(
        '<a><pedestrian id="1_1_1" crossing="-1" crossing_point="99"/></a>'
    )
    (tmp_path / "annotations_vehicle/set01/video_0001_obd.xml").write_text(
        "<v>" + "".join(f'<frame id="{i}" OBD_speed="{i}"/>' for i in range(100)) + "</v>"
    )
    (track,) = read_pie_video(tmp_path, "set01/video_0001")
    assert track.label == 0 and track.video == "set01/video_0001" and len(track.frames) == 100
    assert track.speed[35] == pytest.approx(0.5) and track.speed[80] == 1.0


def test_crop_is_clipped_to_the_image():
    assert crop_box([10, 20, 30, 80], 1920, 1080) == (10, 20, 30, 80)
    assert crop_box([10, 20, 30, 80], 1920, 1080, context=3.0) == (0, 0, 50, 140)
    with pytest.raises(ValueError, match="empty"):
        crop_box([-50, 0, -10, 50], 1920, 1080)


def test_pose_store(tmp_path):
    pose = [np.float64(0.5)] * 36
    (tmp_path / "pose_set01.pkl").write_bytes(pickle.dumps({"video_0001": {"00012_0_1_1b": pose}}))
    store = PoseStore(tmp_path, "jaad")
    assert store.get("video_0001", "0_1_1b", 12) == [0.5] * 36
    assert store.get("video_0001", "0_1_1b", 13) == [0.0] * 36
    assert sorted(FLIP_ORDER) == list(range(18)) and [JOINTS[i][0] for i in FLIP_ORDER[2:5]] == ["l"] * 3


def test_pose_file_cannot_execute_code(tmp_path):
    class Evil:
        def __reduce__(self):
            return (print, ("executed",))

    (tmp_path / "pose_set01.pkl").write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError, match="Unexpected object"):
        PoseStore(tmp_path, "jaad").get("video_0001", "x", 0)
