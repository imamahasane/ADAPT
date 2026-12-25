
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401

from adapt.data.manifest import save_manifest, validate_images, validate_splits
from adapt.preprocessing.clips import FPS, Clip, extract_clips, pilot_subset
from adapt.preprocessing.pose import PoseStore
from adapt.preprocessing.tracks import read_split

SPLITS = ("train", "val", "test")


def select_clips(selection: dict, annotations: Path) -> dict[str, list[Clip]]:
    """Deterministic, so `build` recreates exactly the clips that `select` announced."""
    options = {"length": selection["length"], "overlap": selection["overlap"]}
    clips = {}
    for i, split in enumerate(SPLITS):
        tracks = read_split(selection["dataset"], annotations, split)
        if selection["pilot"]:
            clips[split] = pilot_subset(
                tracks, selection["pilot"][i], selection["clips_per_track"], selection["seed"] + i, **options
            )
        else:
            clips[split] = [c for t in tracks for c in extract_clips(t, **options)]
    return clips


def make_record(clip: Clip, dataset: str, poses: PoseStore) -> dict:
    from adapt.preprocessing.modalities import global_paths, local_paths

    t, window = clip.track, slice(clip.start, clip.start + clip.length)
    local = [local_paths(t.video, t.pedestrian, f) for f in clip.frames]
    scene = [global_paths(t.video, f) for f in clip.frames]
    boxes = [[x1 / t.width, y1 / t.height, x2 / t.width, y2 / t.height] for x1, y1, x2, y2 in t.boxes[window]]
    return {
        "sample_id": clip.sample_id,
        "dataset": dataset,
        "video_id": t.video,
        "pedestrian_id": t.pedestrian,
        "label": t.label,
        "tte": round(clip.tte_frames / FPS, 4),
        "frames": clip.frames,
        "rgb_paths": [p["rgb"] for p in local],
        "local_depth_paths": [p["depth"] for p in local],
        "global_semantic_paths": [p["semantic"] for p in scene],
        "global_depth_paths": [p["depth"] for p in scene],
        "speed": [round(s, 6) for s in t.speed[window]],
        "bbox": [[round(min(max(v, 0.0), 1.0), 6) for v in b] for b in boxes],
        "pose": [[round(v, 6) for v in poses.get(t.video, t.pedestrian, f)] for f in clip.frames],
    }


def summarise(clips: dict[str, list[Clip]]) -> dict:
    return {
        s: {
            "clips": len(c),
            "crossing": sum(x.track.label for x in c),
            "pedestrians": len({(x.track.video, x.track.pedestrian) for x in c}),
            "videos": len({x.track.video for x in c}),
        }
        for s, c in clips.items()
    }


def command_select(args: argparse.Namespace) -> None:
    selection = {
        "dataset": args.dataset,
        "length": 16,
        "overlap": 0.8,
        "pilot": args.pilot,
        "clips_per_track": args.clips_per_track,
        "seed": args.seed,
    }
    clips = select_clips(selection, args.annotations)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2))
    videos = sorted({c.track.video for group in clips.values() for c in group})
    (args.output / "videos.txt").write_text("\n".join(videos) + "\n")
    print(json.dumps(summarise(clips), indent=2))
    print(f"{len(videos)} videos needed; list written to {args.output / 'videos.txt'}")


def command_build(args: argparse.Namespace) -> None:
    from adapt.preprocessing.modalities import ModalityGenerator, process_video

    selection = json.loads((args.output / "selection.json").read_text())
    clips = select_clips(selection, args.annotations)
    needed: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(dict))
    for clip in (c for group in clips.values() for c in group):
        for frame, box in zip(clip.frames, clip.track.boxes[clip.start : clip.start + clip.length], strict=True):
            needed[clip.track.video][frame][clip.track.pedestrian] = box

    generator = ModalityGenerator(args.segmentation_model, args.depth_model, args.device)
    for i, (video, boxes) in enumerate(sorted(needed.items()), 1):
        n = process_video(
            video, args.videos / f"{video}.mp4", boxes, args.output, generator, args.batch_size, args.crop_context
        )
        print(f"[{i}/{len(needed)}] {video}: {n} frames processed, {len(boxes) - n} already present", flush=True)

    poses = PoseStore(args.poses, selection["dataset"])
    records = {s: [make_record(c, selection["dataset"], poses) for c in group] for s, group in clips.items()}
    for split, samples in records.items():
        save_manifest(samples, args.output / f"{split}.jsonl")
    report = validate_splits(records)
    report["problems"] += validate_images([s for r in records.values() for s in r], args.output)
    report.update(
        selection=selection,
        summary=summarise(clips),
        segmentation_model=str(args.segmentation_model),
        depth_model=str(args.depth_model),
        crop_context=args.crop_context,
        labels={s: dict(Counter(r["label"] for r in rs)) for s, rs in records.items()},
    )
    (args.output / "data_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("summary", "frames_without_pose")}, indent=2))
    if report["problems"]:
        raise SystemExit("Validation failed:\n" + "\n".join(report["problems"][:20]))
    print("All checks passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("select", help="choose clips and list the videos they need")
    p.add_argument("--dataset", choices=["jaad_beh", "jaad_all", "pie"], required=True)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--pilot", type=int, nargs=3, metavar=("TRAIN", "VAL", "TEST"), help="clip counts; omit for full data"
    )
    p.add_argument("--clips-per-track", type=int, default=4)
    p.add_argument("--seed", type=int, default=3407)
    p.set_defaults(run=command_select)

    p = commands.add_parser("build", help="create modality images and manifests")
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--videos", type=Path, required=True, help="folder with <video>.mp4")
    p.add_argument("--poses", type=Path, required=True, help="folder with pose_set*.pkl")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--segmentation-model", default="nvidia/segformer-b5-finetuned-cityscapes-1024-1024")
    p.add_argument("--depth-model", default="depth-anything/Depth-Anything-V2-Small-hf")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--crop-context", type=float, default=1.0)
    p.set_defaults(run=command_build)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
