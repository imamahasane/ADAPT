from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from adapt.data.manifest import load_manifest, manifest_info, validate_images, validate_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="folder with train/val/test.jsonl and the images")
    parser.add_argument("--skip-images", action="store_true")
    args = parser.parse_args()

    splits = {s: load_manifest(args.root / f"{s}.jsonl") for s in ("train", "val", "test")}
    report = validate_splits(splits)
    if not args.skip_images:
        report["problems"] += validate_images([s for v in splits.values() for s in v], args.root)
    print(json.dumps({s: manifest_info(args.root / f"{s}.jsonl") for s in splits}, indent=2))
    print("Share of frames without a detected pose:", report["frames_without_pose"])
    if report["problems"]:
        raise SystemExit(f"{len(report['problems'])} problems:\n" + "\n".join(report["problems"][:30]))
    print("All checks passed.")


if __name__ == "__main__":
    main()
