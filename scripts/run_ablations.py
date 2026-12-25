
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from adapt.config import load_config

SCRIPTS = Path(__file__).resolve().parent
VARIANTS = {
    "full": None,
    "v1": "v1_imagenet22k",
    "v2": "v2_transformer_mfe",
    "v3": "v3_dense_ima",
    "v4": "v4_fixed_gate",
}


def overrides(variant: str, v1_checkpoint: str | None) -> list[str]:
    if variant == "full":
        return []
    overlay = yaml.safe_load((SCRIPTS.parent / "configs" / "ablations" / f"{VARIANTS[variant]}.yaml").read_text())
    ((section, values),) = overlay["model"].items()
    ((key, value),) = values.items()
    if variant == "v1":
        if not v1_checkpoint:
            raise SystemExit(
                "v1 needs --v1-checkpoint with ImageNet-22K weights for Swin-V2-Tiny, see docs/IMPLEMENTATION_NOTES.md."
            )
        value = v1_checkpoint
    return [f"model.{section}.{key}={value}"]


def command_run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    plan = {v: overrides(v, args.v1_checkpoint) for v in args.variants}  # fail before training, not between variants
    if cfg["train"]["requires_confirmation"] and not args.confirm_full_run:
        raise SystemExit("Ablations are full-scale experiments. Add --confirm-full-run to start them.")
    for variant, changes in plan.items():
        name = f"{cfg['experiment_name']}_{variant}"
        settings = [f"experiment_name={name}", *changes, *args.set]
        command = [sys.executable, str(SCRIPTS / "train.py"), "--config", args.config, "--resume", "--set", *settings]
        subprocess.run(command + (["--confirm-full-run"] if args.confirm_full_run else []), check=True)
        best = Path(cfg["output_root"]) / name / "best.pt"
        if not (best.parent / "eval_test" / "report.json").exists():
            subprocess.run(
                [sys.executable, str(SCRIPTS / "evaluate.py"), "--checkpoint", str(best), "--split", "test"], check=True
            )


def command_collect(args: argparse.Namespace) -> None:
    rows = []
    for path in sorted(args.outputs.glob("*/eval_test/report.json")):
        report, name = json.loads(path.read_text()), path.parent.parent.name
        variant = name.rpartition("_")[2]
        if variant in VARIANTS:
            rows.append(
                {
                    "dataset": name.rpartition("_")[0],
                    "variant": variant,
                    "run_kind": report["run_kind"],
                    **report["metrics"],
                }
            )
    if not rows:
        raise SystemExit("No finished ablation runs found.")
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} results written to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("run")
    p.add_argument("--config", required=True)
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=["full", "v2", "v3", "v4"])
    p.add_argument("--v1-checkpoint")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--confirm-full-run", action="store_true")
    p.set_defaults(run=command_run)
    p = commands.add_parser("collect")
    p.add_argument("--outputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(run=command_collect)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
