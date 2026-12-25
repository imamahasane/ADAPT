
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from adapt.config import apply_overrides, load_config, parse_overrides
from adapt.data.loaders import build_dataset, eval_loader
from adapt.data.manifest import manifest_info
from adapt.engine.checkpoint import load_checkpoint
from adapt.engine.evaluator import predict
from adapt.evaluation.metrics import detailed_report
from adapt.evaluation.plots import plot_evaluation
from adapt.models import build_model
from adapt.utils.distributed import pick_device
from adapt.utils.logging import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--config", help="defaults to the configuration stored in the checkpoint")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--output", type=Path, help="defaults to eval_<split> next to the checkpoint")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-repeat", action="store_true")
    args = parser.parse_args()

    state = load_checkpoint(args.checkpoint)
    if "val" not in state:
        raise SystemExit("Use best.pt, the checkpoint selected on validation AUC, not last.pt.")
    cfg = load_config(args.config) if args.config else state["config"]
    if args.set:
        cfg = apply_overrides(cfg, parse_overrides(args.set))
    ledger = args.checkpoint.parent / "test_evaluations.jsonl"
    if args.split == "test" and ledger.exists() and not args.allow_repeat:
        raise SystemExit(
            f"The test set was already used for this run, see {ledger}. Pass --allow-repeat to do it again."
        )

    device = pick_device(args.device)
    model = build_model(cfg, load_pretrained=False)
    model.load_state_dict(state["model"])
    dataset = build_dataset(cfg, args.split)
    result = predict(model.to(device), eval_loader(cfg, dataset), device, cfg["train"]["amp"])
    report = detailed_report(result["prob"], result["label"], cfg["eval"]["threshold"])
    report = {
        "run_kind": state["run_kind"],
        "experiment": cfg["experiment_name"],
        "split": args.split,
        "checkpoint_epoch": state["epoch"],
        "manifest": manifest_info(cfg["data"][f"{args.split}_manifest"]),
        **report,
    }

    out = args.output or args.checkpoint.parent / f"eval_{args.split}"
    write_json(report, out / "report.json")
    with (out / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "label", "probability", "prediction"])
        for i, p, y in zip(result["index"], result["prob"], result["label"], strict=True):
            writer.writerow([dataset.samples[i]["sample_id"], y, f"{p:.6f}", int(p >= cfg["eval"]["threshold"])])
    np.savez_compressed(
        out / "attention.npz",
        index=result["index"],
        mask=result["mask"],
        attention=result["attention"],
        gate=result["gate"],
    )
    plot_evaluation(report, result, out)
    if args.split == "test":
        with ledger.open("a") as f:
            f.write(json.dumps({"time": time.strftime("%F %T"), "epoch": state["epoch"], **report["metrics"]}) + "\n")
    if state["run_kind"] == "pilot":
        print("PILOT RUN: these numbers check the pipeline and are not research results.")
    print(json.dumps({**report["metrics"], "confusion_matrix": report["confusion_matrix"]["values"]}, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
