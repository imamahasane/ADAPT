
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401

from adapt.config import load_config
from adapt.engine.checkpoint import load_checkpoint

METRICS = ("accuracy", "auc", "f1", "precision", "recall")
HISTORY_COLUMNS = (
    *("epoch", "stage", "train_loss", "val_loss", "val_auc", "val_accuracy", "val_f1"),
    *("epoch_seconds", "peak_gpu_memory_gb", "loss_scale"),
)


def read_json(path: Path | None) -> Any:
    return json.loads(path.read_text()) if path and path.exists() else None


def table(header: list[str], rows: list[list[Any]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines) + "\n"


def environment_section(run: Path) -> list[str]:
    meta, summary = read_json(run / "metadata.json"), read_json(run / "summary.json")
    env = meta["environment"]
    mamba = load_config(run / "config.yaml")["model"]["mfe"]["implementation"]
    gpus = ", ".join(f"{g['name']} ({g['memory_gb']} GB)" for g in env["gpus"])
    rows = [
        ["Kaggle", "yes" if env.get("on_kaggle") else "**no, local machine**"],
        ["Platform", env["platform"]],
        ["GPU", gpus or "none (no CUDA device)"],
        ["PyTorch / CUDA", f"{env['torch']} / {env['cuda']}"],
        ["Mamba implementation", mamba if mamba == "official" else f"**{mamba}** (pure PyTorch, not the CUDA kernel)"],
        ["Run status", f"{summary['status']}, {summary['epochs_finished']} epochs"],
        ["Seed", meta["seed"]],
        ["Parameters", f"{meta['parameters']:,}"],
        ["Effective batch / accumulation", f"{meta['effective_batch']} / {meta['gradient_accumulation']}"],
    ]
    return ["## Where it ran\n", table(["Item", "Value"], rows)]


def data_section(report: dict[str, Any] | None) -> list[str]:
    if not report:
        return []
    rows = [
        [
            split,
            *(d[k] for k in ("clips", "crossing", "pedestrians", "videos")),
            f"{report['frames_without_pose'][split]:.0%}",
        ]
        for split, d in report["summary"].items()
    ]
    header = ["Split", "Clips", "Crossing", "Pedestrians", "Videos", "Frames without pose"]
    return ["## Data\n", table(header, rows), f"Validation problems found: {len(report['problems'])}.\n"]


def training_section(run: Path) -> list[str]:
    with (run / "history.csv").open() as f:
        history = list(csv.DictReader(f))
    rows = [[f"{float(row[c]):.4g}" if row.get(c) else "not measured" for c in HISTORY_COLUMNS] for row in history]
    return ["## Training\n", table(list(HISTORY_COLUMNS), rows)]


def evaluation_section(run: Path) -> list[str]:
    rows = []
    for split in ("val", "test"):
        report = read_json(run / f"eval_{split}" / "report.json")
        if report:
            scores = [f"{report['metrics'][m]:.3f}" for m in METRICS]
            rows.append([split, report["samples"], *scores, report["confusion_matrix"]["values"]])
        else:
            rows.append([split, *["not run"] * 7])
    header = ["Split", "Clips", "Accuracy", "AUC", "F1", "Precision", "Recall", "[[TN, FP], [FN, TP]]"]
    out = ["## Evaluation of best.pt\n", table(header, rows)]

    validation = read_json(run / "eval_val" / "report.json")
    if validation:
        best = load_checkpoint(run / "best.pt")
        difference = max(abs(value - best["val"][name]) for name, value in validation["metrics"].items())
        out.append(
            f"Reloaded checkpoint against the values saved during training (epoch {best['epoch']}): "
            f"largest difference {difference:.2e}.\n"
        )
    return out


def files_section(run: Path) -> list[str]:
    paths = [run / "best.pt", run / "last.pt"]
    rows = [[p.name, f"{p.stat().st_size / 1e6:.1f} MB" if p.exists() else "missing"] for p in paths]
    return ["## Files\n", table(["File", "Size"], rows)]


def benchmark_section(benchmark: dict[str, Any] | None) -> list[str]:
    if not benchmark:
        return []
    rows = [
        [
            r["batch_size"],
            *(f"{r[k]:.1f}" for k in ("median_ms", "p95_ms", "clips_per_second")),
            f"{r['peak_memory_gb']:.2f}" if "peak_memory_gb" in r else "not measured",
        ]
        for r in benchmark["by_batch_size"]
    ]
    setting = (
        f"{benchmark['device_name']}, {benchmark['precision']}, {benchmark['mamba_implementation']} Mamba, "
        f"{benchmark['warmup']} warm-up and {benchmark['runs']} timed runs.\n"
    )
    header = ["Batch", "Median ms", "p95 ms", "Clips/s", "Peak GPU memory (GB)"]
    return ["## Speed and memory (inference)\n", setting, table(header, rows)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path)
    args = parser.parse_args()

    report = "\n".join(
        [
            "# Pilot report\n",
            "**Engineering check only. These numbers are not research results and not a reproduction of the paper.**\n",
            *environment_section(args.run),
            *data_section(read_json(args.data / "data_report.json")),
            *training_section(args.run),
            *evaluation_section(args.run),
            *files_section(args.run),
            *benchmark_section(read_json(args.benchmark)),
        ]
    )
    (args.run / "PILOT_REPORT.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
