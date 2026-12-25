
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from adapt.config import load_config
from adapt.evaluation import diagrams, plots

TABLES = Path(__file__).resolve().parents[1] / "docs" / "reference_results.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="training output folder")
    parser.add_argument(
        "--reports", type=Path, nargs="*", default=[], help="report.json files of full test evaluations"
    )
    parser.add_argument("--benchmark", type=Path, help="JSON written by scripts/benchmark.py")
    parser.add_argument("--ablations", type=Path, help="CSV written by scripts/run_ablations.py collect")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out, skipped = args.output, []

    diagrams.architecture(out / "architecture")
    diagrams.cmga(out / "cmga")
    if args.run and (args.run / "history.csv").exists():
        cfg = load_config(args.run / "config.yaml")
        with (args.run / "history.csv").open() as f:
            history = [{k: float(v) for k, v in row.items() if v} for row in csv.DictReader(f)]
        plots.plot_history(history, out / "training_curves", cfg["train"]["stage1_epochs"], cfg["run_kind"])
    else:
        skipped.append("training_curves: no --run")

    measured = {}
    for path in args.reports:
        report = json.loads(path.read_text())
        dataset = Path(report["manifest"]["path"]).parent.name
        if report["run_kind"] != "full" or report["split"] != "test":
            skipped.append(f"{path}: only full-scale test results belong in a comparison with published methods")
            continue
        measured[dataset] = [report["metrics"][m] for m in ("accuracy", "auc", "f1", "precision", "recall")]
    tables = json.loads(TABLES.read_text())
    names = ["Accuracy", "AUC", "F1", "Precision", "Recall"]
    for dataset, title in (("jaad_beh", "JAAD_beh"), ("jaad_all", "JAAD_all"), ("pie", "PIE")):
        table = dict(tables[dataset])
        reported = table.pop("ADAPT")
        plots.plot_comparison(
            table, reported, measured.get(dataset), names, f"{title} test set", out / f"comparison_{dataset}"
        )
    benchmark = json.loads(args.benchmark.read_text()) if args.benchmark else None
    plots.plot_efficiency(tables["efficiency"], benchmark, out / "efficiency")
    if args.ablations and args.ablations.exists():
        with args.ablations.open() as f:
            plots.plot_ablation(list(csv.DictReader(f)), out / "ablation_heatmap")
    else:
        skipped.append("ablation_heatmap: no ablation has been run")
    print("Figures written to", out)
    for line in skipped:
        print("Skipped", line)


if __name__ == "__main__":
    main()
