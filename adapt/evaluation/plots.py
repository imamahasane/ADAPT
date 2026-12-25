
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b8b8b8"
SEQUENTIAL = LinearSegmentedColormap.from_list("adapt_blue", ["#ffffff", BLUE])

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "pdf.fonttype": 42,
        "figure.constrained_layout.use": True,
    }
)


def save(fig: plt.Figure, path: Path) -> None:
    """Write PNG (300 dpi) and PDF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def _label(run_kind: str) -> str:
    return "" if run_kind == "full" else f" ({run_kind} run, not a research result)"


def _title(ax: plt.Axes, title: str, run_kind: str) -> None:
    """The label goes on its own line, because small figures would cut off a longer title."""
    ax.set_title("\n".join(filter(None, (title, _label(run_kind).strip()))), fontsize=8)


def plot_roc(report: dict[str, Any], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1.5, dashes=(6, 4))
    ax.plot(report["roc_curve"]["fpr"], report["roc_curve"]["tpr"], color=BLUE)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02), aspect="equal")
    _title(ax, f"ROC, AUC = {report['metrics']['auc']:.3f}, n = {report['samples']}", report["run_kind"])
    save(fig, path)


def plot_pr(report: dict[str, Any], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    rate = report["positive_rate"]
    ax.axhline(rate, color=MUTED, lw=1.5, dashes=(6, 4))
    ax.text(0.02, rate - 0.02, f"positive rate {rate:.2f}", color=MUTED, va="top", fontsize=8)
    ax.plot(report["pr_curve"]["recall"], report["pr_curve"]["precision"], color=BLUE)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02), aspect="equal")
    _title(ax, f"Precision-recall, AP = {report['average_precision']:.3f}", report["run_kind"])
    save(fig, path)


def _matrix(ax: plt.Axes, values: np.ndarray, fmt: str, vmax: float, xticks: list[str], yticks: list[str]) -> None:
    ax.imshow(values, cmap=SEQUENTIAL, vmin=0, vmax=vmax or 1)
    ax.grid(False)
    ax.set_xticks(range(len(xticks)), xticks)
    ax.set_yticks(range(len(yticks)), yticks)
    ax.set_xticks(np.arange(len(xticks) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(yticks) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, format(v, fmt), ha="center", va="center", color="white" if v > 0.6 * vmax else INK)


def plot_confusion(report: dict[str, Any], path: Path) -> None:
    values = np.array(report["confusion_matrix"]["values"])
    names = ["Not crossing", "Crossing"]
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    _matrix(ax, values, "d", values.max(), names, names)
    ax.set(xlabel="Predicted", ylabel="True")
    _title(ax, "Confusion matrix", report["run_kind"])
    save(fig, path)


def plot_scma(attention: np.ndarray, mask: np.ndarray, path: Path, run_kind: str) -> None:
    """Mean attention weight, and how often each key survives top-k, over all frames of a split."""
    streams = ["Local", "Global", "Motion"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2))
    panels = ((attention, "Mean attention weight"), (mask, "Share of frames keeping the key"))
    for ax, (values, title) in zip(axes, panels, strict=True):
        _matrix(ax, values.reshape(-1, 3, 3).mean(0), ".2f", 1.0, streams, streams)
        ax.set(xlabel="Key stream", ylabel="Query stream")
        ax.set_title(title, fontsize=9)
    if run_kind != "full":
        fig.suptitle(_label(run_kind).strip(), fontsize=8, color=MUTED)
    save(fig, path)


def plot_history(history: list[dict[str, float]], path: Path, stage1_epochs: int, run_kind: str) -> None:
    epochs = [r["epoch"] for r in history]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3))
    for ax, series, ylabel in (
        (a, (("train_loss", "Training", BLUE), ("val_loss", "Validation", ORANGE)), "Loss"),
        (
            b,
            (("val_auc", "AUC", BLUE), ("val_accuracy", "Accuracy", ORANGE), ("val_f1", "F1", AQUA)),
            "Validation score",
        ),
    ):
        for key, name, color in series:
            ax.plot(
                epochs, [r[key] for r in history], color=color, label=name, marker="o" if len(epochs) < 20 else None
            )
        if epochs[-1] > stage1_epochs:
            ax.axvline(stage1_epochs + 0.5, color=MUTED, lw=1.5, dashes=(6, 4))
            ax.text(
                stage1_epochs + 0.5,
                1.0,
                " backbone unfrozen",
                transform=ax.get_xaxis_transform(),
                color=MUTED,
                fontsize=7,
                va="bottom",
            )
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.legend(fontsize=8)
    b.set_ylim(0, 1.05)
    if run_kind != "full":
        fig.suptitle(_label(run_kind).strip(), fontsize=8, color=MUTED)
    save(fig, path)


def plot_evaluation(report: dict[str, Any], result: dict[str, Any], out: Path) -> None:
    plot_roc(report, out / "roc_curve")
    plot_pr(report, out / "pr_curve")
    plot_confusion(report, out / "confusion_matrix")
    plot_scma(result["attention"], result["mask"], out / "scma_attention", report["run_kind"])


def plot_comparison(
    baselines: dict[str, list[float]],
    reported: list[float],
    measured: list[float] | None,
    metrics: list[str],
    title: str,
    path: Path,
) -> None:
    """Small multiples, one per metric. Measured values are drawn only if an evaluation report was supplied."""
    names = [*baselines, "ADAPT, paper"] + (["ADAPT, this code"] if measured else [])
    rows = [*baselines.values(), reported] + ([measured] if measured else [])
    colors = [NEUTRAL] * len(baselines) + [BLUE] + ([ORANGE] if measured else [])
    fig, axes = plt.subplots(1, len(metrics), figsize=(1.9 * len(metrics) + 1.2, 0.27 * len(names) + 0.9), sharey=True)
    for j, (ax, metric) in enumerate(zip(axes, metrics, strict=True)):
        values = [r[j] for r in rows]
        ax.barh(names, values, color=colors, height=0.62)
        for i, v in enumerate(values):
            ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=7)
        ax.set(xlim=(0, 1.18), xticks=[0, 0.5, 1])
        ax.set_title(metric, fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.spines["left"].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle(title, fontsize=10, fontweight="bold")
    save(fig, path)


def plot_ablation(rows: list[dict[str, Any]], path: Path) -> None:
    """Change in accuracy and AUC of each executed variant against the full model."""
    datasets = sorted({r["dataset"] for r in rows})
    variants = [v for v in dict.fromkeys(r["variant"] for r in rows) if v != "full"]
    value = {(r["dataset"], r["variant"], m): float(r[m]) for r in rows for m in ("accuracy", "auc")}
    columns = [(d, m) for d in datasets for m in ("accuracy", "auc")]
    delta = np.array(
        [[value.get((d, v, m), np.nan) - value.get((d, "full", m), np.nan) for d, m in columns] for v in variants]
    )
    limit = max(0.01, np.nanmax(np.abs(delta)))
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#f0f0f0", BLUE])
    fig, ax = plt.subplots(figsize=(1.1 * len(columns) + 2, 0.55 * len(variants) + 1.2))
    ax.imshow(delta, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), v in np.ndenumerate(delta):
        ax.text(j, i, "not run" if np.isnan(v) else f"{v:+.3f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(columns)), [f"{d}\n{'Accuracy' if m == 'accuracy' else 'AUC'}" for d, m in columns])
    ax.set_yticks(range(len(variants)), variants)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Change against the full model")
    save(fig, path)


def plot_efficiency(reference: dict[str, list[float | None]], measured: dict[str, Any] | None, path: Path) -> None:
    rows = {k: v[2] for k, v in reference.items() if v[2] is not None}
    names, values = list(rows), list(rows.values())
    colors = [BLUE if n.startswith("ADAPT") else NEUTRAL for n in names]
    if measured:
        names.append(f"ADAPT, this code\n({measured['device_name']})")
        values.append(measured["latency_ms"]["median"])
        colors.append(ORANGE)
    fig, ax = plt.subplots(figsize=(5.4, 0.3 * len(names) + 1.1))
    ax.barh(names, values, color=colors, height=0.62)
    for i, v in enumerate(values):
        ax.text(v + max(values) * 0.01, i, f"{v:.1f}", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Inference time per sample (ms)")
    ax.set_title("Reported latencies come from different, unstated hardware", fontsize=8, fontweight="normal")
    save(fig, path)
