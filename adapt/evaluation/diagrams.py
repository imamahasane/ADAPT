
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from adapt.evaluation.plots import BLUE, INK, MUTED, save

_FILL = {"input": "#f3f3f3", "visual": "#dbe9fb", "motion": "#d3f3ec", "fusion": "#fde3d5", "output": "#ffffff"}


class _Canvas:
    def __init__(self, width: float, height: float) -> None:
        self.fig, self.ax = plt.subplots(figsize=(width, height))
        self.ax.set(xlim=(0, width), ylim=(0, height))
        self.ax.axis("off")

    def box(
        self, x: float, y: float, w: float, h: float, text: str, kind: str, size: float = 8
    ) -> tuple[float, float, float, float]:
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=_FILL[kind], ec=MUTED, lw=0.8
        )
        self.ax.add_patch(patch)
        self.ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK)
        return x, y, w, h

    def arrow(self, start: tuple[float, float], end: tuple[float, float], label: str = "", shift: float = 0.0) -> None:
        self.ax.add_patch(
            FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8, lw=1, color=INK, shrinkA=0, shrinkB=0)
        )
        if label:
            x, y = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
            self.ax.text(x, y + 0.06 + shift, label, fontsize=6.5, color=MUTED, ha="center", va="bottom")


def right(b):
    return b[0] + b[2], b[1] + b[3] / 2


def left(b, offset: float = 0.0):
    return b[0], b[1] + b[3] / 2 + offset


def architecture(path: Path) -> None:
    c = _Canvas(12.6, 4.6)
    rows = [("RGB crop", 3.9), ("Local depth", 3.2), ("Global semantics", 2.3), ("Global depth", 1.6)]
    inputs = [c.box(0.1, y, 1.4, 0.5, t, "input") for t, y in rows]
    vfe = c.box(2.1, 1.6, 1.5, 2.8, "VFE\none shared\nSwin-V2-T\n+ 1x1 conv", "visual")
    local = c.box(4.5, 3.4, 1.4, 0.8, "CMGA\nlocal pair", "visual")
    scene = c.box(4.5, 1.8, 1.4, 0.8, "CMGA\nglobal pair", "visual")
    gate = c.box(6.5, 2.4, 1.2, 1.2, "Pooling\n+ routing\ngate", "visual")
    motion = c.box(0.1, 0.3, 1.4, 0.7, "Speed, box,\npose", "input")
    mfe = c.box(4.5, 0.25, 1.4, 0.8, "MFE\n2 Mamba layers", "motion")
    scma = c.box(8.5, 1.5, 1.3, 1.4, "SCMA\ntop-2 of 3\nkeys", "fusion")
    tff = c.box(10.4, 1.5, 0.95, 1.4, "TFF\n4 layers\n+ head", "fusion")
    out = c.box(11.85, 1.9, 0.65, 0.6, "p(cross)", "output", 7)
    for b in inputs:
        c.arrow(right(b), (vfe[0], b[1] + b[3] / 2))
    c.arrow((3.6, 3.8), left(local), "[N,256,8,8] x2")
    c.arrow((3.6, 2.2), left(scene), "[N,256,8,8] x2")
    c.arrow(right(local), left(gate, 0.3))
    c.arrow(right(scene), left(gate, -0.3))
    c.arrow((7.7, 3.2), left(scma, 0.45), "$F_L$ [N,256]", 0.22)
    c.arrow((7.7, 2.7), left(scma, 0.1), "$F_G$", 0.08)
    c.arrow(right(motion), left(mfe), "[N,41]")
    c.arrow(right(mfe), left(scma, -0.45), "$F_M$ [N,256]", 0.2)
    c.arrow(right(scma), left(tff), "[N,384]")
    c.arrow(right(tff), left(out))
    save(c.fig, path)


def cmga(path: Path) -> None:
    c = _Canvas(11.2, 3.2)
    fi = c.box(0.1, 2.1, 1.0, 0.6, "$F_i$", "input")
    fj = c.box(0.1, 0.5, 1.0, 0.6, "$F_j$", "input")
    ca = c.box(2.0, 0.4, 1.8, 2.4, "CMGCA\navg + max pool\nMLP 256-16-256\nsigmoid", "visual")
    c.box(4.6, 0.4, 1.9, 2.4, "CMGSA\nchannel avg || max\n3x3 conv, sigmoid\n+ residual $F_i$, $F_j$", "visual")
    add = c.box(7.4, 2.0, 1.7, 0.7, "sum\n3x3 conv, BN, ReLU", "fusion")
    mul = c.box(7.4, 0.5, 1.7, 0.7, "product\n3x3 conv, BN, ReLU", "fusion")
    out = c.box(10.0, 1.2, 1.1, 0.8, "concat\n[256,8,8]", "output")
    for b in (fi, fj):
        c.arrow(right(b), (ca[0], b[1] + b[3] / 2))
    for y in (2.4, 0.8):
        c.arrow((3.8, y), (4.6, y))
        c.arrow((6.5, y), (7.4, y))
    c.ax.text(2.9, 0.15, "each modality is guided by the other", ha="center", fontsize=7, color=BLUE)
    c.arrow(right(add), left(out, 0.2), "128", 0.1)
    c.arrow(right(mul), left(out, -0.2), "128", 0.1)
    save(c.fig, path)
