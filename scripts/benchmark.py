
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch

from adapt.config import load_config, parse_overrides
from adapt.engine.evaluator import autocast
from adapt.models import build_model
from adapt.utils.distributed import pick_device
from adapt.utils.environment import environment_info
from adapt.utils.logging import write_json


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def measure(model, device: torch.device, batch: int, frames: int, warmup: int, runs: int, amp: bool) -> dict:
    x = {
        k: torch.randn(batch, frames, 3, 256, 256, device=device)
        for k in ("rgb", "local_depth", "global_semantic", "global_depth")
    }
    x.update({k: torch.rand(batch, frames, d, device=device) for k, d in (("speed", 1), ("bbox", 4), ("pose", 36))})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(warmup + runs):
        synchronize(device)
        start = time.perf_counter()
        with autocast(device, amp):
            model(x)
        synchronize(device)
        if i >= warmup:
            times.append(1000 * (time.perf_counter() - start))
    result = {
        "batch_size": batch,
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "clips_per_second": 1000 * batch / float(np.mean(times)),
    }
    if device.type == "cuda":
        result["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg, device = load_config(args.config, parse_overrides(args.set)), pick_device(args.device)
    model = build_model(cfg, load_pretrained=False)
    trainable = {}
    for stage in (1, 2):
        model.set_stage(stage)
        trainable[f"stage{stage}"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    with tempfile.TemporaryDirectory() as tmp:
        torch.save(model.state_dict(), Path(tmp) / "model.pt")
        size = (Path(tmp) / "model.pt").stat().st_size
    model.to(device).eval()
    amp = cfg["train"]["amp"] and device.type == "cuda"
    rows = [
        measure(model, device, b, cfg["data"]["observation_len"], args.warmup, args.runs, amp) for b in args.batch_sizes
    ]
    single = next((r for r in rows if r["batch_size"] == 1), None)
    report = {
        "device_name": torch.cuda.get_device_name() if device.type == "cuda" else device.type,
        "precision": "fp16 autocast" if amp else "fp32",
        "mamba_implementation": cfg["model"]["mfe"]["implementation"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": trainable,
        "weights_file_mb": round(size / 1e6, 2),
        "latency_ms": {"median": single["median_ms"], "mean": single["mean_ms"], "std": single["std_ms"]}
        if single
        else None,
        "by_batch_size": rows,
        "warmup": args.warmup,
        "runs": args.runs,
        "paper_reference": {
            "parameters_m": 37.64,
            "size_mb": 146.73,
            "latency_ms": 17.23,
            "hardware": "not stated",
        },
        "environment": environment_info(),
    }
    write_json(report, args.output)
    print(json.dumps({k: v for k, v in report.items() if k != "environment"}, indent=2))


if __name__ == "__main__":
    main()
