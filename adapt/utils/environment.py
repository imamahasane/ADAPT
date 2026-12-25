
from __future__ import annotations

import os
import platform
import shutil
import sys
from importlib import metadata
from typing import Any

import torch


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "on_kaggle": "KAGGLE_KERNEL_RUN_TYPE" in os.environ,
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "packages": {
            p: _version(p) for p in ("timm", "mamba-ssm", "causal-conv1d", "transformers", "numpy", "scikit-learn")
        },
        "disk_free_gb": round(shutil.disk_usage(".").free / 1e9, 1),
        "gpus": [],
    }
    if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        info["gpus"].append(
            {"name": p.name, "memory_gb": round(p.total_memory / 1e9, 1), "capability": f"{p.major}.{p.minor}"}
        )
    return info
