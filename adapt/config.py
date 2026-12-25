
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _check_known(base: dict[str, Any], extra: dict[str, Any], path: str = "") -> None:
    """Reject misspelt keys, which would otherwise be ignored silently."""
    for key, value in extra.items():
        if key not in base:
            raise KeyError(f"Unknown config key '{path}{key}'")
        if isinstance(value, dict) and isinstance(base[key], dict):
            _check_known(base[key], value, f"{path}{key}.")


def apply_overrides(cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    _check_known(cfg, overrides)
    return _merge(cfg, overrides)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = cfg.pop("base", None)
    if parent:
        base = load_config(path.parent / parent)
        _check_known(base, cfg)
        cfg = _merge(base, cfg)
    return apply_overrides(cfg, overrides) if overrides else cfg


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """['train.epochs=3'] -> {'train': {'epochs': 3}}; values are parsed as YAML."""
    out: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override '{item}' must look like key.subkey=value")
        node = out
        *parents, leaf = key.split(".")
        for name in parents:
            node = node.setdefault(name, {})
        node[leaf] = yaml.safe_load(value)
    return out


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
