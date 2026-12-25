from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any


def get_logger(run_dir: Path, enabled: bool = True) -> logging.Logger:
    logger = logging.getLogger("adapt")
    logger.setLevel(logging.INFO if enabled else logging.ERROR)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if enabled:
        handlers.append(logging.FileHandler(run_dir / "train.log"))
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    return logger


class MetricWriter:

    def __init__(self, run_dir: Path) -> None:
        from torch.utils.tensorboard import SummaryWriter

        self.csv_path = run_dir / "history.csv"
        self.board = SummaryWriter(str(run_dir / "tensorboard"))

    def write(self, history: list[dict[str, Any]]) -> None:
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[-1]))
            writer.writeheader()
            writer.writerows(history)
        for key, value in history[-1].items():
            if key != "epoch" and isinstance(value, (int, float)):
                self.board.add_scalar(key, value, history[-1]["epoch"])
        self.board.flush()

    def close(self) -> None:
        self.board.close()


def write_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
