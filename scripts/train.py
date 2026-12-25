
from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from adapt.config import load_config, parse_overrides
from adapt.engine.trainer import Trainer
from adapt.utils.distributed import init_runtime, shutdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE", help="for example data.root=/kaggle/input/x"
    )
    parser.add_argument("--resume", action="store_true", help="continue from last.pt if it exists")
    parser.add_argument("--max-hours", type=float, help="save and stop cleanly after this long")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--confirm-full-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, parse_overrides(args.set))
    if cfg["train"]["requires_confirmation"] and not args.confirm_full_run:
        raise SystemExit("This is a full-scale experiment. Add --confirm-full-run to start it.")
    runtime = init_runtime(args.device)
    try:
        summary = Trainer(cfg, runtime, resume=args.resume).fit(args.max_hours)
        if runtime.is_main:
            print(json.dumps(summary, indent=2))
    finally:
        shutdown(runtime)


if __name__ == "__main__":
    main()
