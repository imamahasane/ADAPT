
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from adapt.data.dataset import PedestrianClipDataset
from adapt.data.loaders import eval_loader
from adapt.engine.checkpoint import load_checkpoint
from adapt.engine.evaluator import predict
from adapt.models import build_model
from adapt.utils.distributed import pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    state = load_checkpoint(args.checkpoint)
    cfg, device = state["config"], pick_device(args.device)
    model = build_model(cfg, load_pretrained=False)
    model.load_state_dict(state["model"])
    dataset = PedestrianClipDataset(args.manifest, args.root, length=cfg["data"]["observation_len"])
    result = predict(model.to(device), eval_loader(cfg, dataset), device, cfg["train"]["amp"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for i, prob, mask in zip(result["index"], result["prob"], result["mask"], strict=True):
            row = {
                "sample_id": dataset.samples[i]["sample_id"],
                "probability": round(float(prob), 6),
                "prediction": int(prob >= cfg["eval"]["threshold"]),
                "scma_mask": mask.astype(int).tolist(),
            }
            f.write(json.dumps(row) + "\n")
    print(f"{len(dataset)} predictions written to {args.output}")


if __name__ == "__main__":
    main()
