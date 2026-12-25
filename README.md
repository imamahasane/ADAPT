# ADAPT: Adaptive Cross-Modal Fusion with Sparse Attention for Pedestrian Crossing Intention Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2607.12293-b31b1b.svg)](https://arxiv.org/abs/2607.12293)

PyTorch implementation of **ADAPT**, which predicts whether a pedestrian will cross the road 1-2 seconds ahead. It reads 16 video frames
and combines RGB, depth and semantic images with vehicle speed, bounding boxes and body pose.

> **Adaptive Cross-Modal Fusion with Sparse Attention for Pedestrian Crossing Intention Prediction**
> Md Mahfuzur Rahman, A. F. M. Abdun Noor, Md Imam Ahasan and Md Mustafizur Rahman

![ADAPT architecture](docs/assets/architecture.png)

## Status

| Part                                                  | State                                              |
| ----------------------------------------------------- | -------------------------------------------------- |
| Model, data pipeline, training, evaluation, ablations | implemented, covered by unit and integration tests |
| End-to-end pilot on 280 real JAAD clips, 2x Tesla T4  | completed                                          |
| Full training on JAAD and PIE                         | **not yet run with this version**                  |

The results in the paper have not yet been reproduced with this version of the code, and no trained weights are provided.
Known differences and choices the paper leaves open are listed in [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md).

## Method

| Module   | Role                                                               | Code                                            | Equations |
| -------- | ------------------------------------------------------------------ | ----------------------------------------------- | --------- |
| **VFE**  | One Swin-V2-Tiny, shared by the four image inputs                  | [`vfe.py`](adapt/models/vfe.py)                 | 2-3       |
| **MFE**  | Two Mamba layers over speed, box and pose                          | [`mfe.py`](adapt/models/mfe.py)                 | 4-6       |
| **CMGA** | Guided channel and spatial attention with an adaptive routing gate | [`cmga.py`](adapt/models/cmga.py)               | 7-15      |
| **SCMA** | Cross-modal attention that keeps the 2 strongest of 3 keys         | [`scma.py`](adapt/models/scma.py)               | 16-21     |
| **TFF**  | Four-layer temporal Transformer and classifier                     | [`tff.py`](adapt/models/tff.py)                 | 22-24     |
| **Loss** | Class-weighted cross-entropy and head regularisation               | [`intent_loss.py`](adapt/losses/intent_loss.py) | 25-27     |

The model has 37.4 M parameters. Tensor shapes and the test for each equation are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Installation

Training needs Linux and an NVIDIA GPU with compute capability 7.5 or newer (for example Tesla T4 or RTX 20 series and later).

```bash
git clone https://github.com/imamahasane/ADAPT.git
cd ADAPT
pip install -r requirements.txt        # install PyTorch for your CUDA version first
python scripts/install_mamba.py        # official mamba-ssm, checked on your GPU
```

Without CUDA, set `model.mfe.implementation=reference` to use a slow PyTorch version of the same Mamba equations. It is meant for tests only.

## Data

JAAD and PIE are not included and have their own terms of use. [docs/DATA.md](docs/DATA.md) lists the sources and the prepared format.

```bash
# 1. Choose clips. Add "--pilot 200 40 40" for a small subset.
python scripts/prepare_data.py select --dataset jaad_beh --annotations data/raw/jaad/annotations_repo --output data/processed/jaad_beh

# 2. Download the videos that are needed
python scripts/download_jaad_clips.py --videos data/processed/jaad_beh/videos.txt --output data/raw/jaad/JAAD_clips

# 3. Create depth, semantic and pose inputs, then check everything
python scripts/prepare_data.py build --annotations data/raw/jaad/annotations_repo --videos data/raw/jaad/JAAD_clips \
    --poses data/raw/poses/jaad --output data/processed/jaad_beh
python scripts/validate_data.py --root data/processed/jaad_beh
```

## Training

```bash
# Small check of the whole pipeline (expects the pilot subset in data/processed/jaad_beh_pilot)
python scripts/train.py --config configs/pilot.yaml

# Full protocol of the paper: 150 epochs, effective batch 32, four GPUs
torchrun --nproc_per_node=4 scripts/train.py --config configs/jaad_beh.yaml --confirm-full-run
```

`--resume` continues an interrupted run. Any setting can be changed with `--set`, for example `--set train.micro_batch_size=2` for 16 GB
GPUs; gradients are then accumulated and the effective batch stays 32. A ready-made notebook for free Kaggle GPUs is described in
[docs/KAGGLE.md](docs/KAGGLE.md).

| Config                                       | Use                             |
| -------------------------------------------- | ------------------------------- |
| `jaad_beh.yaml`, `jaad_all.yaml`, `pie.yaml` | Full training on each dataset   |
| `pilot.yaml`                                 | Small check with the same model |
| `kaggle.yaml`                                | Memory settings for 16 GB GPUs  |
| `ablations/`                                 | Variants v1-v4                  |

## Evaluation and prediction

```bash
python scripts/evaluate.py --checkpoint outputs/adapt_jaad_beh/best.pt --split test
python scripts/predict.py --checkpoint outputs/adapt_jaad_beh/best.pt --manifest data/processed/jaad_beh/test.jsonl \
    --root data/processed/jaad_beh --output predictions.jsonl
python scripts/benchmark.py --config configs/jaad_beh.yaml --output outputs/benchmark.json
python scripts/run_ablations.py run --config configs/jaad_beh.yaml --variants full v2 v3 v4 --confirm-full-run
```

The best model is chosen by validation AUC only. Every use of the test set is recorded.

## Repository layout

```
adapt/            Python package
  data/           datasets, augmentation, manifests
  engine/         training loop, optimiser, checkpoints, evaluation
  evaluation/     metrics and figures
  losses/         training objective
  models/         VFE, MFE, CMGA, SCMA, TFF and the full model
  preprocessing/  annotations, clips, depth, semantics, pose
  utils/          seeds, logging, multi-GPU helpers
configs/          experiment settings
docs/             architecture, data, Kaggle, reproducibility
notebooks/        Kaggle notebook
scripts/          command-line tools
tests/            unit and integration tests
```

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest                                 # 2-7 minutes on a laptop; tests that need CUDA are skipped without a GPU
```

## Acknowledgements

This work builds on [JAAD](https://github.com/ykotseruba/JAAD), [PIE](https://github.com/aras62/PIE), the
[Pedestrian Action Benchmark](https://github.com/ykotseruba/PedestrianActionBenchmark), [timm](https://github.com/huggingface/pytorch-image-models),
[Mamba](https://github.com/state-spaces/mamba), [SegFormer](https://github.com/NVlabs/SegFormer) and
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2).

## License

The code is released under the [MIT License](LICENSE). Datasets and pretrained weights keep their own licences; SegFormer weights, for
example, are limited to non-commercial use.
