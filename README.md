<div align="center">

# ADAPT

### Adaptive Cross-Modal Fusion with Sparse Attention for Pedestrian Crossing Intention Prediction

Md Mahfuzur Rahman, A. F. M. Abdun Noor, Md Imam Ahasan, and Md Mustafizur Rahman

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)

**Will this pedestrian cross the road in the next 1–2 seconds?**<br>
ADAPT answers from 16 video frames, combining what the camera sees with how the pedestrian and vehicle move.

[Method](#method) · [Results](#results) · [Quick Start](#quick-start) · [Citation](#citation)

<img src="assets/overview.png" width="900" alt="Overview of ADAPT: 16 observed frames provide visual and kinematic inputs, which pass through five modules to predict crossing or not crossing 1 to 2 seconds ahead">

</div>

## Highlights

| Idea | In short |
| --- | --- |
| **Seven inputs** | RGB, local depth, global depth, semantics, vehicle speed, bounding box, pose |
| **Adaptive fusion** | A learned gate balances pedestrian-level and scene-level context for each sample |
| **Sparse attention** | Only the 2 strongest of 3 cross-modal links are kept, which suppresses noise |
| **Efficient motion encoding** | Mamba models movement in linear time |

## Method

<div align="center">
<img src="assets/architecture.png" width="900" alt="ADAPT architecture: a shared Swin-V2-T backbone, local and global CMGA pairs, a Mamba motion encoder, sparse cross-modal attention, and temporal feature fusion">
</div>

| Module | What it does | Code |
| --- | --- | --- |
| **VFE** · Visual Feature Encoding | One shared Swin-V2-T encodes all four image types | [`vfe.py`](adapt/models/vfe.py) |
| **CMGA** · Cross-Modality Guided Attention | Fuses local and global views with an adaptive gate | [`cmga.py`](adapt/models/cmga.py) |
| **MFE** · Motion Feature Encoding | Two Mamba layers encode speed, box, and pose | [`mfe.py`](adapt/models/mfe.py) |
| **SCMA** · Sparse Cross-Modal Attention | Keeps the top 2 of 3 links between streams | [`scma.py`](adapt/models/scma.py) |
| **TFF** · Temporal Feature Fusion | A 4-layer Transformer turns 16 frames into one probability | [`tff.py`](adapt/models/tff.py) |

## Results

| Test set | Accuracy | AUC | F1 | Precision | Recall |
| --- | :---: | :---: | :---: | :---: | :---: |
| **JAAD<sub>beh</sub>** | 0.73 | 0.70 | 0.83 | 0.74 | 0.93 |
| **JAAD<sub>all</sub>** | 0.90 | 0.86 | 0.76 | 0.72 | 0.83 |
| **PIE** | 0.91 | 0.89 | 0.92 | 0.93 | 0.91 |

**Model size:** 37.64 M parameters, 146.73 MB · **Inference:** 17.23 ms per sample (hardware not stated)

> [!NOTE]
> All results and figures are from the manuscript. They have not yet been reproduced with this version of the code.

### JAAD

<div align="center">
<img src="assets/results_jaad.png" width="760" alt="Bar charts comparing ADAPT with eleven methods on JAAD beh and JAAD all for accuracy, AUC, F1, precision, and recall">
</div>

### PIE

<div align="center">
<img src="assets/results_pie.png" width="820" alt="PIE comparison: precision-recall bubble chart and accuracy and AUC bars for ADAPT and nine other methods">
</div>

<sub>Chart axes do not start at zero.</sub>

### What matters most?

Each row changes one component. Darker red means a larger drop from the full model.

<div align="center">
<img src="assets/ablation.png" width="860" alt="Ablation heatmap: ImageNet-22K weights and dense attention cause the largest drops in accuracy and AUC across the three test settings">
</div>

## Quick Start

**1. Install** (Linux, NVIDIA GPU, PyTorch 2.5 or newer installed first)

```bash
git clone https://github.com/imamahasane/ADAPT.git
cd ADAPT
pip install -r requirements.txt
python scripts/install_mamba.py
```

**2. Prepare the data.** Download [JAAD](https://github.com/ykotseruba/JAAD) or [PIE](https://github.com/aras62/PIE) from the original providers, then follow the steps below.

<details>
<summary><b>Data preparation commands (JAAD)</b></summary>

<br>

```bash
# Select clips
python scripts/prepare_data.py select --dataset jaad_beh \
    --annotations data/raw/jaad/annotations_repo --output data/processed/jaad_beh

# Download the videos that are needed
python scripts/download_jaad_clips.py --videos data/processed/jaad_beh/videos.txt \
    --output data/raw/jaad/JAAD_clips \
    --url https://data.nvision2.eecs.yorku.ca/JAAD_dataset/data/JAAD_clips.zip

# Generate depth and semantic maps, then build the manifests
python scripts/prepare_data.py build --annotations data/raw/jaad/annotations_repo \
    --videos data/raw/jaad/JAAD_clips --poses data/raw/poses/jaad --output data/processed/jaad_beh

# Check everything
python scripts/validate_data.py --root data/processed/jaad_beh
```

Pose files (`pose_set*.pkl`) come from the [Pedestrian Action Benchmark](https://github.com/ykotseruba/PedestrianActionBenchmark).

</details>

**3. Train** on four GPUs

```bash
torchrun --nproc_per_node=4 scripts/train.py --config configs/jaad_beh.yaml --confirm-full-run
```

**4. Evaluate and predict**

```bash
python scripts/evaluate.py --checkpoint outputs/adapt_jaad_beh/best.pt --split test

python scripts/predict.py --checkpoint outputs/adapt_jaad_beh/best.pt \
    --manifest data/processed/jaad_beh/test.jsonl --root data/processed/jaad_beh \
    --output predictions.jsonl
```

Each prediction contains a crossing `probability`, a 0/1 `prediction`, and the `scma_mask` showing which links were used.

| Experiment | Configuration |
| --- | --- |
| JAAD<sub>beh</sub> · JAAD<sub>all</sub> · PIE | [`jaad_beh.yaml`](configs/jaad_beh.yaml) · [`jaad_all.yaml`](configs/jaad_all.yaml) · [`pie.yaml`](configs/pie.yaml) |
| Small pipeline check | [`pilot.yaml`](configs/pilot.yaml) |
| Ablation variants | [`ablations/`](configs/ablations) |

<details>
<summary><b>Training protocol</b></summary>

<br>

| Setting | Value |
| --- | --- |
| Input | 16 frames at 256 × 256, 80% clip overlap |
| Epochs 1–20 | Backbone frozen |
| Epochs 21–150 | Last two backbone stages fine-tuned |
| Optimiser | AdamW, learning rate 1e-4 (backbone 1e-5), weight decay 0.01 |
| Batch size | 32 (8 per GPU) |
| Model selection | Best validation AUC, early stopping after 25 epochs |

</details>

Trained weights are not available yet.

## Citation

Provisional entry, to be updated when the publication details are final.

```bibtex
@unpublished{rahman2026adapt,
  title  = {Adaptive Cross-Modal Fusion with Sparse Attention for Pedestrian Crossing Intention Prediction},
  author = {Rahman, Md Mahfuzur and Noor, A. F. M. Abdun and Ahasan, Md Imam and Rahman, Md Mustafizur},
  year   = {2026},
  note   = {Manuscript. Code: https://github.com/imamahasane/ADAPT}
}
```

## License and Acknowledgements

Code is released under the [MIT License](LICENSE). Datasets and pretrained models keep their own licenses.

ADAPT builds on MTC, [JAAD](https://github.com/ykotseruba/JAAD), [PIE](https://github.com/aras62/PIE), [timm](https://github.com/huggingface/pytorch-image-models), [Mamba](https://github.com/state-spaces/mamba), [SegFormer](https://github.com/NVlabs/SegFormer), and [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2). Questions? [Open an issue](https://github.com/imamahasane/ADAPT/issues).
