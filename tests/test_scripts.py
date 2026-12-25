import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import torch
import yaml

from adapt.config import load_config
from synthetic import make_dataset

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args, ok=True):
    env = {**os.environ, "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *map(str, args)], capture_output=True, text=True, env=env
    )
    assert (result.returncode == 0) == ok, result.stdout[-2000:] + result.stderr[-4000:]
    return result.stdout + result.stderr


def write_config(folder: Path, data: Path, **train) -> Path:
    cfg = load_config(ROOT / "configs" / "pilot.yaml")
    cfg.update(output_root=str(folder), experiment_name="run", run_kind="test")
    cfg["model"]["vfe"]["pretrained"] = False
    cfg["model"]["mfe"]["implementation"] = "reference"
    cfg["data"].update(
        root=str(data),
        num_workers=0,
        observation_len=4,
        **{f"{s}_manifest": str(data / f"{s}.jsonl") for s in ("train", "val", "test")},
    )
    cfg["train"].update(
        {"epochs": 1, "stage1_epochs": 1, "batch_size": 2, "micro_batch_size": 1, "amp": False, **train}
    )
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("clips"), sizes=(("train", 4), ("val", 4), ("test", 4)), length=4)


def test_train_evaluate_predict_and_figures(tmp_path, data):
    config = write_config(tmp_path, data)
    run("train.py", "--config", config, "--device", "cpu")
    best = tmp_path / "run" / "best.pt"
    run("evaluate.py", "--checkpoint", best, "--split", "test", "--device", "cpu")
    out = tmp_path / "run" / "eval_test"
    for name in ("roc_curve", "pr_curve", "confusion_matrix", "scma_attention"):
        assert (out / f"{name}.png").stat().st_size > 0 and (out / f"{name}.pdf").stat().st_size > 0
    assert json.loads((out / "report.json").read_text())["samples"] == 4
    assert "already used" in run("evaluate.py", "--checkpoint", best, "--split", "test", "--device", "cpu", ok=False)
    assert "best.pt" in run("evaluate.py", "--checkpoint", best.with_name("last.pt"), "--split", "val", ok=False)

    predictions = tmp_path / "predictions.jsonl"
    run(
        "predict.py",
        "--checkpoint",
        best,
        "--manifest",
        data / "test.jsonl",
        "--root",
        data,
        "--output",
        predictions,
        "--device",
        "cpu",
    )
    rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    csv_rows = [line.split(",") for line in (out / "predictions.csv").read_text().splitlines()[1:]]
    assert {r["sample_id"]: r["probability"] for r in rows} == pytest.approx(
        {r[0]: float(r[2]) for r in csv_rows}, abs=1e-5
    )
    assert all(sum(keys) == 2 for r in rows for frame in r["scma_mask"] for keys in frame)

    text = run(
        "make_figures.py", "--run", tmp_path / "run", "--reports", out / "report.json", "--output", tmp_path / "figures"
    )
    assert "only full-scale test results" in text  # a non-full result never enters the published comparison
    assert (tmp_path / "figures" / "training_curves.png").exists()


def test_benchmark_reports_all_quantities(tmp_path, data):
    config = write_config(tmp_path, data)
    run(
        "benchmark.py",
        "--config",
        config,
        "--device",
        "cpu",
        "--batch-sizes",
        1,
        2,
        "--warmup",
        1,
        "--runs",
        2,
        "--output",
        tmp_path / "b.json",
    )
    report = json.loads((tmp_path / "b.json").read_text())
    # 37,376,369 at 16 frames; these clips have 4, so the position embedding is 12 x 384 values smaller.
    assert report["parameters"] == 37_376_369 - 12 * 384
    assert [r["batch_size"] for r in report["by_batch_size"]] == [1, 2]
    assert report["mamba_implementation"] == "reference" and report["latency_ms"]["median"] > 0


def test_validation_finds_missing_images_and_leakage(tmp_path):
    data = make_dataset(tmp_path, sizes=(("train", 2), ("val", 2), ("test", 2)), length=16)
    assert "All checks passed" in run("validate_data.py", "--root", data)
    next(data.glob("global/*/*_depth.png")).unlink()
    (data / "val.jsonl").write_text((data / "train.jsonl").read_text())
    text = run("validate_data.py", "--root", data, ok=False)
    assert "problems" in text and "video" in text


def test_full_scale_and_ablations_need_confirmation():
    assert "confirm-full-run" in run("train.py", "--config", ROOT / "configs/jaad_beh.yaml", ok=False)
    assert "confirm-full-run" in run("run_ablations.py", "run", "--config", ROOT / "configs/jaad_beh.yaml", ok=False)
    assert "v1-checkpoint" in run(
        "run_ablations.py", "run", "--config", ROOT / "configs/jaad_beh.yaml", "--variants", "v1", ok=False
    )


def test_kaggle_package_is_private_and_complete(tmp_path, data):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"x")
    run("make_kaggle_package.py", "--data", data, "--weights", weights, "--output", tmp_path / "k", "--user", "someone")
    kernel = json.loads((tmp_path / "k/notebook/kernel-metadata.json").read_text())
    assert kernel["is_private"] is True and (tmp_path / "k/notebook" / kernel["code_file"]).exists()
    code = zipfile.ZipFile(tmp_path / "k/code/adapt-code.zip").namelist()
    assert "ADAPT/adapt/data/manifest.py" in code and "ADAPT/README.md" in code
    assert not any(n.startswith(("ADAPT/data", "ADAPT/outputs")) or "__pycache__" in n for n in code)
    (archive,) = (tmp_path / "k/data").glob("*.zip")
    images = {p.relative_to(data).as_posix() for f in ("global", "local") for p in (data / f).rglob("*") if p.is_file()}
    assert images == {
        n.split("/", 1)[1] for n in zipfile.ZipFile(archive).namelist() if "/global/" in n or "/local/" in n
    }


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="needs gloo")
def test_two_process_training_completes_and_saves_plain_weights(tmp_path, data):
    config = write_config(tmp_path, data, epochs=2)
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=2",
        "--master_port=29533",
        str(ROOT / "scripts/train.py"),
        "--config",
        str(config),
        "--device",
        "cpu",
    ]
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "2",
        "CUDA_VISIBLE_DEVICES": "",
        "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo",
    }
    result = subprocess.run(command, capture_output=True, text=True, env=env, timeout=600)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-6000:]
    state = torch.load(tmp_path / "run" / "best.pt", map_location="cpu", weights_only=True)
    assert not any(k.startswith("module.") for k in state["model"])
    assert (tmp_path / "run" / "history.csv").read_text().count(
        "\n"
    ) == 3  # header and two epochs, written by one process


def test_saved_mamba_wheel_is_only_used_for_the_same_environment(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import install_mamba

    monkeypatch.setattr(install_mamba, "build_folder", lambda: "torch2.11.0-cuda13.0-py3.13")
    other = tmp_path / "torch2.10.0-cuda12.8-py3.12" / f"mamba_ssm-{install_mamba.VERSION}-cp312-cp312-linux_x86_64.whl"
    other.parent.mkdir()
    other.touch()
    assert install_mamba.saved_wheel([tmp_path]) is None
    same = tmp_path / "torch2.11.0-cuda13.0-py3.13" / f"mamba_ssm-{install_mamba.VERSION}-cp313-cp313-linux_x86_64.whl"
    same.parent.mkdir()
    same.touch()
    assert install_mamba.saved_wheel([tmp_path / "missing", tmp_path]) == same


def test_pilot_label_fits_inside_small_figures():
    import matplotlib.pyplot as plt

    from adapt.evaluation import plots

    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    plots._title(ax, "Precision-recall, AP = 0.488", "pilot")
    fig.canvas.draw()
    box = ax._left_title.get_window_extent()
    assert "not a research result" in ax._left_title.get_text()
    assert box.x1 <= fig.bbox.x1
    plt.close(fig)
