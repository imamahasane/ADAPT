
import copy
import csv
import json

import pytest
import torch

from adapt.engine.checkpoint import load_checkpoint
from adapt.engine.evaluator import predict
from adapt.engine.trainer import Trainer
from adapt.evaluation.metrics import classification_metrics
from adapt.models import build_model
from adapt.utils.distributed import Runtime
from synthetic import make_dataset

CPU = Runtime(torch.device("cpu"))


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("clips"), sizes=(("train", 4), ("val", 2), ("test", 2)), length=4)


@pytest.fixture
def run_cfg(cfg, data, tmp_path):
    cfg = copy.deepcopy(cfg)
    cfg.update(output_root=str(tmp_path), experiment_name="run", run_kind="test")
    cfg["data"].update(
        dataset="jaad_beh",
        root=str(data),
        num_workers=0,
        observation_len=4,
        **{f"{s}_manifest": str(data / f"{s}.jsonl") for s in ("train", "val", "test")},
    )
    cfg["train"].update(epochs=2, stage1_epochs=1, batch_size=2, micro_batch_size=1)
    return cfg


def test_two_stages_artifacts_and_restored_predictions(run_cfg, tmp_path):
    trainer = Trainer(run_cfg, CPU)
    start = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    after_stage1 = {}
    original = trainer._enter_stage

    def spy(stage):
        if stage == 2:
            after_stage1.update({k: v.clone() for k, v in trainer.model.state_dict().items()})
        original(stage)

    trainer._enter_stage = spy
    summary = trainer.fit()
    end = trainer.model.state_dict()

    def changed(a, b, prefix):
        return [not torch.equal(a[k], b[k]) for k in b if k.startswith(prefix) and b[k].is_floating_point()]

    assert not any(changed(start, after_stage1, "vfe.backbone."))  # stage 1: backbone frozen
    for module in ("vfe.proj", "cmga", "mfe", "scma", "tff"):
        assert any(changed(start, after_stage1, module)), module
    for frozen in ("vfe.backbone.patch_embed", "vfe.backbone.layers.0", "vfe.backbone.layers.1"):
        assert not any(changed(start, end, frozen))
    assert any(changed(after_stage1, end, "vfe.backbone.layers.2")) and any(
        changed(after_stage1, end, "vfe.backbone.layers.3")
    )

    run = tmp_path / "run"
    assert summary["status"] == "completed" and summary["epochs_finished"] == 2
    rows = list(csv.DictReader((run / "history.csv").open()))
    assert [r["stage"] for r in rows] == ["1", "2"]
    assert json.loads((run / "metadata.json").read_text())["gradient_accumulation"] == 2
    assert all((run / f).exists() for f in ("config.yaml", "summary.json", "train.log", "best.pt", "last.pt"))

    best = load_checkpoint(run / "best.pt")
    model = build_model(best["config"], load_pretrained=False)
    model.load_state_dict(best["model"])
    out = predict(model, trainer.val_loader, CPU.device, amp=False)
    assert classification_metrics(out["prob"], out["label"]) == pytest.approx(best["val"])


def test_interrupted_run_equals_uninterrupted_run(run_cfg, tmp_path):
    """Stop in the middle of epoch 1, restart in a new Trainer, and compare all weights with an unbroken run."""
    whole = Trainer({**run_cfg, "experiment_name": "whole"}, CPU)
    whole.fit()

    first = Trainer(run_cfg, CPU)
    assert first.fit(max_hours=1e-9)["status"] == "out_of_time"
    assert load_checkpoint(tmp_path / "run/last.pt")["micro_step"] == 2  # one optimiser step done, one left
    torch.manual_seed(12345)  # a new session starts with unrelated generators
    second = Trainer(run_cfg, CPU, resume=True)
    assert second.fit()["status"] == "completed"

    a, b = whole.model.state_dict(), second.model.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    drop = ("train_seconds", "epoch_seconds")
    assert [{k: v for k, v in r.items() if k not in drop} for r in whole.history] == [
        {k: v for k, v in r.items() if k not in drop} for r in second.history
    ]


def test_safety_checks(run_cfg, tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run/last.pt").write_bytes(b"x")
    with pytest.raises(FileExistsError, match="--resume"):
        Trainer(run_cfg, CPU)
    leaking = copy.deepcopy(run_cfg)
    leaking["experiment_name"] = "leak"
    leaking["data"]["val_manifest"] = leaking["data"]["train_manifest"]
    with pytest.raises(ValueError, match="leakage"):
        Trainer(leaking, CPU)
    uneven = copy.deepcopy(run_cfg)
    uneven["experiment_name"] = "uneven"
    uneven["train"].update(batch_size=3, micro_batch_size=2)
    with pytest.raises(ValueError, match="multiple"):
        Trainer(uneven, CPU)


def test_early_stopping(run_cfg):
    run_cfg["train"].update(epochs=6, stage1_epochs=6, early_stopping_patience=1)
    trainer = Trainer(run_cfg, CPU)
    trainer.best_auc = 1.0  # nothing can improve on this
    assert trainer.fit() == {**trainer_summary(), "best_val_auc": 1.0}


def trainer_summary():
    return {"status": "early_stopped", "run_kind": "test", "epochs_finished": 1, "best_epoch": 1}
