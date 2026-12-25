from pathlib import Path

import pytest

from adapt.config import load_config, parse_overrides

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_pilot_and_full_share_the_model():
    models = [load_config(CONFIGS / f"{n}.yaml")["model"] for n in ("pilot", "full", "jaad_beh", "jaad_all", "pie")]
    assert all(m == models[0] for m in models)
    assert models[0]["mfe"]["implementation"] == "official" and models[0]["vfe"]["pretrained"]


@pytest.mark.parametrize("name", ["jaad_beh", "jaad_all", "pie"])
def test_full_protocol_values(name):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    t = cfg["train"]
    assert (t["epochs"], t["stage1_epochs"], t["batch_size"], t["early_stopping_patience"]) == (150, 20, 32, 25)
    assert (t["lr"], t["backbone_lr"], t["layer_decay"], t["weight_decay"]) == (1e-4, 1e-5, 0.8, 0.01)
    assert (t["warmup_fraction"], t["grad_clip"], t["mu"]) == (0.05, 1.0, 1e-3)
    assert t["requires_confirmation"] and cfg["run_kind"] == "full" and cfg["data"]["dataset"] == name


def test_pilot_is_marked_and_kaggle_keeps_the_effective_batch():
    pilot, kaggle = load_config(CONFIGS / "pilot.yaml"), load_config(CONFIGS / "kaggle.yaml")
    assert pilot["run_kind"] == "pilot" and not pilot["train"]["requires_confirmation"]
    assert kaggle["train"]["batch_size"] == 32


def test_unknown_keys_are_rejected():
    with pytest.raises(KeyError, match="epoch"):
        load_config(CONFIGS / "pilot.yaml", parse_overrides(["train.epoch=3"]))


def test_mamba_wheel_name_matches_the_official_release():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from install_mamba import wheel_name

    # Names as listed on github.com/state-spaces/mamba/releases/tag/v2.3.2.post1
    assert (
        wheel_name("2.10.0+cu128", "12.8", True, (3, 12))
        == "mamba_ssm-2.3.2.post1+cu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
    )
    assert (
        wheel_name("2.6.0+cu118", "11.8", False, (3, 11))
        == "mamba_ssm-2.3.2.post1+cu11torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
    )
