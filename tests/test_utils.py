import pytest
import torch

from wmav.utils import get_device, load_config, seed_everything


def test_load_config_with_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("train:\n  lr: 0.1\n  steps: 10\n")
    cfg = load_config(p, ["train.lr=1e-4", "train.new.deep=[1, 2]", "top=hello"])
    assert cfg["train"]["lr"] == 1e-4
    assert cfg["train"]["steps"] == 10
    assert cfg["train"]["new"]["deep"] == [1, 2]
    assert cfg["top"] == "hello"


def test_bad_override_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("a: 1\n")
    with pytest.raises(ValueError):
        load_config(p, ["no_equals_sign"])


def test_explicit_device():
    assert get_device("cpu").type == "cpu"


def test_seed_everything_repeatable():
    seed_everything(3)
    a = torch.rand(3)
    seed_everything(3)
    assert torch.equal(a, torch.rand(3))
