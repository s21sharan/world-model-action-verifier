import numpy as np
import torch

from wmav.eval.summary import summarize
from wmav.eval.wm_metrics import comparison_grid, evaluate_rollouts, psnr, ssim
from wmav.models.world_model import WorldModel, WorldModelConfig
from wmav.verify.agent import EpisodeResult, StepRecord
from tests.test_verify import FakeVAE


def rec(chosen, deltas, rounds=1):
    return StepRecord("sg", chosen, [0.0] * len(deltas), rounds, False, deltas, {})


def test_summary_counts_blocked_failures():
    base = [EpisodeResult(0, s, "baseline", s % 2 == 0, 10, 2, [], [0.1, 0.1]) for s in range(4)]
    ver = [
        EpisodeResult(0, 0, "verify", True, 10, 2, [], [0.3, 0.3], [rec(1, [-1.0, 0.5]), rec(0, [0.2, 0.1])]),
        EpisodeResult(0, 1, "verify", True, 10, 2, [], [0.3, 0.3], [rec(0, [-1.0, 0.5], rounds=2), rec(1, [-0.8, -0.9])]),
    ]
    s = summarize(base + ver)
    assert s["baseline"]["success_rate"] == 0.5
    v = s["verify"]
    assert v["first_sample_failing"] == 3
    assert v["failing_blocked"] == 1  # only the first record swapped a failing chunk for a good one
    assert v["chosen_failing_rate"] == 0.5
    assert v["resample_rate"] == 0.25
    assert abs(s["inference_cost_ratio"] - 3.0) < 1e-9


def test_image_metrics_identity():
    img = np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    assert ssim(img, img) == 1.0
    assert psnr(img, np.clip(img.astype(int) + 5, 0, 255).astype(np.uint8)) > 30


def test_evaluate_rollouts_runs(tmp_path):
    rng = np.random.default_rng(0)
    names = []
    for i in range(4):
        np.savez(tmp_path / f"ep{i}.npz", frames=rng.integers(0, 255, (12, 128, 128, 3), dtype=np.uint8),
                 actions=rng.normal(size=(11, 7)).astype(np.float32))
        names.append(f"ep{i}")
    cache = {"starts": torch.arange(4) * 12, "names": names}
    wm = WorldModel(WorldModelConfig(dim=32, depth=1, heads=2, cond_dim=16, max_frames=12)).eval()
    stats = {"sim": {"mean": torch.zeros(7), "std": torch.ones(7)}}
    m, ex = evaluate_rollouts(wm, stats, FakeVAE(), cache, tmp_path, "sim", horizon=4, val_fraction=0.5)
    assert m["episodes"] == 2 and len(m["ssim"]) == 4
    assert comparison_grid(ex).shape == (4 * 128, 4 * 128, 3)


def test_motion_mask_and_masked_mae():
    from wmav.eval.wm_metrics import masked_mae, motion_mask

    last = np.zeros((4, 4, 3), dtype=np.uint8)
    real = last.copy()
    real[0, 0] = 200
    mask = motion_mask(real, last)
    assert mask.sum() == 1
    assert masked_mae(last, real, mask) == 200
    assert np.isnan(masked_mae(last, real, np.zeros_like(mask)))
