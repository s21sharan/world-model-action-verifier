import numpy as np
import torch

from wmav.data.policy_dataset import PolicyDataset, random_shift
from wmav.data.sim_rollouts import generate_episode
from wmav.envs.tasks import Subgoal
from wmav.models.diffusion_policy import DiffusionPolicy, PolicyConfig, cosine_beta_schedule, subgoal_ids

TINY = PolicyConfig(dim=64, depth=1, heads=2, diffusion_steps=20, sample_steps=4)


def obs(b=2):
    return (
        torch.randint(0, 255, (b, 64, 64, 3), dtype=torch.uint8),
        torch.randn(b, 13),
        torch.stack([subgoal_ids(Subgoal("pick_place", "red_block", "plate_left"))] * b),
    )


def test_beta_schedule_valid():
    b = cosine_beta_schedule(100)
    assert b.shape == (100,) and (b > 0).all() and (b < 1).all()


def test_loss_is_finite_and_backprops():
    p = DiffusionPolicy(TINY)
    img, st, sg = obs()
    loss = p.loss(img, st, sg, torch.randn(2, 16, 7))
    loss.backward()
    assert torch.isfinite(loss)
    assert p.image_enc.proj.weight.grad is not None


def test_sample_shape_and_diversity():
    p = DiffusionPolicy(TINY).eval()
    img, st, sg = obs(1)
    out = p.sample(img, st, sg, num_samples=8, generator=torch.Generator().manual_seed(0))
    assert out.shape == (8, 16, 7)
    assert out.std(0).mean() > 0  # different noise -> different candidates


def test_random_shift_keeps_shape():
    img = torch.randint(0, 255, (64, 64, 3), dtype=torch.uint8)
    assert random_shift(img, 4).shape == img.shape


def test_policy_dataset_from_rollouts(tmp_path):
    for i, mode in enumerate(["clean", "noisy", "perturbed"]):
        np.savez_compressed(tmp_path / f"sim_{i:06d}.npz", **generate_episode(i, mode))
    ds = PolicyDataset(tmp_path, chunk=16)
    item = ds[len(ds) - 1]  # last step: chunk runs past the episode end
    assert item["image"].shape == (64, 64, 3)
    assert item["actions"].shape == (16, 7)
    assert item["subgoal"].shape == (3,)
    raw = item["actions"] * ds.stats["std"] + ds.stats["mean"]
    assert torch.allclose(raw[-1, :6], torch.zeros(6), atol=1e-5)  # padded with "hold still"


def test_make_state_uses_scaled_offsets():
    from wmav.data.policy_dataset import make_state

    ee = np.array([0.1, 0.0, 0.2, 1.0])
    blocks = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.2, 0.3, 0.0, 0.2])
    s = make_state(ee, blocks)
    assert s.shape == (13,)
    np.testing.assert_allclose(s[4:7], [0.0, 0.0, -2.0], atol=1e-5)  # red block 20 cm below
    np.testing.assert_allclose(s[10:13], [2.0, 0.0, 0.0], atol=1e-5)
    assert make_state(np.stack([ee] * 5), np.stack([blocks] * 5)).shape == (5, 13)
