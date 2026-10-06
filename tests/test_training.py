import torch

from wmav.data.latents import LatentWindowDataset, action_stats, split_episodes
from wmav.training.world_model_trainer import load_world_model, lr_at, train_stage


def fake_cache(episodes=6, length=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = episodes * length
    return {
        "latents": torch.randn(n, 4, 16, 16, generator=g).half(),
        "actions": torch.randn(n, 7, generator=g),
        "starts": torch.arange(episodes) * length,
        "lengths": torch.full((episodes,), length),
        "names": [f"ep{i}" for i in range(episodes)],
    }


def test_windows_stay_inside_episodes():
    cache = fake_cache(episodes=3, length=10)
    ds = LatentWindowDataset(cache, "sim", num_frames=4, stats=action_stats(cache))
    assert len(ds) == 3 * (10 - 4 + 1)
    item = ds[0]
    assert item["latents"].shape == (4, 4, 16, 16)
    assert item["actions"].shape == (3, 7)
    assert item["source"].item() == 1


def test_action_stats_ignore_padding_and_gripper():
    cache = fake_cache()
    stats = action_stats(cache)
    assert stats["mean"][6] == 0 and stats["std"][6] == 1


def test_split_is_disjoint():
    train, val = split_episodes(100, 0.1)
    assert len(val) == 10 and not set(train) & set(val)


def test_lr_schedule():
    assert lr_at(0, 100, 1.0, 10) == 0.1
    assert lr_at(10, 100, 1.0, 10) == 1.0
    assert lr_at(100, 100, 1.0, 10) < 1e-6


def test_train_stage_end_to_end(tmp_path):
    torch.save(fake_cache(seed=1), tmp_path / "bridge.pt")
    torch.save(fake_cache(seed=2), tmp_path / "sim.pt")
    cfg = {
        "model": {"dim": 32, "depth": 1, "heads": 2, "cond_dim": 16, "max_frames": 8},
        "data": {"bridge_cache": str(tmp_path / "bridge.pt"), "sim_cache": str(tmp_path / "sim.pt"), "num_frames": 4, "val_fraction": 0.2},
        "train": {
            "batch_size": 4, "lr": 1e-3, "weight_decay": 0.0, "warmup_steps": 2, "grad_clip": 1.0,
            "context_noise": 0.1, "rollout_loss_steps": 2, "rollout_loss_weight": 0.5,
            "log_every": 5, "eval_every": 5, "seed": 0,
        },
        "stages": {"pretrain": {"steps": 6, "mix": {"bridge": 1.0}}, "finetune": {"steps": 6, "mix": {"sim": 0.8, "bridge": 0.2}}},
    }
    best = train_stage(cfg, "pretrain", tmp_path / "ckpt", device="cpu")
    best2 = train_stage(cfg, "finetune", tmp_path / "ckpt", init=best, device="cpu")
    model, stats = load_world_model(best2)
    assert set(stats) == {"bridge", "sim"}
    assert (tmp_path / "ckpt" / "finetune_log.jsonl").exists()
