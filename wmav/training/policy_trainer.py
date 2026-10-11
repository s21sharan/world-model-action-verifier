"""Diffusion policy behaviour cloning with an EMA copy of the weights."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler

from wmav.data.policy_dataset import PolicyDataset
from wmav.models.diffusion_policy import DiffusionPolicy, PolicyConfig
from wmav.training.world_model_trainer import lr_at
from wmav.utils import get_device, seed_everything


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - decay)


def train_policy(cfg: dict, out_dir: str | Path, device: str | None = None) -> Path:
    seed_everything(cfg["train"]["seed"])
    dev = get_device(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tc = cfg["train"]

    pcfg = PolicyConfig(**cfg["model"])
    ds = PolicyDataset(cfg["data"]["sim_dir"], chunk=pcfg.chunk, image_size=pcfg.image_size, max_episodes=cfg["data"].get("max_episodes"))
    print(f"policy dataset: {len(ds)} samples")
    loader = DataLoader(ds, batch_size=tc["batch_size"], sampler=RandomSampler(ds, replacement=True, num_samples=tc["steps"] * tc["batch_size"]), drop_last=True)

    model = DiffusionPolicy(pcfg).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    print(f"policy: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params on {dev}")

    t0 = time.time()
    path = out_dir / "policy.pt"
    for step, b in enumerate(loader):
        b = {k: v.to(dev) for k, v in b.items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc["steps"], tc["lr"], tc["warmup_steps"])
        loss = model.loss(b["image"], b["state"], b["subgoal"], b["actions"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema_update(ema, model, tc["ema"])
        if step % tc["log_every"] == 0:
            log = {"step": step, "loss": round(loss.item(), 5), "elapsed": round(time.time() - t0, 1)}
            print(json.dumps(log))
            with open(out_dir / "policy_log.jsonl", "a") as f:
                f.write(json.dumps(log) + "\n")
        if (step + 1) % tc["save_every"] == 0 or step + 1 == tc["steps"]:
            torch.save({"model": ema.state_dict(), "config": ema.config_dict(), "action_stats": ds.stats, "step": step + 1}, path)
    return path


def load_policy(path: str | Path, device="cpu") -> tuple[DiffusionPolicy, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = DiffusionPolicy(PolicyConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["action_stats"]
