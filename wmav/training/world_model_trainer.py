"""World model training loop (pretrain on Bridge, fine-tune on MuJoCo)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from wmav.data.latents import LatentWindowDataset, action_stats, split_episodes
from wmav.models.world_model import WorldModel, WorldModelConfig
from wmav.utils import get_device, seed_everything


def lr_at(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def load_sources(cfg: dict, names: list[str]) -> dict:
    """Load each needed latent cache with its own action stats and episode split."""
    out = {}
    for name in names:
        cache = torch.load(cfg["data"][f"{name}_cache"], weights_only=False)
        stats = action_stats(cache)
        train_eps, val_eps = split_episodes(len(cache["starts"]), cfg["data"]["val_fraction"])
        nf = cfg["data"]["num_frames"]
        out[name] = {
            "stats": stats,
            "train": LatentWindowDataset(cache, name, nf, stats, train_eps),
            "val": LatentWindowDataset(cache, name, nf, stats, val_eps),
        }
    return out


def make_loader(sources: dict, mix: dict[str, float], split: str, batch_size: int, num_samples: int) -> DataLoader:
    datasets = [sources[n][split] for n in mix]
    weights = []
    for n, d in zip(mix, datasets):
        weights += [mix[n] / len(d)] * len(d)
    sampler = WeightedRandomSampler(weights, num_samples=num_samples, replacement=True)
    return DataLoader(ConcatDataset(datasets), batch_size=batch_size, sampler=sampler, drop_last=True)


def compute_loss(model: WorldModel, batch: dict, context_noise: float, rollout_steps: int, rollout_weight: float):
    z, a, s = batch["latents"], batch["actions"], batch["source"]
    inp = z[:, :-1]
    if context_noise > 0 and model.training:
        sigma = torch.rand(z.shape[0], 1, 1, 1, 1, device=z.device) * context_noise
        inp = inp + sigma * torch.randn_like(inp)
    pred = model(inp, a, s)
    loss = F.mse_loss(pred, z[:, 1:])
    logs = {"loss_1step": loss.item()}
    if rollout_steps > 0:
        # feed the model its own predictions for the last k frames
        k = rollout_steps
        frames = z[:, : -k]
        for _ in range(k):
            t = frames.shape[1]
            nxt = model(frames, a[:, :t], s)[:, -1:]
            frames = torch.cat([frames, nxt], dim=1)
        r_loss = F.mse_loss(frames[:, -k:], z[:, -k:])
        loss = loss + rollout_weight * r_loss
        logs["loss_rollout"] = r_loss.item()
    return loss, logs


@torch.no_grad()
def evaluate(model: WorldModel, loader: DataLoader, device, max_batches: int = 20) -> float:
    model.eval()
    total, n = 0.0, 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        pred = model(batch["latents"][:, :-1], batch["actions"], batch["source"])
        total += F.mse_loss(pred, batch["latents"][:, 1:]).item()
        n += 1
    model.train()
    return total / max(n, 1)


def train_stage(cfg: dict, stage: str, out_dir: str | Path, init: str | Path | None = None, device: str | None = None) -> Path:
    seed_everything(cfg["train"]["seed"])
    dev = get_device(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    st = cfg["stages"][stage]
    tcfg = {**cfg["train"], **{k: v for k, v in st.items() if k not in ("steps", "mix")}}
    mix = st["mix"]

    # stats come from every source the checkpoint will ever be used with
    sources = load_sources(cfg, sorted(set(mix) | {"bridge", "sim"} & set(_available(cfg))))
    model_cfg = WorldModelConfig(**cfg["model"])
    model = WorldModel(model_cfg).to(dev)
    if init:
        ckpt = torch.load(init, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"initialised from {init}")
    print(f"world model: {model.num_params() / 1e6:.1f}M params on {dev}")

    steps = st["steps"]
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"], betas=(0.9, 0.95))
    train_loader = make_loader(sources, mix, "train", tcfg["batch_size"], steps * tcfg["batch_size"])
    val_loaders = {n: make_loader(sources, {n: 1.0}, "val", tcfg["batch_size"], 20 * tcfg["batch_size"]) for n in mix}
    log_path = out_dir / f"{stage}_log.jsonl"
    best = float("inf")
    t0 = time.time()
    model.train()
    for step, batch in enumerate(train_loader):
        batch = {k: v.to(dev) for k, v in batch.items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, tcfg["lr"], tcfg["warmup_steps"])
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=tcfg.get("amp", False)):
            loss, logs = compute_loss(model, batch, tcfg["context_noise"], tcfg["rollout_loss_steps"], tcfg["rollout_loss_weight"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        opt.step()

        if step % tcfg["log_every"] == 0:
            logs.update(step=step, lr=opt.param_groups[0]["lr"], elapsed=round(time.time() - t0, 1))
            print(json.dumps(logs))
            with open(log_path, "a") as f:
                f.write(json.dumps(logs) + "\n")
        if (step + 1) % tcfg["eval_every"] == 0 or step + 1 == steps:
            vals = {f"val_{n}": evaluate(model, l, dev) for n, l in val_loaders.items()}
            vals["step"] = step + 1
            print(json.dumps(vals))
            with open(log_path, "a") as f:
                f.write(json.dumps(vals) + "\n")
            score = sum(v for k, v in vals.items() if k.startswith("val_"))
            save_checkpoint(model, sources, out_dir / f"{stage}_last.pt", step + 1)
            if score < best:
                best = score
                save_checkpoint(model, sources, out_dir / f"{stage}_best.pt", step + 1)
    return out_dir / f"{stage}_best.pt"


def _available(cfg: dict) -> list[str]:
    return [n for n in ("bridge", "sim") if Path(cfg["data"][f"{n}_cache"]).exists()]


def save_checkpoint(model: WorldModel, sources: dict, path: Path, step: int) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "config": model.config_dict(),
            "action_stats": {n: s["stats"] for n, s in sources.items()},
            "step": step,
        },
        path,
    )


def load_world_model(path: str | Path, device: str | torch.device = "cpu") -> tuple[WorldModel, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = WorldModel(WorldModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["action_stats"]
