"""World model rollout quality on held-out episodes.

For each held-out episode we take `context` real frames, feed the true actions,
imagine `horizon` frames, decode them, and compare with the real frames.
Reported next to two reference points:
  * copy-last-frame: predict that nothing moves (a model must beat this)
  * VAE ceiling: encode/decode the real frames (no model can beat this)

Whole-frame SSIM is dominated by the static table, so copy-last-frame scores
well on it. `motion_mae` measures error only on pixels that actually changed
since the last context frame, which is what a verifier needs to get right.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from wmav.data.latents import SOURCES, normalize_actions, split_episodes
from wmav.models.vae import FrozenVAE
from wmav.models.world_model import WorldModel


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(a, b, data_range=255))


def motion_mask(real: np.ndarray, last: np.ndarray, thresh: int = 30) -> np.ndarray:
    """Pixels whose colour moved by more than `thresh` (summed over RGB) since `last`."""
    return np.abs(real.astype(np.int16) - last.astype(np.int16)).sum(-1) > thresh


def masked_mae(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return float("nan")
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32))[mask].mean())


@torch.no_grad()
def evaluate_rollouts(wm: WorldModel, stats: dict, vae: FrozenVAE, cache: dict, npz_dir: str | Path, source: str,
                      context: int = 2, horizon: int = 8, max_episodes: int = 100, val_fraction: float = 0.05,
                      device="cpu") -> dict:
    _, val_eps = split_episodes(len(cache["starts"]), val_fraction)
    rng = np.random.default_rng(0)
    per_step = {k: np.zeros(horizon) for k in ("ssim", "psnr", "copy_ssim", "copy_psnr", "vae_ssim")}
    motion = {k: [[] for _ in range(horizon)] for k in ("motion_mae", "copy_motion_mae", "vae_motion_mae")}
    n = 0
    examples = []
    for e in tqdm(val_eps[:max_episodes], desc=f"rollouts ({source})"):
        ep = np.load(Path(npz_dir) / f"{cache['names'][e]}.npz")
        frames, actions = ep["frames"], ep["actions"]
        if len(frames) < context + horizon:
            continue
        s = int(rng.integers(0, len(frames) - context - horizon + 1))
        real = frames[s + context : s + context + horizon]
        ctx = vae.encode(frames[s : s + context]).float()[None].to(device)
        acts = torch.from_numpy(actions[s : s + context - 1 + horizon]).float()
        acts = normalize_actions(acts, stats[source])[None].to(device)
        src = torch.tensor([SOURCES[source]], device=device)
        z = wm.rollout(ctx, acts, src)[0]
        pred = vae.decode(z)
        recon = vae.decode(vae.encode(real))
        last = frames[s + context - 1]
        for h in range(horizon):
            per_step["ssim"][h] += ssim(pred[h], real[h])
            per_step["psnr"][h] += psnr(pred[h], real[h])
            per_step["copy_ssim"][h] += ssim(last, real[h])
            per_step["copy_psnr"][h] += psnr(last, real[h])
            per_step["vae_ssim"][h] += ssim(recon[h], real[h])
            mask = motion_mask(real[h], last)
            if mask.any():
                motion["motion_mae"][h].append(masked_mae(pred[h], real[h], mask))
                motion["copy_motion_mae"][h].append(masked_mae(last, real[h], mask))
                motion["vae_motion_mae"][h].append(masked_mae(recon[h], real[h], mask))
        if len(examples) < 4:
            examples.append((real, pred))
        n += 1
    out = {k: (v / max(n, 1)).round(4).tolist() for k, v in per_step.items()}
    for k, v in motion.items():
        out[k] = [round(float(np.mean(x)), 2) if x else None for x in v]
    out["episodes"] = n
    out[f"ssim_at_{horizon}"] = out["ssim"][-1]
    return out, examples


def comparison_grid(examples: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Rows alternate real / imagined, columns are time steps."""
    rows = []
    for real, pred in examples:
        rows.append(np.concatenate(list(real), axis=1))
        rows.append(np.concatenate(list(pred), axis=1))
    return np.concatenate(rows, axis=0)
