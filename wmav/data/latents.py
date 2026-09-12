"""Pre-encode episodes into VAE latents and serve fixed-length training windows.

Encoding once up front means world-model training never touches the VAE, which
is what makes training on a laptop GPU practical.

Cache layout (one .pt per source):
    latents   float16 [N, 4, 16, 16]  all frames, episodes concatenated
    actions   float32 [N, 7]          action taken *from* each frame (last frame of an episode: zeros)
    starts    int64   [E]             index of each episode's first frame
    lengths   int64   [E]             frames per episode
    names     list[str]               source file stems
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from wmav.models.vae import FrozenVAE

SOURCES = {"bridge": 0, "sim": 1}
POSE_DIMS = slice(0, 6)  # gripper (dim 6) is already in [0, 1]


def build_cache(npz_dir: str | Path, out_path: str | Path, vae: FrozenVAE, batch_size: int = 64) -> dict:
    files = sorted(Path(npz_dir).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no .npz episodes in {npz_dir}")
    latents, actions, starts, lengths, names = [], [], [], [], []
    cursor = 0
    for f in tqdm(files, desc=f"encoding {Path(npz_dir).name}"):
        ep = np.load(f)
        frames, acts = ep["frames"], ep["actions"]
        z = vae.encode_batched(frames, batch_size).half()
        padded = np.zeros((len(frames), 7), dtype=np.float32)
        padded[: len(acts)] = acts
        latents.append(z)
        actions.append(torch.from_numpy(padded))
        starts.append(cursor)
        lengths.append(len(frames))
        names.append(f.stem)
        cursor += len(frames)
    cache = {
        "latents": torch.cat(latents),
        "actions": torch.cat(actions),
        "starts": torch.tensor(starts),
        "lengths": torch.tensor(lengths),
        "names": names,
    }
    torch.save(cache, out_path)
    return cache


def action_stats(cache: dict) -> dict[str, torch.Tensor]:
    """Mean/std over real (non-padding) actions, pose dims only."""
    mask = torch.ones(len(cache["actions"]), dtype=torch.bool)
    ends = cache["starts"] + cache["lengths"] - 1
    mask[ends] = False
    a = cache["actions"][mask]
    mean, std = torch.zeros(7), torch.ones(7)
    mean[POSE_DIMS] = a[:, POSE_DIMS].mean(0)
    std[POSE_DIMS] = a[:, POSE_DIMS].std(0).clamp_min(1e-4)
    return {"mean": mean, "std": std}


def normalize_actions(actions: torch.Tensor, stats: dict) -> torch.Tensor:
    return (actions - stats["mean"].to(actions)) / stats["std"].to(actions)


class LatentWindowDataset(Dataset):
    """Fixed-length windows of `num_frames` latents with the `num_frames - 1` actions between them."""

    def __init__(self, cache: dict, source: str, num_frames: int, stats: dict, episodes: list[int] | None = None):
        self.cache = cache
        self.source_id = SOURCES[source]
        self.num_frames = num_frames
        self.stats = stats
        episodes = range(len(cache["starts"])) if episodes is None else episodes
        self.index = [
            int(cache["starts"][e]) + o
            for e in episodes
            for o in range(int(cache["lengths"][e]) - num_frames + 1)
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        s = self.index[i]
        z = self.cache["latents"][s : s + self.num_frames].float()
        a = self.cache["actions"][s : s + self.num_frames - 1]
        return {
            "latents": z,
            "actions": normalize_actions(a, self.stats),
            "source": torch.tensor(self.source_id),
        }


def split_episodes(n: int, val_fraction: float = 0.05, seed: int = 0) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n).tolist()
    n_val = max(1, int(n * val_fraction))
    return sorted(perm[n_val:]), sorted(perm[:n_val])
