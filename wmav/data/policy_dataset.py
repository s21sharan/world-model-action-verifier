"""Behaviour-cloning dataset for the diffusion policy, built from MuJoCo rollouts.

State is goal-relative (21 dims, positions in decimetres): ee xyz, gripper
opening, offset from the gripper to the subgoal's object, offset to its target
(a plate or another block; zero for "lift"), offsets to all three blocks, the
gripper yaw and the yaw the gripper must turn to line up with the object.
See `make_state`.

Labels are the expert's clean actions: in noisy demos the noise is executed
(so the policy sees off-course states) but not imitated, as in DART.
Perturbed episodes are skipped (their random bursts are not good labels), and
so are episodes that failed. Images are stored at 64x64 so the whole set fits
in memory on a laptop.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

from wmav.envs.tabletop import PLATE_POS, PLATES
from wmav.envs.tasks import TARGETS, Subgoal
from wmav.models.diffusion_policy import subgoal_ids


POS_SCALE = 10.0  # metres -> decimetres


def make_state(ee: np.ndarray, blocks: np.ndarray, subgoal: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """ee: [..., 4] (xyz + gripper opening); blocks: [..., 9] (xyz of red, green,
    blue); subgoal: [..., 3] ids from `subgoal_ids`; yaw: [..., 4] (gripper,
    then red, green, blue block). Returns [..., 21]."""
    ee = np.asarray(ee, dtype=np.float32)
    lead = ee.shape[:-1]
    blocks = np.asarray(blocks, dtype=np.float32).reshape(*lead, 3, 3)
    subgoal = np.asarray(subgoal).reshape(*lead, 3)
    # candidate target positions in TARGETS order: plates, blocks, then "none"
    plates = np.broadcast_to(np.stack([PLATE_POS[p] for p in PLATES]).astype(np.float32), (*lead, 2, 3))
    targets = np.concatenate([plates, blocks, np.zeros((*lead, 1, 3), np.float32)], axis=-2)
    obj = np.take_along_axis(blocks, subgoal[..., 1, None, None].repeat(3, -1), axis=-2)[..., 0, :]
    tgt = np.take_along_axis(targets, subgoal[..., 2, None, None].repeat(3, -1), axis=-2)[..., 0, :]
    pos = ee[..., :3]
    tgt_off = np.where(subgoal[..., 2:3] == TARGETS.index("none"), 0.0, tgt - pos)
    offsets = (blocks - pos[..., None, :]).reshape(*lead, 9)
    yaw = np.asarray(yaw, dtype=np.float32).reshape(*lead, 4)
    obj_yaw = np.take_along_axis(yaw[..., 1:], subgoal[..., 1:2], axis=-1)
    yaw_feats = np.concatenate([yaw[..., :1], obj_yaw - yaw[..., :1]], axis=-1)
    space = np.concatenate([pos, ee[..., 3:] / POS_SCALE, obj - pos, tgt_off, offsets], axis=-1) * POS_SCALE
    return np.concatenate([space, yaw_feats], axis=-1).astype(np.float32)


def resize(frames: np.ndarray, size: int) -> np.ndarray:
    if frames.shape[1] == size:
        return frames
    return np.stack([np.asarray(Image.fromarray(f).resize((size, size), Image.BILINEAR)) for f in frames])


class PolicyDataset(Dataset):
    def __init__(self, npz_dir: str | Path, chunk: int = 16, image_size: int = 64, max_episodes: int | None = None,
                 files: list[Path] | None = None, augment: bool = True):
        files = files if files is not None else sorted(Path(npz_dir).glob("*.npz"))
        if max_episodes:
            files = files[:max_episodes]
        self.chunk = chunk
        self.augment = augment
        images, states, actions, subgoals, index = [], [], [], [], []
        offset = 0
        for f in tqdm(files, desc="loading demos"):
            ep = np.load(f)
            if str(ep["mode"]) == "perturbed" or not bool(ep["success"]):
                continue
            T = len(ep["actions"])
            sgs = [subgoal_ids(Subgoal(*row)) for row in ep["subgoals"]]
            images.append(resize(ep["frames"][:T], image_size))
            sg_t = torch.stack([sgs[i] for i in ep["subgoal_index"]])
            states.append(make_state(ep["ee"][:T], ep["objects"][:T], sg_t.numpy(), ep["yaw"][:T]))
            actions.append(ep["expert_actions"])
            subgoals.append(sg_t)
            index += [(offset + t, offset + T) for t in range(T)]  # (step, episode end)
            offset += T
        if not images:
            raise ValueError("no usable episodes")
        self.images = torch.from_numpy(np.concatenate(images))
        self.states = torch.from_numpy(np.concatenate(states))
        self.actions = torch.from_numpy(np.concatenate(actions))
        self.subgoals = torch.cat(subgoals)
        self.index = index
        pose = self.actions[:, :6]
        self.stats = {"mean": torch.zeros(7), "std": torch.ones(7)}
        self.stats["mean"][:6] = pose.mean(0)
        self.stats["std"][:6] = pose.std(0).clamp_min(1e-4)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        t, end = self.index[i]
        idx = torch.arange(t, t + self.chunk).clamp(max=end - 1)
        chunk = self.actions[idx].clone()
        # past the episode end: hold still and keep the gripper as it was
        pad = torch.arange(t, t + self.chunk) >= end
        chunk[pad, :6] = 0.0
        chunk = (chunk - self.stats["mean"]) / self.stats["std"]
        img = self.images[t]
        if self.augment:
            img = random_shift(img, 4)
        return {"image": img, "state": self.states[t], "subgoal": self.subgoals[t], "actions": chunk}


def random_shift(img: torch.Tensor, pad: int) -> torch.Tensor:
    h, w, _ = img.shape
    padded = torch.nn.functional.pad(img.permute(2, 0, 1), (pad, pad, pad, pad), mode="replicate").permute(1, 2, 0)
    dy, dx = np.random.randint(0, 2 * pad + 1, size=2)
    return padded[dy : dy + h, dx : dx + w]
