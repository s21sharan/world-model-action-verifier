"""BridgeData V2 subset loader.

Pulls episodes from the public LeRobot conversion of BridgeData V2 on the
Hugging Face Hub (no token needed), decodes the primary camera, resizes to
128x128, and writes one .npz per episode in the same format as the MuJoCo
rollouts:
    frames  uint8   [T, 128, 128, 3]
    actions float32 [T-1, 7]   (dx, dy, dz, droll, dpitch, dyaw, gripper)
    instruction str
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm

REPO_ID = "IPEC-COMMUNITY/bridge_orig_lerobot"
TOTAL_EPISODES = 53192
CHUNK_SIZE = 1000
CAMERA = "observation.images.image_0"


def select_episodes(n: int, seed: int = 0) -> list[int]:
    """Random subset across the whole dataset, so scenes aren't all from one chunk."""
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(TOTAL_EPISODES, size=n, replace=False).tolist())


def _paths(ep: int) -> tuple[str, str]:
    chunk = ep // CHUNK_SIZE
    data = f"data/chunk-{chunk:03d}/episode_{ep:06d}.parquet"
    video = f"videos/chunk-{chunk:03d}/{CAMERA}/episode_{ep:06d}.mp4"
    return data, video


def load_tasks(cache_dir: Path) -> dict[int, str]:
    path = hf_hub_download(REPO_ID, "meta/tasks.jsonl", repo_type="dataset", cache_dir=cache_dir)
    tasks = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            tasks[int(row["task_index"])] = row["task"]
    return tasks


def decode_video(path: str | Path, size: int = 128) -> np.ndarray:
    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            img = frame.to_image().resize((size, size), Image.BILINEAR)
            frames.append(np.asarray(img))
    return np.stack(frames)


def convert_episode(ep: int, out_dir: Path, cache_dir: Path, tasks: dict[int, str], size: int = 128) -> bool:
    out = out_dir / f"bridge_{ep:06d}.npz"
    if out.exists():
        return True
    data_file, video_file = _paths(ep)
    try:
        table = pd.read_parquet(hf_hub_download(REPO_ID, data_file, repo_type="dataset", cache_dir=cache_dir))
        frames = decode_video(hf_hub_download(REPO_ID, video_file, repo_type="dataset", cache_dir=cache_dir), size)
    except Exception as exc:  # missing or corrupt files: skip the episode
        print(f"skip episode {ep}: {exc}")
        return False
    actions = np.stack(table["action"].to_numpy()).astype(np.float32)
    t = min(len(frames), len(actions))
    if t < 4:
        return False
    frames, actions = frames[:t], actions[: t - 1]  # last action has no next frame
    instruction = tasks.get(int(table["task_index"].iloc[0]), "")
    np.savez_compressed(out, frames=frames, actions=actions, instruction=np.asarray(instruction))
    return True


def download_subset(n: int, out_dir: str | Path, cache_dir: str | Path, seed: int = 0, workers: int = 8) -> int:
    out_dir, cache_dir = Path(out_dir), Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(cache_dir)
    episodes = select_episodes(n, seed)
    with ThreadPoolExecutor(workers) as pool:
        results = list(tqdm(pool.map(lambda e: convert_episode(e, out_dir, cache_dir, tasks), episodes), total=len(episodes)))
    return sum(results)
