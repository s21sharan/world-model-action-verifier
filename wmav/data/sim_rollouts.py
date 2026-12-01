"""Generate MuJoCo trajectories for world-model fine-tuning and policy training.

Episodes mix three behaviours so the world model sees both success and failure:
  * clean expert demos
  * noisy expert demos (Gaussian action noise)
  * perturbed demos, where random action bursts interrupt the expert
Layout seeds start at 100000, away from the 1000-1049 evaluation layouts.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from wmav.envs.runner import SubgoalTracker
from wmav.envs.scripted import ScriptedExpert
from wmav.envs.tabletop import BLOCKS, MAX_POS_DELTA, TabletopEnv
from wmav.envs.tasks import TEMPLATES, Task, task_done

TRAIN_SEED_OFFSET = 100_000
MODES = ("clean", "noisy", "perturbed")


def _random_burst(rng: np.random.Generator, length: int) -> list[np.ndarray]:
    a = np.zeros(7)
    a[:3] = rng.uniform(-MAX_POS_DELTA, MAX_POS_DELTA, 3)
    a[5] = rng.uniform(-0.1, 0.1)
    a[6] = float(rng.random() < 0.5)
    return [a.copy() for _ in range(length)]


def _yaws(obs: dict) -> np.ndarray:
    return np.r_[obs["ee_yaw"], [obs["block_yaw"][b] for b in BLOCKS]]


def generate_episode(index: int, mode: str, image_size: int = 128) -> dict:
    rng = np.random.default_rng(TRAIN_SEED_OFFSET + index)
    text, subgoals = TEMPLATES[rng.integers(len(TEMPLATES))]
    task = Task(-1, text, subgoals, layout_seed=TRAIN_SEED_OFFSET + index, max_steps=60 * len(subgoals))
    env = TabletopEnv(image_size=image_size)
    obs = env.reset(seed=task.layout_seed)
    expert = ScriptedExpert(noise=0.35 if mode == "noisy" else 0.0, rng=rng)
    tracker = SubgoalTracker(task.subgoals)

    frames, ee, actions, sg_idx = [obs["image"]], [np.r_[obs["ee_pos"], obs["gripper"]]], [], []
    objects = [np.concatenate([obs["blocks"][b] for b in BLOCKS])]
    yaws = [_yaws(obs)]
    labels: list[np.ndarray] = []
    burst: list[np.ndarray] = []
    for _ in range(task.max_steps):
        if tracker.update(env):
            expert.reset()
        if mode == "perturbed" and not burst and rng.random() < 0.08:
            burst = _random_burst(rng, int(rng.integers(2, 6)))
        if burst:
            a = label = burst.pop()
        else:
            a = expert.act(env, tracker.current)
            label = expert.last_clean
        obs, _ = env.step(a)
        frames.append(obs["image"])
        ee.append(np.r_[obs["ee_pos"], obs["gripper"]])
        objects.append(np.concatenate([obs["blocks"][b] for b in BLOCKS]))
        actions.append(a)
        labels.append(label)
        yaws.append(_yaws(obs))
        sg_idx.append(tracker.index)
        if task_done(env, task):
            break
    success = task_done(env, task)
    env.close()
    return {
        "frames": np.stack(frames).astype(np.uint8),
        "actions": np.stack(actions).astype(np.float32),
        "ee": np.stack(ee).astype(np.float32),
        "objects": np.stack(objects).astype(np.float32),  # red, green, blue block xyz
        "yaw": np.stack(yaws).astype(np.float32),  # gripper yaw, then red, green, blue block yaw
        "expert_actions": np.stack(labels).astype(np.float32),  # executed action minus injected noise
        "subgoal_index": np.asarray(sg_idx, dtype=np.int16),
        "subgoals": np.asarray([[s.skill, s.obj, s.target] for s in task.subgoals]),
        "instruction": np.asarray(task.instruction),
        "mode": np.asarray(mode),
        "success": np.asarray(success),
    }


def _worker(args: tuple[int, str, str]) -> bool:
    index, mode, out_dir = args
    out = Path(out_dir) / f"sim_{index:06d}.npz"
    if out.exists():
        return True
    np.savez_compressed(out, **generate_episode(index, mode))
    return True


def generate_dataset(n: int, out_dir: str | Path, mix=(0.4, 0.3, 0.3), workers: int = 8, start: int = 0) -> int:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(start)
    modes = rng.choice(MODES, size=n, p=mix)
    jobs = [(start + i, str(m), str(out_dir)) for i, m in enumerate(modes)]
    with ProcessPoolExecutor(workers) as pool:
        return sum(tqdm(pool.map(_worker, jobs, chunksize=4), total=n))
