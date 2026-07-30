"""Episode rollout helpers shared by data generation, tests, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from wmav.envs.tabletop import TabletopEnv
from wmav.envs.tasks import Subgoal, Task, subgoal_done, task_done


@dataclass
class Episode:
    frames: list[np.ndarray] = field(default_factory=list)  # T+1 images
    actions: list[np.ndarray] = field(default_factory=list)  # T actions
    subgoal_index: list[int] = field(default_factory=list)  # T entries
    success: bool = False

    def as_arrays(self) -> dict[str, np.ndarray]:
        return {
            "frames": np.stack(self.frames).astype(np.uint8),
            "actions": np.stack(self.actions).astype(np.float32),
            "subgoal_index": np.asarray(self.subgoal_index, dtype=np.int16),
            "success": np.asarray(self.success),
        }


class SubgoalTracker:
    """Advances to the next subgoal once the current one is satisfied."""

    def __init__(self, subgoals: tuple[Subgoal, ...] | list[Subgoal]):
        self.subgoals = list(subgoals)
        self.index = 0

    @property
    def current(self) -> Subgoal:
        return self.subgoals[self.index]

    def update(self, env: TabletopEnv) -> bool:
        """Returns True if the tracker advanced."""
        if self.index + 1 < len(self.subgoals) and subgoal_done(env, self.current):
            self.index += 1
            return True
        return False


def rollout(
    env: TabletopEnv,
    task: Task,
    act: Callable[[TabletopEnv, Subgoal], np.ndarray],
    on_advance: Callable[[], None] | None = None,
    seed: int | None = None,
) -> Episode:
    obs = env.reset(seed=task.layout_seed if seed is None else seed)
    ep = Episode(frames=[obs["image"]])
    tracker = SubgoalTracker(task.subgoals)
    for _ in range(task.max_steps):
        if tracker.update(env) and on_advance:
            on_advance()
        a = act(env, tracker.current)
        obs, _ = env.step(a)
        ep.frames.append(obs["image"])
        ep.actions.append(np.asarray(a, dtype=np.float32))
        ep.subgoal_index.append(tracker.index)
        if task_done(env, task):
            break
    ep.success = task_done(env, task)
    return ep
