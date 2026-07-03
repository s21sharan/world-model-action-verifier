"""Task suite: 50 tabletop instances built from 21 templates.

Every task is a short list of subgoals. Single-step tasks have one; the
long-horizon "place both" tasks have two, which is what the LLM planner has to
recover from the free-form instruction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations

import numpy as np

from wmav.envs.tabletop import BLOCKS, PLATES, TabletopEnv

SKILLS = ("pick_place", "stack", "lift")
OBJECTS = BLOCKS
TARGETS = PLATES + BLOCKS + ("none",)

PLACE_XY_TOL = 0.045
STACK_XY_TOL = 0.025
LIFT_HEIGHT = 0.08
CARRY_HEIGHT = 0.06


def pretty(name: str) -> str:
    return {
        "red_block": "red block",
        "green_block": "green block",
        "blue_block": "blue block",
        "plate_left": "yellow plate",
        "plate_right": "white plate",
        "none": "nothing",
    }[name]


@dataclass(frozen=True)
class Subgoal:
    skill: str
    obj: str
    target: str = "none"

    def __post_init__(self):
        if self.skill not in SKILLS:
            raise ValueError(f"unknown skill {self.skill}")
        if self.obj not in OBJECTS:
            raise ValueError(f"unknown object {self.obj}")
        if self.target not in TARGETS:
            raise ValueError(f"unknown target {self.target}")
        if self.skill == "lift" and self.target != "none":
            raise ValueError("lift takes no target")
        if self.skill != "lift" and self.target == "none":
            raise ValueError(f"{self.skill} needs a target")
        if self.obj == self.target:
            raise ValueError("object and target must differ")

    def describe(self) -> str:
        if self.skill == "lift":
            return f"lift the {pretty(self.obj)} off the table"
        if self.skill == "stack":
            return f"stack the {pretty(self.obj)} on top of the {pretty(self.target)}"
        return f"put the {pretty(self.obj)} on the {pretty(self.target)}"


@dataclass(frozen=True)
class Task:
    task_id: int
    instruction: str
    subgoals: tuple[Subgoal, ...]
    layout_seed: int
    max_steps: int = field(default=60)


# ---------------------------------------------------------------------- templates
def _templates() -> list[tuple[str, tuple[Subgoal, ...]]]:
    out = []
    for b in BLOCKS:
        for p in PLATES:
            sg = Subgoal("pick_place", b, p)
            out.append((sg.describe(), (sg,)))
    for a, b in permutations(BLOCKS, 2):
        sg = Subgoal("stack", a, b)
        out.append((sg.describe(), (sg,)))
    for b in BLOCKS:
        sg = Subgoal("lift", b)
        out.append((sg.describe(), (sg,)))
    for a, b in permutations(BLOCKS, 2):
        s1, s2 = Subgoal("pick_place", a, "plate_left"), Subgoal("pick_place", b, "plate_right")
        text = f"tidy up: the {pretty(a)} goes on the yellow plate and the {pretty(b)} on the white plate"
        out.append((text, (s1, s2)))
    return out


TEMPLATES = _templates()


def task_suite(n: int = 50, seed_offset: int = 1000) -> list[Task]:
    tasks = []
    for i in range(n):
        text, sgs = TEMPLATES[i % len(TEMPLATES)]
        tasks.append(Task(i, text, sgs, layout_seed=seed_offset + i, max_steps=60 * len(sgs)))
    return tasks


# ---------------------------------------------------------------------- success + progress
def target_xy(env: TabletopEnv, target: str) -> np.ndarray:
    if target in PLATES:
        return env.plate_pos(target)[:2]
    return env.block_pos(target)[:2]


def subgoal_done(env: TabletopEnv, sg: Subgoal) -> bool:
    pos = env.block_pos(sg.obj)
    if sg.skill == "lift":
        return bool(pos[2] > LIFT_HEIGHT)
    held = env.is_grasped(sg.obj)
    if env.block_speed(sg.obj) > 0.05:  # still falling or sliding
        return False
    xy_err = np.linalg.norm(pos[:2] - target_xy(env, sg.target))
    if sg.skill == "pick_place":
        return bool(xy_err < PLACE_XY_TOL and pos[2] < 0.04 and not held)
    tpos = env.block_pos(sg.target)
    return bool(xy_err < STACK_XY_TOL and pos[2] > tpos[2] + 0.025 and not held)


def task_done(env: TabletopEnv, task: Task) -> bool:
    return all(subgoal_done(env, sg) for sg in task.subgoals)


def subgoal_stage(env: TabletopEnv, sg: Subgoal) -> int:
    """Discrete progress: 0 free, 1 grasped, 2 carried, 3 over target, 4 done."""
    if subgoal_done(env, sg):
        return 4
    if not env.is_grasped(sg.obj):
        return 0
    pos = env.block_pos(sg.obj)
    if pos[2] < CARRY_HEIGHT - 0.02:
        return 1
    if sg.skill == "lift":
        return 2
    tol = PLACE_XY_TOL if sg.skill == "pick_place" else STACK_XY_TOL
    if np.linalg.norm(pos[:2] - target_xy(env, sg.target)) < tol:
        return 3
    return 2


def subgoal_progress(env: TabletopEnv, sg: Subgoal) -> float:
    """Stage plus a [0, 1) shaping term for the distance that matters at that stage."""
    stage = subgoal_stage(env, sg)
    if stage == 4:
        return 4.0
    pos = env.block_pos(sg.obj)
    if stage == 0:
        dist = np.linalg.norm(env.tcp_pos() - pos)
    elif sg.skill == "lift":
        dist = max(LIFT_HEIGHT - pos[2], 0.0)
    elif stage in (1, 2):
        dist = np.linalg.norm(pos[:2] - target_xy(env, sg.target))
    else:
        dist = pos[2]
    return stage + 0.99 * (1.0 - min(dist, 0.3) / 0.3)
