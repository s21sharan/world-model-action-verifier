"""Reactive scripted expert that uses privileged sim state.

It re-derives its phase from the current state every step, so it recovers from
perturbations, which keeps noisy demos useful for training.
"""

from __future__ import annotations

import numpy as np

from wmav.envs.tabletop import MAX_POS_DELTA, MAX_YAW_DELTA, TabletopEnv
from wmav.envs.tasks import CARRY_HEIGHT, LIFT_HEIGHT, Subgoal, subgoal_done, target_xy

HOVER = 0.07
GRASP_Z = 0.012
CARRY_Z = 0.12


def block_yaw(env: TabletopEnv, name: str) -> float:
    w, x, y, z = env.data.body(name).xquat
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return float((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)  # cube symmetry


class ScriptedExpert:
    def __init__(self, noise: float = 0.0, rng: np.random.Generator | None = None):
        self.noise = noise
        self.rng = rng or np.random.default_rng()
        self._close_steps = 0

    def reset(self) -> None:
        self._close_steps = 0

    def act(self, env: TabletopEnv, sg: Subgoal) -> np.ndarray:
        tcp = env.tcp_pos()
        obj = env.block_pos(sg.obj)
        held = env.is_grasped(sg.obj)
        grip = 1.0
        yaw_target = 0.0

        if subgoal_done(env, sg):
            target = np.r_[tcp[:2], CARRY_Z] if sg.skill != "lift" else tcp
            grip = 1.0 if sg.skill != "lift" else 0.0
        elif not held and self._close_steps == 0:
            yaw_target = block_yaw(env, sg.obj)
            xy_err = np.linalg.norm(tcp[:2] - obj[:2])
            if xy_err > 0.03 and tcp[2] < HOVER - 0.01:
                target = np.r_[tcp[:2], HOVER]  # rise first so we don't sweep other blocks
            elif xy_err > 0.012:
                z = max(tcp[2], HOVER) if xy_err > 0.03 else HOVER
                target = np.r_[obj[:2], z]
            else:
                target = np.r_[obj[:2], GRASP_Z]
                if tcp[2] < GRASP_Z + 0.008:
                    self._close_steps = 1
            grip = 1.0
        elif not held:
            # closing: hold still for a few steps; give up and re-approach if it misses
            target, grip = tcp, 0.0
            self._close_steps += 1
            if self._close_steps > 6:
                self._close_steps = 0
                target, grip = np.r_[tcp[:2], HOVER], 1.0
        else:
            self._close_steps = 0
            grip = 0.0
            yaw_target = env._yaw
            if sg.skill == "lift":
                target = np.r_[obj[:2], LIFT_HEIGHT + 0.04]
            else:
                txy = target_xy(env, sg.target)
                place_z = 0.03 if sg.skill == "pick_place" else env.block_pos(sg.target)[2] + 0.05
                xy_err = np.linalg.norm(obj[:2] - txy)
                if xy_err > 0.012:
                    z = CARRY_Z if obj[2] > CARRY_HEIGHT - 0.02 or xy_err > 0.05 else tcp[2]
                    target = np.r_[txy + (tcp[:2] - obj[:2]), z]
                    if obj[2] < CARRY_HEIGHT - 0.02:
                        target = np.r_[tcp[:2], CARRY_Z]
                else:
                    target = np.r_[tcp[:2], place_z]
                    if tcp[2] < place_z + 0.01:
                        grip = 1.0

        action = np.zeros(7)
        action[:3] = np.clip(target - tcp, -MAX_POS_DELTA, MAX_POS_DELTA)
        action[5] = np.clip(yaw_target - env._yaw, -MAX_YAW_DELTA, MAX_YAW_DELTA)
        action[6] = grip
        if self.noise > 0:
            action[:3] += self.rng.normal(0, self.noise * MAX_POS_DELTA, 3)
            action[5] += self.rng.normal(0, self.noise * MAX_YAW_DELTA)
        return action
