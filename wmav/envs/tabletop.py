"""MuJoCo tabletop environment with a floating parallel-jaw gripper.

The action space mirrors BridgeData V2 so the same world model can consume both:
    a = [dx, dy, dz, droll, dpitch, dyaw, gripper]
Positions are end-effector deltas in meters per step, rotations in radians per
step, and gripper is 1.0 = open, 0.0 = closed. Roll and pitch are accepted for
compatibility but ignored, since the gripper is kept top-down.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ASSET = Path(__file__).parent / "assets" / "tabletop.xml"

BLOCKS = ("red_block", "green_block", "blue_block")
PLATES = ("plate_left", "plate_right")
PLATE_POS = {"plate_left": np.array([-0.15, 0.1, 0.003]), "plate_right": np.array([0.15, 0.1, 0.003])}  # fixed in the XML

ACTION_DIM = 7
MAX_POS_DELTA = 0.02  # meters per step
MAX_YAW_DELTA = 0.15  # radians per step
WORKSPACE_LOW = np.array([-0.25, -0.22, 0.015])
WORKSPACE_HIGH = np.array([0.25, 0.22, 0.25])
GRIPPER_OPEN_CTRL = 0.0
GRIPPER_CLOSED_CTRL = 0.03
TCP_OFFSET = np.array([0.0, 0.0, -0.015])


@dataclass
class EnvState:
    """Full simulator state, for cloning the env to test counterfactual actions."""

    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    mocap_pos: np.ndarray
    mocap_quat: np.ndarray
    yaw: float
    step: int


class TabletopEnv:
    def __init__(self, image_size: int = 128, substeps: int = 50, max_steps: int = 120):
        self.model = mujoco.MjModel.from_xml_path(str(ASSET))
        self.data = mujoco.MjData(self.model)
        self.image_size = image_size
        self.substeps = substeps
        self.max_steps = max_steps
        self._renderer: mujoco.Renderer | None = None
        self._yaw = 0.0
        self._step = 0
        self.rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ setup
    @property
    def renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.image_size, self.image_size)
        return self._renderer

    def reset(self, seed: int | None = None, layout: dict | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        layout = layout or self.sample_layout()
        for name, xy in layout.items():
            self._set_block_pose(name, np.array([xy[0], xy[1], 0.018]))
        start = np.array([0.0, -0.12, 0.18])
        self._yaw = 0.0
        self.data.mocap_pos[0] = start
        self.data.mocap_quat[0] = _yaw_quat(0.0)
        self._set_gripper_pose(start)
        self.data.ctrl[0] = GRIPPER_OPEN_CTRL
        mujoco.mj_forward(self.model, self.data)
        for _ in range(100):  # let blocks settle
            mujoco.mj_step(self.model, self.data)
        self._step = 0
        return self.observe()

    def sample_layout(self, min_dist: float = 0.07) -> dict[str, tuple[float, float]]:
        """Random non-overlapping block positions in the front half of the table."""
        placed: dict[str, tuple[float, float]] = {}
        for name in BLOCKS:
            for _ in range(1000):
                xy = (self.rng.uniform(-0.18, 0.18), self.rng.uniform(-0.12, 0.0))
                if all(np.hypot(xy[0] - p[0], xy[1] - p[1]) > min_dist for p in placed.values()):
                    placed[name] = xy
                    break
            else:
                raise RuntimeError("could not place blocks")
        return placed

    # ------------------------------------------------------------------ step
    def step(self, action: np.ndarray) -> tuple[dict, bool]:
        action = np.asarray(action, dtype=np.float64)
        assert action.shape == (ACTION_DIM,), action.shape
        delta = np.clip(action[:3], -MAX_POS_DELTA, MAX_POS_DELTA)
        target = np.clip(self.data.mocap_pos[0] + delta, WORKSPACE_LOW - TCP_OFFSET, WORKSPACE_HIGH)
        self._yaw = float(np.clip(self._yaw + np.clip(action[5], -MAX_YAW_DELTA, MAX_YAW_DELTA), -np.pi / 2, np.pi / 2))
        self.data.mocap_pos[0] = target
        self.data.mocap_quat[0] = _yaw_quat(self._yaw)
        grip_open = float(np.clip(action[6], 0.0, 1.0))
        self.data.ctrl[0] = GRIPPER_CLOSED_CTRL + grip_open * (GRIPPER_OPEN_CTRL - GRIPPER_CLOSED_CTRL)
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self._step += 1
        return self.observe(), self._step >= self.max_steps

    # ------------------------------------------------------------------ observation
    def render(self, camera: str = "front") -> np.ndarray:
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def observe(self) -> dict:
        return {
            "image": self.render(),
            "ee_pos": self.tcp_pos(),
            "ee_yaw": self._yaw,
            "gripper": self.gripper_opening(),
            "blocks": {b: self.block_pos(b) for b in BLOCKS},
            "block_yaw": {b: self.block_yaw(b) for b in BLOCKS},
        }

    def tcp_pos(self) -> np.ndarray:
        return self.data.site("tcp").xpos.copy()

    def block_pos(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def block_yaw(self, name: str) -> float:
        """Yaw of a block folded into [-pi/4, pi/4) (a cube looks the same every 90 degrees)."""
        w, x, y, z = self.data.body(name).xquat
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return float((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)

    def block_speed(self, name: str) -> float:
        adr = self.model.joint(name).dofadr[0]
        return float(np.linalg.norm(self.data.qvel[adr : adr + 3]))

    def plate_pos(self, name: str) -> np.ndarray:
        return self.model.geom(name).pos.copy()

    def gripper_opening(self) -> float:
        """1.0 fully open, 0.0 fully closed."""
        q = self.data.joint("finger_right").qpos[0]
        return float(1.0 - q / GRIPPER_CLOSED_CTRL)

    def is_grasped(self, block: str) -> bool:
        """Both fingers touch the block."""
        bid = self.model.geom(block).id
        touching = set()
        for c in self.data.contact[: self.data.ncon]:
            pair = {c.geom1, c.geom2}
            if bid in pair:
                other = (pair - {bid}).pop() if len(pair) == 2 else bid
                touching.add(self.model.geom(other).name)
        return {"finger_left", "finger_right"} <= touching

    # ------------------------------------------------------------------ state cloning
    def get_state(self) -> EnvState:
        d = self.data
        return EnvState(d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.mocap_pos.copy(), d.mocap_quat.copy(), self._yaw, self._step)

    def set_state(self, s: EnvState) -> None:
        d = self.data
        d.qpos[:] = s.qpos
        d.qvel[:] = s.qvel
        d.ctrl[:] = s.ctrl
        d.mocap_pos[:] = s.mocap_pos
        d.mocap_quat[:] = s.mocap_quat
        self._yaw = s.yaw
        self._step = s.step
        mujoco.mj_forward(self.model, d)

    # ------------------------------------------------------------------ helpers
    def _set_block_pose(self, name: str, pos: np.ndarray) -> None:
        jnt = self.model.joint(name)
        adr = jnt.qposadr[0]
        self.data.qpos[adr : adr + 3] = pos
        self.data.qpos[adr + 3 : adr + 7] = _yaw_quat(self.rng.uniform(-0.4, 0.4))

    def _set_gripper_pose(self, pos: np.ndarray) -> None:
        adr = self.model.joint("gripper_free").qposadr[0]
        self.data.qpos[adr : adr + 3] = pos
        self.data.qpos[adr + 3 : adr + 7] = _yaw_quat(0.0)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
