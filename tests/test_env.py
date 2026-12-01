import numpy as np
import pytest

from wmav.envs.tabletop import ACTION_DIM, BLOCKS, TabletopEnv


@pytest.fixture(scope="module")
def env():
    e = TabletopEnv()
    yield e
    e.close()


def test_reset_observation_shapes(env):
    obs = env.reset(seed=0)
    assert obs["image"].shape == (128, 128, 3)
    assert obs["image"].dtype == np.uint8
    assert set(obs["blocks"]) == set(BLOCKS)
    for pos in obs["blocks"].values():
        assert pos[2] == pytest.approx(0.018, abs=0.004)  # resting on the table


def test_reset_is_deterministic(env):
    a = env.reset(seed=7)["blocks"]
    b = env.reset(seed=7)["blocks"]
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=1e-6)


def test_step_moves_end_effector(env):
    env.reset(seed=0)
    start = env.tcp_pos()
    action = np.zeros(ACTION_DIM)
    action[0] = 0.02
    for _ in range(3):
        env.step(action)
    assert env.tcp_pos()[0] - start[0] == pytest.approx(0.06, abs=0.01)


def test_action_deltas_are_clipped(env):
    env.reset(seed=0)
    start = env.tcp_pos()
    action = np.zeros(ACTION_DIM)
    action[1] = 1.0  # way over the 2cm limit
    env.step(action)
    assert env.tcp_pos()[1] - start[1] == pytest.approx(0.02, abs=0.005)


def test_gripper_closes(env):
    env.reset(seed=0)
    assert env.gripper_opening() > 0.9
    action = np.zeros(ACTION_DIM)
    action[6] = 0.0
    for _ in range(3):
        env.step(action)
    assert env.gripper_opening() < 0.25  # fingers touch each other before the joint limit


def test_state_roundtrip(env):
    env.reset(seed=3)
    state = env.get_state()
    img_before = env.render()
    action = np.array([0.02, 0.02, -0.02, 0, 0, 0.1, 0.0])
    for _ in range(5):
        env.step(action)
    env.set_state(state)
    np.testing.assert_array_equal(env.render(), img_before)


def test_observe_reports_block_yaw_in_cube_range():
    env = TabletopEnv()
    obs = env.reset(seed=3)
    for b, yaw in obs["block_yaw"].items():
        assert -np.pi / 4 <= yaw < np.pi / 4
    env.close()
