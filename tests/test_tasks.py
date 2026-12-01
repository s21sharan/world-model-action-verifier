import numpy as np
import pytest

from wmav.envs.runner import rollout
from wmav.envs.scripted import ScriptedExpert
from wmav.envs.tabletop import TabletopEnv
from wmav.envs.tasks import TEMPLATES, Subgoal, subgoal_progress, subgoal_stage, task_suite


def test_suite_has_50_unique_instances():
    tasks = task_suite()
    assert len(tasks) == 50
    assert len({t.layout_seed for t in tasks}) == 50
    assert len(TEMPLATES) == 21


def test_long_horizon_tasks_have_two_subgoals():
    multi = [t for t in task_suite() if len(t.subgoals) == 2]
    assert multi and all(t.instruction.startswith("tidy up") for t in multi)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(skill="lift", obj="red_block", target="plate_left"),
        dict(skill="stack", obj="red_block", target="red_block"),
        dict(skill="pick_place", obj="red_block"),
        dict(skill="fly", obj="red_block"),
    ],
)
def test_invalid_subgoals_rejected(kwargs):
    with pytest.raises(ValueError):
        Subgoal(**kwargs)


def test_describe():
    assert Subgoal("pick_place", "red_block", "plate_left").describe() == "put the red block on the yellow plate"


@pytest.mark.parametrize("task_index", [0, 6, 12, 15])
def test_scripted_expert_solves_task(task_index):
    env = TabletopEnv()
    task = task_suite()[task_index]
    expert = ScriptedExpert()
    ep = rollout(env, task, expert.act, on_advance=expert.reset)
    assert ep.success, task.instruction
    assert len(ep.frames) == len(ep.actions) + 1
    env.close()


def test_progress_increases_along_expert_rollout():
    env = TabletopEnv()
    task = task_suite()[0]
    env.reset(seed=task.layout_seed)
    sg = task.subgoals[0]
    expert = ScriptedExpert()
    start = subgoal_progress(env, sg)
    stages = []
    for _ in range(task.max_steps):
        env.step(expert.act(env, sg))
        stages.append(subgoal_stage(env, sg))
    assert subgoal_progress(env, sg) > start
    assert stages[-1] == 4
    assert max(stages) == 4 and 1 in stages
    env.close()


def test_noisy_rollout_keeps_clean_labels():
    from wmav.data.sim_rollouts import generate_episode

    ep = generate_episode(0, "noisy")
    assert ep["expert_actions"].shape == ep["actions"].shape
    assert ep["yaw"].shape == (len(ep["frames"]), 4)
    assert not np.allclose(ep["expert_actions"][:, :3], ep["actions"][:, :3])
    np.testing.assert_array_equal(ep["expert_actions"][:, 6], ep["actions"][:, 6])  # gripper is never noised
