"""Closed-loop episode runner for the baseline policy and the verified policy.

Both modes share the planner, the policy, and the receding-horizon execution
(run `execute_steps` of each 16-step chunk, then re-decide). The only
difference is how the chunk is chosen:
  baseline: the policy's first sample
  verify:   ImagineVerifySelector picks among K samples

In verify mode we also label, in a cloned simulator, whether the chunk the
baseline would have run (candidate 0) actually fails. That gives the
"failing actions blocked before execution" metric without changing the episode.

Subgoal advancement uses the simulator's success check in both modes, so the
comparison isolates action selection.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from wmav.envs.runner import SubgoalTracker
from wmav.envs.tabletop import TabletopEnv
from wmav.envs.tasks import Subgoal, Task, subgoal_progress, subgoal_stage, task_done
from wmav.verify.selector import ImagineVerifySelector, PolicyProposer

FAIL_PROGRESS_DROP = 0.5  # losing half a stage or more (e.g. dropping or knocking a block) = failing chunk


@dataclass
class StepRecord:
    subgoal: str
    chosen: int
    scores: list[float]
    rounds: int
    replan: bool
    progress_delta: list[float]  # true progress change per candidate (cloned sim)
    seconds: dict


@dataclass
class EpisodeResult:
    task_id: int
    seed: int
    mode: str
    success: bool
    steps: int
    decisions: int
    plan: list[str]
    decision_seconds: list[float] = field(default_factory=list)
    records: list[StepRecord] = field(default_factory=list)


def candidate_progress(env: TabletopEnv, sg: Subgoal, chunks: np.ndarray) -> list[float]:
    state = env.get_state()
    base = subgoal_progress(env, sg)
    out = []
    for chunk in chunks:
        for a in chunk:
            env.step(a)
        out.append(subgoal_progress(env, sg) - base)
        env.set_state(state)
    return out


class Agent:
    def __init__(self, proposer: PolicyProposer, planner, selector: ImagineVerifySelector | None = None,
                 execute_steps: int = 8, label_counterfactuals: bool = True):
        self.proposer, self.planner, self.selector = proposer, planner, selector
        self.execute_steps = execute_steps
        self.label = label_counterfactuals

    def run(self, env: TabletopEnv, task: Task, seed: int, mode: str) -> EpisodeResult:
        if mode == "verify" and self.selector is None:
            raise ValueError("verify mode needs a selector")
        gen = torch.Generator().manual_seed(seed)
        obs = env.reset(seed=task.layout_seed)
        plan = self.planner.plan(task.instruction, obs["image"])
        tracker = SubgoalTracker(plan)
        res = EpisodeResult(task.task_id, seed, mode, False, 0, 0, [sg.describe() for sg in plan])
        history, prev_actions = [obs["image"]], []

        while res.steps < task.max_steps and not task_done(env, task):
            tracker.update(env)
            sg = tracker.current
            t0 = time.time()
            if mode == "baseline":
                chunk = self.proposer(obs, sg, 1, gen)[0]
                res.decision_seconds.append(time.time() - t0)
            else:
                extra = {"env": env} if needs_env(self.selector.scorer) else {}
                d = self.selector.choose(obs, sg, history[-2:], prev_actions[-1:], gen, **extra)
                res.decision_seconds.append(time.time() - t0)
                chunk = d.chunk
                deltas = candidate_progress(env, sg, d.candidates[:, : self.execute_steps]) if self.label else []
                res.records.append(StepRecord(sg.describe(), d.index, d.scores, d.rounds, d.replan, deltas, d.seconds))
            res.decisions += 1
            for a in chunk[: self.execute_steps]:
                obs, _ = env.step(a)
                history.append(obs["image"])
                prev_actions.append(a)
                res.steps += 1
                if task_done(env, task) or res.steps >= task.max_steps:
                    break
            history, prev_actions = history[-2:], prev_actions[-1:]
        res.success = task_done(env, task)
        return res


def needs_env(scorer) -> bool:
    from wmav.verify.scorers import OracleSimScorer

    return isinstance(scorer, OracleSimScorer)


def is_failing(delta: float) -> bool:
    return delta <= -FAIL_PROGRESS_DROP
