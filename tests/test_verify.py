import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wmav.envs.tabletop import TabletopEnv
from wmav.envs.tasks import Subgoal, task_suite
from wmav.models.diffusion_policy import DiffusionPolicy, PolicyConfig
from wmav.models.world_model import WorldModel, WorldModelConfig
from wmav.verify.agent import Agent, candidate_progress, is_failing
from wmav.verify.claude_client import ClaudeJSON, ClaudeRefusal
from wmav.verify.planner import LLMPlanner, OraclePlanner
from wmav.verify.scorers import OracleSimScorer, VLMScorer, make_strip
from wmav.verify.selector import Imaginer, ImagineVerifySelector, PolicyProposer

SG = Subgoal("pick_place", "red_block", "plate_left")


# ---------------------------------------------------------------- fakes
class FakeMessages:
    def __init__(self, payloads, stop_reason="end_turn"):
        self.payloads = list(payloads)
        self.stop_reason = stop_reason
        self.requests = []

    def create(self, **kw):
        self.requests.append(kw)
        text = json.dumps(self.payloads.pop(0))
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )


def fake_llm(*payloads, stop_reason="end_turn"):
    msgs = FakeMessages(payloads, stop_reason)
    return ClaudeJSON(client=SimpleNamespace(beta=SimpleNamespace(messages=msgs))), msgs


class FakeVAE:
    """Average-pools to 16x16 and repeats back up; good enough to test plumbing."""

    def encode(self, frames):
        x = torch.as_tensor(np.asarray(frames)).permute(0, 3, 1, 2).float() / 255.0
        x = torch.nn.functional.avg_pool2d(x, 8)
        return torch.cat([x, x.mean(1, keepdim=True)], dim=1)

    def decode(self, z):
        x = z[:, :3].clamp(0, 1).repeat_interleave(8, 2).repeat_interleave(8, 3)
        return (x * 255).byte().permute(0, 2, 3, 1).numpy()


def tiny_parts():
    policy = DiffusionPolicy(PolicyConfig(dim=32, depth=1, heads=2, diffusion_steps=10, sample_steps=2)).eval()
    pstats = {"mean": torch.zeros(7), "std": torch.full((7,), 0.01)}
    wm = WorldModel(WorldModelConfig(dim=32, depth=1, heads=2, cond_dim=16, max_frames=12)).eval()
    wstats = {"sim": {"mean": torch.zeros(7), "std": torch.ones(7)}}
    return PolicyProposer(policy, pstats, "cpu"), Imaginer(wm, wstats, FakeVAE(), "cpu")


# ---------------------------------------------------------------- client
def test_client_parses_json_and_tracks_usage():
    llm, msgs = fake_llm({"ok": True})
    assert llm("sys", [{"type": "text", "text": "hi"}], {"type": "object"}) == {"ok": True}
    req = msgs.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["fallbacks"] == "default"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert llm.usage.calls == 1 and llm.usage.input_tokens == 10


def test_client_raises_on_refusal():
    llm, _ = fake_llm({}, stop_reason="refusal")
    with pytest.raises(ClaudeRefusal):
        llm("sys", [], {"type": "object"})


# ---------------------------------------------------------------- planner
def test_llm_planner_builds_subgoals_and_drops_invalid():
    llm, _ = fake_llm({"subgoals": [
        {"skill": "pick_place", "object": "red_block", "target": "plate_left"},
        {"skill": "lift", "object": "green_block", "target": "plate_right"},  # invalid: lift takes no target
        {"skill": "stack", "object": "blue_block", "target": "red_block"},
    ]})
    plan = LLMPlanner(llm).plan("do things")
    assert plan == [SG, Subgoal("stack", "blue_block", "red_block")]


def test_oracle_planner():
    t = task_suite()[15]
    assert OraclePlanner({t.instruction: t.subgoals}).plan(t.instruction) == list(t.subgoals)


# ---------------------------------------------------------------- scorers
def test_make_strip():
    frames = np.zeros((8, 128, 128, 3), dtype=np.uint8)
    assert make_strip(frames).shape == (128, 384, 3)


def test_vlm_scorer_fills_missing_candidates_with_zero():
    llm, msgs = fake_llm({"scores": [{"candidate": 1, "score": 9, "reason": "grasped"}, {"candidate": 0, "score": 3, "reason": "far"}]})
    strips = [np.zeros((128, 384, 3), dtype=np.uint8)] * 3
    scores = VLMScorer(llm).score(np.zeros((128, 128, 3), dtype=np.uint8), strips, SG)
    assert scores == [3.0, 9.0, 0.0]
    images = [b for b in msgs.requests[0]["messages"][0]["content"] if b["type"] == "image"]
    assert len(images) == 4  # current view + 3 candidates


def test_oracle_scorer_prefers_moving_toward_block():
    env = TabletopEnv()
    obs = env.reset(seed=0)
    toward = np.clip(obs["blocks"]["red_block"] - obs["ee_pos"], -0.02, 0.02)
    good = np.tile(np.r_[toward, 0, 0, 0, 1.0], (4, 1))
    bad = np.tile(np.r_[-toward, 0, 0, 0, 1.0], (4, 1))
    state = env.get_state()
    scores = OracleSimScorer().score(None, None, SG, env=env, chunks=np.stack([good, bad]))
    assert scores[0] > scores[1]
    np.testing.assert_array_equal(env.get_state().qpos, state.qpos)  # env restored
    env.close()


# ---------------------------------------------------------------- selector + agent
class ConstScorer:
    def __init__(self, scores):
        self.scores = scores
        self.calls = 0

    def score(self, current, strips, sg, **kw):
        self.calls += 1
        return self.scores[: len(strips)]


def test_selector_picks_argmax_and_stops_when_threshold_met():
    proposer, imaginer = tiny_parts()
    scorer = ConstScorer([1, 7, 3, 2])
    sel = ImagineVerifySelector(proposer, imaginer, scorer, num_candidates=4, horizon=3, threshold=5, max_rounds=3)
    env = TabletopEnv()
    obs = env.reset(seed=0)
    d = sel.choose(obs, SG, [obs["image"]], [], torch.Generator().manual_seed(0))
    assert d.index == 1 and d.rounds == 1 and not d.replan
    assert d.imagined.shape == (4, 3, 128, 128, 3)
    assert d.candidates.shape == (4, 16, 7)
    env.close()


def test_selector_resamples_then_flags_replan():
    proposer, imaginer = tiny_parts()
    scorer = ConstScorer([1, 2])
    sel = ImagineVerifySelector(proposer, imaginer, scorer, num_candidates=2, horizon=2, threshold=5, max_rounds=3)
    env = TabletopEnv()
    obs = env.reset(seed=0)
    d = sel.choose(obs, SG, [obs["image"], obs["image"]], [np.zeros(7)])
    assert scorer.calls == 3 and d.rounds == 3 and d.replan
    env.close()


def test_agent_runs_both_modes():
    proposer, imaginer = tiny_parts()
    task = task_suite()[0]
    planner = OraclePlanner({task.instruction: task.subgoals})
    sel = ImagineVerifySelector(proposer, imaginer, ConstScorer([5] * 3), num_candidates=3, horizon=4)
    agent = Agent(proposer, planner, sel, execute_steps=4)
    env = TabletopEnv()
    short = type(task)(task.task_id, task.instruction, task.subgoals, task.layout_seed, max_steps=8)
    base = agent.run(env, short, seed=0, mode="baseline")
    ver = agent.run(env, short, seed=0, mode="verify")
    assert base.steps == 8 and base.decisions == 2
    assert ver.decisions == 2 and len(ver.records) == 2
    assert len(ver.records[0].progress_delta) == 3
    env.close()


def test_candidate_progress_and_failing_label():
    env = TabletopEnv()
    env.reset(seed=0)
    deltas = candidate_progress(env, SG, np.zeros((2, 3, 7)))
    assert len(deltas) == 2
    assert is_failing(-1.0) and not is_failing(-0.1)
    env.close()
