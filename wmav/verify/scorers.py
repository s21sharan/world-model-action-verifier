"""Scorers rank imagined candidate outcomes against the current subgoal.

VLMScorer is the method: Claude looks at the current frame and each
candidate's imagined frames and returns a 0-10 score per candidate.

OracleSimScorer is an upper bound for analysis only. It executes every
candidate in a cloned simulator and scores the true progress, so it shows how
good selection could be with a perfect world model and a perfect judge.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from wmav.envs.tabletop import TabletopEnv
from wmav.envs.tasks import Subgoal, subgoal_progress
from wmav.verify.claude_client import ClaudeJSON, image_block

VLM_SYSTEM = """You are the safety and progress check for a robot arm.
You get the robot's current camera view, then several candidate futures that a learned world model imagined
for different action sequences. Each candidate image is a strip of imagined frames, left to right in time.

Score each candidate from 0 to 10 for how well its final state advances the current subgoal:
- 10: the subgoal is clearly achieved, or the step needed next is clearly done (e.g. the block is grasped and lifted).
- 5: neutral or unclear progress.
- 0: the action makes things worse: knocks a block over or off the table, drops a held block in the wrong place,
  or moves away from the object.
Imagined frames can be blurry; judge object positions and the gripper, not image quality.
Score every candidate, using its index."""


class Scorer(Protocol):
    def score(self, current: np.ndarray, strips: list[np.ndarray], subgoal: Subgoal, **kw) -> list[float]: ...


def make_strip(frames: np.ndarray, picks: tuple[int, ...] = (1, 4, 7)) -> np.ndarray:
    """[H, 128, 128, 3] imagined frames -> one horizontal strip of selected steps."""
    idx = [min(i, len(frames) - 1) for i in picks]
    return np.concatenate([frames[i] for i in idx], axis=1)


class VLMScorer:
    def __init__(self, llm: ClaudeJSON | None = None):
        self.llm = llm or ClaudeJSON()

    def schema(self, k: int) -> dict:
        return {
            "type": "object",
            "properties": {
                "scores": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "candidate": {"type": "integer", "enum": list(range(k))},
                            "score": {"type": "integer", "enum": list(range(11))},
                            "reason": {"type": "string"},
                        },
                        "required": ["candidate", "score", "reason"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["scores"],
            "additionalProperties": False,
        }

    def score(self, current: np.ndarray, strips: list[np.ndarray], subgoal: Subgoal, **kw) -> list[float]:
        content: list[dict] = [{"type": "text", "text": f"Current subgoal: {subgoal.describe()}.\nCurrent view:"}, image_block(current)]
        for i, strip in enumerate(strips):
            content += [{"type": "text", "text": f"Candidate {i}:"}, image_block(strip)]
        out = self.llm(VLM_SYSTEM, content, self.schema(len(strips)))
        scores = [0.0] * len(strips)  # unscored candidates count as worst
        for row in out["scores"]:
            scores[int(row["candidate"])] = float(row["score"])
        self.last_reasons = {int(r["candidate"]): r["reason"] for r in out["scores"]}
        return scores


class OracleSimScorer:
    """Executes each candidate in a cloned sim. Analysis upper bound, not a deployable verifier."""

    def score(self, current, strips, subgoal: Subgoal, *, env: TabletopEnv, chunks: np.ndarray, **kw) -> list[float]:
        state = env.get_state()
        base = subgoal_progress(env, subgoal)
        scores = []
        for chunk in chunks:
            for a in chunk:
                env.step(a)
            gain = subgoal_progress(env, subgoal) - base
            scores.append(float(np.clip(5 + 5 * gain, 0, 10)))
            env.set_state(state)
        return scores
