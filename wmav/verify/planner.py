"""LLM subgoal planner: free-form instruction -> ordered, policy-executable subgoals.

The policy only understands (skill, object, target) triples, so the schema
restricts Claude's answer to exactly those values.
"""

from __future__ import annotations

import numpy as np

from wmav.envs.tasks import OBJECTS, SKILLS, TARGETS, Subgoal, pretty
from wmav.verify.claude_client import ClaudeJSON, image_block

SYSTEM = """You plan for a tabletop robot arm with a parallel gripper.
The robot can only execute these skills, one at a time:
- pick_place(object, plate): put a block on a plate
- stack(object, block): put a block on top of another block
- lift(object): lift a block off the table (target must be "none")

Objects: {objects}.
Targets: {targets}.
Names in the scene: {names}.

Break the user's instruction into the shortest ordered list of skills that accomplishes it.
Use only the identifiers above."""

SCHEMA = {
    "type": "object",
    "properties": {
        "subgoals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "enum": list(SKILLS)},
                    "object": {"type": "string", "enum": list(OBJECTS)},
                    "target": {"type": "string", "enum": list(TARGETS)},
                },
                "required": ["skill", "object", "target"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["subgoals"],
    "additionalProperties": False,
}


class LLMPlanner:
    def __init__(self, llm: ClaudeJSON | None = None):
        self.llm = llm or ClaudeJSON()
        names = ", ".join(f"{k} = {pretty(k)}" for k in TARGETS if k != "none")
        self.system = SYSTEM.format(objects=", ".join(OBJECTS), targets=", ".join(TARGETS), names=names)

    def plan(self, instruction: str, image: np.ndarray | None = None) -> list[Subgoal]:
        content = [image_block(image)] if image is not None else []
        content.append({"type": "text", "text": f"Instruction: {instruction}"})
        out = self.llm(self.system, content, SCHEMA)
        subgoals = []
        for row in out["subgoals"]:
            try:
                subgoals.append(Subgoal(row["skill"], row["object"], row["target"]))
            except ValueError:
                continue  # schema-valid but semantically invalid (e.g. lift with a target)
        if not subgoals:
            raise ValueError(f"planner returned no valid subgoals for {instruction!r}: {out}")
        return subgoals


class OraclePlanner:
    """Uses the task's ground-truth subgoals. For ablations and offline runs."""

    def __init__(self, task_subgoals: dict[str, tuple[Subgoal, ...]]):
        self.lookup = task_subgoals

    def plan(self, instruction: str, image=None) -> list[Subgoal]:
        return list(self.lookup[instruction])
