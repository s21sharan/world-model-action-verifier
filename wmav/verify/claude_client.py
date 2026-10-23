"""Thin wrapper around the Anthropic SDK for JSON-schema-constrained calls.

Both the VLM verifier and the LLM planner need a single structured answer per
call, so this helper sends one request with `output_config.format` set to a
JSON schema and returns the parsed object.
"""

from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeRefusal(RuntimeError):
    pass


@dataclass
class UsageMeter:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latencies: list[float] = field(default_factory=list)

    def add(self, usage, latency: float) -> None:
        self.calls += 1
        self.input_tokens += getattr(usage, "input_tokens", 0) or 0
        self.output_tokens += getattr(usage, "output_tokens", 0) or 0
        self.latencies.append(latency)


def image_block(img: np.ndarray) -> dict:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    data = base64.standard_b64encode(buf.getvalue()).decode("utf-8")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


class ClaudeJSON:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low", client=None):
        if client is None:
            import anthropic

            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("Set ANTHROPIC_API_KEY (see .env.example) to use the Claude verifier/planner.")
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.usage = UsageMeter()

    def __call__(self, system: str, content: list[dict], schema: dict, max_tokens: int = 16000) -> dict:
        import time

        t0 = time.time()
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            system=system,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        self.usage.add(response.usage, time.time() - t0)
        if response.stop_reason == "refusal":
            raise ClaudeRefusal(str(getattr(response, "stop_details", None)))
        if response.stop_reason == "max_tokens":
            raise RuntimeError("response hit max_tokens before finishing the JSON answer")
        text = "".join(b.text for b in response.content if b.type == "text")
        return json.loads(text)
