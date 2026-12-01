"""Sample -> imagine -> score -> select.

At each decision point the policy proposes K action chunks. The world model
rolls each one forward from the current frame for `horizon` steps, the VAE
decodes the imagined frames, and a scorer rates them against the current
subgoal. The best chunk runs if it clears `threshold`; otherwise we resample,
and after `max_rounds` we report that the subgoal needs replanning.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from wmav.data.latents import SOURCES, normalize_actions
from wmav.data.policy_dataset import make_state, resize
from wmav.envs.tabletop import BLOCKS
from wmav.envs.tasks import Subgoal
from wmav.models.diffusion_policy import DiffusionPolicy, subgoal_ids
from wmav.models.vae import FrozenVAE
from wmav.models.world_model import WorldModel
from wmav.verify.scorers import Scorer, make_strip


@dataclass
class Decision:
    chunk: np.ndarray  # [chunk, 7] raw actions to execute
    index: int  # which candidate was picked (0 = the policy's first sample)
    scores: list[float] = field(default_factory=list)
    rounds: int = 1
    replan: bool = False
    candidates: np.ndarray | None = None  # [K, chunk, 7] from the last round
    imagined: np.ndarray | None = None  # [K, H, 128, 128, 3] from the last round
    seconds: dict = field(default_factory=dict)


def policy_state(obs: dict, sg: Subgoal) -> np.ndarray:
    ee = np.r_[obs["ee_pos"], obs["gripper"]]
    yaw = np.r_[obs["ee_yaw"], [obs["block_yaw"][b] for b in BLOCKS]]
    return make_state(ee, np.concatenate([obs["blocks"][b] for b in BLOCKS]), subgoal_ids(sg).numpy(), yaw)


class PolicyProposer:
    def __init__(self, policy: DiffusionPolicy, stats: dict, device):
        self.policy, self.stats, self.device = policy, stats, device

    def __call__(self, obs: dict, sg: Subgoal, k: int, generator: torch.Generator | None = None) -> np.ndarray:
        img = torch.from_numpy(resize(obs["image"][None], self.policy.cfg.image_size)).to(self.device)
        state = torch.tensor(policy_state(obs, sg), dtype=torch.float32, device=self.device)[None]
        sg_ids = subgoal_ids(sg).to(self.device)[None]
        norm = self.policy.sample(img, state, sg_ids, num_samples=k, generator=generator)
        raw = norm.cpu() * self.stats["std"] + self.stats["mean"]
        raw[..., 6] = raw[..., 6].clamp(0, 1)
        return raw.numpy()


class Imaginer:
    """World model + VAE: real frame(s) + candidate actions -> imagined frames."""

    def __init__(self, world_model: WorldModel, wm_stats: dict, vae: FrozenVAE, device, source: str = "sim"):
        self.wm, self.vae, self.device = world_model, vae, device
        self.stats = wm_stats[source]
        self.source = SOURCES[source]

    @torch.no_grad()
    def __call__(self, history: list[np.ndarray], prev_actions: list[np.ndarray], chunks: np.ndarray) -> np.ndarray:
        """history: last C real frames (C <= 2); prev_actions: the C-1 actions between them."""
        k, h = chunks.shape[:2]
        ctx = self.vae.encode(np.stack(history)).float()  # [C, 4, 16, 16]
        ctx = ctx[None].expand(k, -1, -1, -1, -1)
        acts = np.concatenate([np.repeat(np.asarray(prev_actions).reshape(1, -1, 7), k, 0), chunks], axis=1) if prev_actions else chunks
        acts = normalize_actions(torch.as_tensor(acts, dtype=torch.float32), self.stats).to(self.device)
        src = torch.full((k,), self.source, device=self.device, dtype=torch.long)
        z = self.wm.rollout(ctx.to(self.device), acts, src)  # [K, H, 4, 16, 16]
        frames = self.vae.decode(z.reshape(k * h, *z.shape[2:]))
        return frames.reshape(k, h, *frames.shape[1:])


class ImagineVerifySelector:
    def __init__(self, proposer: PolicyProposer, imaginer: Imaginer, scorer: Scorer, num_candidates: int = 8,
                 horizon: int = 8, threshold: float = 4.0, max_rounds: int = 2):
        self.proposer, self.imaginer, self.scorer = proposer, imaginer, scorer
        self.k, self.horizon, self.threshold, self.max_rounds = num_candidates, horizon, threshold, max_rounds

    def choose(self, obs: dict, sg: Subgoal, history: list[np.ndarray], prev_actions: list[np.ndarray],
               generator: torch.Generator | None = None, **scorer_kw) -> Decision:
        timing = {"propose": 0.0, "imagine": 0.0, "score": 0.0}
        best: Decision | None = None
        for r in range(1, self.max_rounds + 1):
            t = time.time()
            chunks = self.proposer(obs, sg, self.k, generator)
            timing["propose"] += time.time() - t
            t = time.time()
            imagined = self.imaginer(history, prev_actions, chunks[:, : self.horizon])
            timing["imagine"] += time.time() - t
            t = time.time()
            strips = [make_strip(f) for f in imagined]
            scores = self.scorer.score(obs["image"], strips, sg, chunks=chunks[:, : self.horizon], **scorer_kw)
            timing["score"] += time.time() - t
            i = int(np.argmax(scores))
            cand = Decision(chunks[i], i, scores, r, candidates=chunks, imagined=imagined)
            if best is None or scores[i] > max(best.scores):
                best = cand
            if scores[i] >= self.threshold:
                break
        best.rounds = r
        best.replan = max(best.scores) < self.threshold
        best.seconds = timing
        return best
