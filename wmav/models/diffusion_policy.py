"""Subgoal-conditioned diffusion policy over action chunks.

Given the current camera image, the low-dimensional state (end-effector,
gripper, block positions), and a structured subgoal (skill, object, target),
it denoises a chunk of 16 future actions.
Sampling several chunks with different noise gives the candidate set the world
model and VLM then choose between.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from wmav.envs.tasks import OBJECTS, SKILLS, TARGETS, Subgoal


@dataclass
class PolicyConfig:
    image_size: int = 64
    chunk: int = 16
    action_dim: int = 7
    state_dim: int = 13  # ee xyz + gripper opening + gripper-to-block offsets (see make_state)
    dim: int = 256
    depth: int = 4
    heads: int = 4
    diffusion_steps: int = 100
    sample_steps: int = 10


def subgoal_ids(sg: Subgoal) -> torch.Tensor:
    return torch.tensor([SKILLS.index(sg.skill), OBJECTS.index(sg.obj), TARGETS.index(sg.target)])


class ImageEncoder(nn.Module):
    def __init__(self, out_dim: int):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, 2, 1), nn.GroupNorm(8, cout), nn.SiLU(),
                                 nn.Conv2d(cout, cout, 3, 1, 1), nn.GroupNorm(8, cout), nn.SiLU())

        self.net = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.proj = nn.Linear(256 * 2, out_dim)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """img: uint8 [B, H, W, 3]"""
        x = img.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        h = self.net(x)
        # global average + max pooling keeps both "what" and "where it peaks"
        h = torch.cat([h.mean((2, 3)), h.amax((2, 3))], dim=1)
        return self.proj(h)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class DiffusionPolicy(nn.Module):
    def __init__(self, cfg: PolicyConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or PolicyConfig()
        d = cfg.dim
        self.image_enc = ImageEncoder(d)
        self.state_mlp = nn.Sequential(nn.Linear(cfg.state_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.skill_emb = nn.Embedding(len(SKILLS), d)
        self.obj_emb = nn.Embedding(len(OBJECTS), d)
        self.target_emb = nn.Embedding(len(TARGETS), d)
        self.time_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.action_in = nn.Linear(cfg.action_dim, d)
        self.pos = nn.Parameter(torch.zeros(1, cfg.chunk + 4, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, cfg.heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(layer, cfg.depth, enable_nested_tensor=False)
        self.action_out = nn.Linear(d, cfg.action_dim)

        betas = cosine_beta_schedule(cfg.diffusion_steps)
        alphas_cum = torch.cumprod(1 - betas, 0)
        self.register_buffer("alphas_cumprod", alphas_cum, persistent=False)

    # ------------------------------------------------------------------ conditioning
    def encode_obs(self, image: torch.Tensor, state: torch.Tensor, subgoal: torch.Tensor) -> torch.Tensor:
        """Returns 4 conditioning tokens: image, state, subgoal, (timestep added later)."""
        img = self.image_enc(image)
        st = self.state_mlp(state)
        sg = self.skill_emb(subgoal[:, 0]) + self.obj_emb(subgoal[:, 1]) + self.target_emb(subgoal[:, 2])
        return torch.stack([img, st, sg], dim=1)

    def denoise(self, noisy: torch.Tensor, t: torch.Tensor, obs_tokens: torch.Tensor) -> torch.Tensor:
        """Predict the noise added to an action chunk."""
        temb = self.time_mlp(timestep_embedding(t, self.cfg.dim))[:, None]
        x = torch.cat([obs_tokens, temb, self.action_in(noisy)], dim=1) + self.pos
        x = self.transformer(x)
        return self.action_out(x[:, 4:])

    # ------------------------------------------------------------------ training
    def loss(self, image, state, subgoal, actions) -> torch.Tensor:
        b = actions.shape[0]
        t = torch.randint(0, self.cfg.diffusion_steps, (b,), device=actions.device)
        noise = torch.randn_like(actions)
        a_bar = self.alphas_cumprod[t][:, None, None]
        noisy = a_bar.sqrt() * actions + (1 - a_bar).sqrt() * noise
        pred = self.denoise(noisy, t, self.encode_obs(image, state, subgoal))
        return F.mse_loss(pred, noise)

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, image, state, subgoal, num_samples: int = 1, generator: torch.Generator | None = None) -> torch.Tensor:
        """DDIM sampling. Inputs have batch 1; returns [num_samples, chunk, action_dim] (normalized)."""
        obs = self.encode_obs(image, state, subgoal).expand(num_samples, -1, -1)
        dev = obs.device
        x = torch.randn(num_samples, self.cfg.chunk, self.cfg.action_dim, generator=generator, device="cpu").to(dev)
        steps = torch.linspace(self.cfg.diffusion_steps - 1, 0, self.cfg.sample_steps, device=dev).long()
        for i, t in enumerate(steps):
            a_t = self.alphas_cumprod[t]
            a_prev = self.alphas_cumprod[steps[i + 1]] if i + 1 < len(steps) else torch.tensor(1.0, device=dev)
            eps = self.denoise(x, t.expand(num_samples), obs)
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-5, 5)
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def cosine_beta_schedule(steps: int, s: float = 0.008) -> torch.Tensor:
    x = torch.linspace(0, steps, steps + 1)
    f = torch.cos(((x / steps) + s) / (1 + s) * math.pi / 2) ** 2
    alphas = f / f[0]
    return (1 - alphas[1:] / alphas[:-1]).clamp(0, 0.999)
