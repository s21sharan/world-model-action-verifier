"""Action-conditioned latent world model.

Each frame's 4x16x16 VAE latent is cut into 2x2 patches (64 tokens). A
transformer with block-causal attention (tokens of frame t see frames <= t)
predicts the latent of frame t+1 from every frame t. The action taken at frame
t, plus a data-source embedding (Bridge vs. MuJoCo), conditions every block
through adaptive LayerNorm (DiT-style AdaLN-Zero).

Predictions are residual: z_{t+1} = z_t + f(z_<=t, a_t), which keeps static
backgrounds stable over long rollouts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class WorldModelConfig:
    latent_channels: int = 4
    latent_size: int = 16
    patch: int = 2
    action_dim: int = 7
    num_sources: int = 2
    max_frames: int = 16
    dim: int = 384
    depth: int = 12
    heads: int = 6
    mlp_ratio: float = 4.0
    cond_dim: int = 256
    dropout: float = 0.0

    @property
    def tokens_per_frame(self) -> int:
        return (self.latent_size // self.patch) ** 2

    @property
    def patch_dim(self) -> int:
        return self.latent_channels * self.patch * self.patch


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class Block(nn.Module):
    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        d = cfg.dim
        self.heads = cfg.heads
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        hidden = int(d * cfg.mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cfg.cond_dim, 6 * d))
        self.dropout = cfg.dropout
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        s1, sc1, g1, s2, sc2, g2 = self.ada(cond).chunk(6, dim=-1)
        h = modulate(self.norm1(x), s1, sc1)
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        x = x + g1 * self.proj(h.transpose(1, 2).reshape(b, n, d))
        x = x + g2 * self.mlp(modulate(self.norm2(x), s2, sc2))
        return x


class WorldModel(nn.Module):
    def __init__(self, cfg: WorldModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or WorldModelConfig()
        self.patch_in = nn.Linear(cfg.patch_dim, cfg.dim)
        self.pos_space = nn.Parameter(torch.zeros(1, 1, cfg.tokens_per_frame, cfg.dim))
        self.pos_time = nn.Parameter(torch.zeros(1, cfg.max_frames, 1, cfg.dim))
        nn.init.normal_(self.pos_space, std=0.02)
        nn.init.normal_(self.pos_time, std=0.02)
        self.action_mlp = nn.Sequential(
            nn.Linear(cfg.action_dim, cfg.cond_dim), nn.SiLU(), nn.Linear(cfg.cond_dim, cfg.cond_dim)
        )
        self.source_emb = nn.Embedding(cfg.num_sources, cfg.cond_dim)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))
        self.norm_out = nn.LayerNorm(cfg.dim, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(cfg.cond_dim, 2 * cfg.dim))
        self.patch_out = nn.Linear(cfg.dim, cfg.patch_dim)
        for m in (self.ada_out[-1], self.patch_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------ patching
    def patchify(self, z: torch.Tensor) -> torch.Tensor:
        """[B, T, C, H, W] -> [B, T, N, C*p*p]"""
        b, t, c, h, w = z.shape
        p = self.cfg.patch
        z = z.reshape(b, t, c, h // p, p, w // p, p).permute(0, 1, 3, 5, 2, 4, 6)
        return z.reshape(b, t, (h // p) * (w // p), c * p * p)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        b, t, n, _ = x.shape
        p, c = self.cfg.patch, self.cfg.latent_channels
        g = self.cfg.latent_size // p
        x = x.reshape(b, t, g, g, c, p, p).permute(0, 1, 4, 2, 5, 3, 6)
        return x.reshape(b, t, c, g * p, g * p)

    def frame_mask(self, t: int, device) -> torch.Tensor:
        """Boolean block-causal mask over T*N tokens (True = may attend)."""
        n = self.cfg.tokens_per_frame
        frame_ids = torch.arange(t, device=device).repeat_interleave(n)
        return frame_ids[:, None] >= frame_ids[None, :]

    # ------------------------------------------------------------------ forward
    def forward(self, latents: torch.Tensor, actions: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """Predict next-frame latents.

        latents: [B, T, 4, 16, 16]  frames 0..T-1
        actions: [B, T, 7]          action taken at each frame
        source:  [B]                0 = Bridge, 1 = sim
        returns  [B, T, 4, 16, 16]  predictions for frames 1..T
        """
        b, t = latents.shape[:2]
        if t > self.cfg.max_frames:
            raise ValueError(f"sequence of {t} frames exceeds max_frames={self.cfg.max_frames}")
        n = self.cfg.tokens_per_frame
        x = self.patch_in(self.patchify(latents)) + self.pos_space + self.pos_time[:, :t]
        x = x.reshape(b, t * n, -1)
        cond = self.action_mlp(actions) + self.source_emb(source)[:, None]  # [B, T, cond]
        cond = cond.repeat_interleave(n, dim=1)  # per token
        mask = self.frame_mask(t, x.device)
        for blk in self.blocks:
            x = blk(x, cond, mask)
        shift, scale = self.ada_out(cond).chunk(2, dim=-1)
        x = self.patch_out(modulate(self.norm_out(x), shift, scale))
        delta = self.unpatchify(x.reshape(b, t, n, -1))
        return latents + delta

    @torch.no_grad()
    def rollout(self, context: torch.Tensor, actions: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """Autoregressively imagine future latents.

        context: [B, C, 4, 16, 16]  observed frames (C >= 1)
        actions: [B, C-1+H, 7]      actions for the context transitions followed by H future actions
        returns  [B, H, 4, 16, 16]  imagined frames
        """
        c = context.shape[1]
        horizon = actions.shape[1] - (c - 1)
        frames = context
        preds = []
        for h in range(horizon):
            window = frames[:, -self.cfg.max_frames :]
            start = frames.shape[1] - window.shape[1]
            acts = actions[:, start : frames.shape[1]]
            nxt = self(window, acts, source)[:, -1:]
            preds.append(nxt)
            frames = torch.cat([frames, nxt], dim=1)
        return torch.cat(preds, dim=1)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict:
        return asdict(self.cfg)
