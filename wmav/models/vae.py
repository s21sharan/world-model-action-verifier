"""Frozen pretrained VAE (Stable Diffusion's ft-MSE autoencoder).

128x128 RGB frames map to 4x16x16 latents (8x spatial downsampling). The world
model never sees pixels; it predicts in this latent space and we decode only
for the VLM verifier and for visualisation.
"""

from __future__ import annotations

import numpy as np
import torch
from diffusers import AutoencoderKL

VAE_ID = "stabilityai/sd-vae-ft-mse"
SCALE = 0.18215  # SD latent scaling so latents have roughly unit variance
LATENT_CHANNELS = 4
DOWNSAMPLE = 8


class FrozenVAE(torch.nn.Module):
    def __init__(self, model_id: str = VAE_ID, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32):
        super().__init__()
        self.vae = AutoencoderKL.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
        self.vae.requires_grad_(False)
        self.dtype = dtype

    @property
    def device(self) -> torch.device:
        return next(self.vae.parameters()).device

    @torch.no_grad()
    def encode(self, frames: torch.Tensor | np.ndarray) -> torch.Tensor:
        """uint8 [B, H, W, 3] -> latents [B, 4, H/8, W/8] (deterministic mean)."""
        x = to_vae_input(frames, self.device, self.dtype)
        return self.vae.encode(x).latent_dist.mean * SCALE

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> np.ndarray:
        """latents [B, 4, h, w] -> uint8 [B, H, W, 3]."""
        x = self.vae.decode(latents.to(self.device, self.dtype) / SCALE).sample
        return from_vae_output(x)

    @torch.no_grad()
    def encode_batched(self, frames: np.ndarray, batch_size: int = 64) -> torch.Tensor:
        out = [self.encode(frames[i : i + batch_size]).float().cpu() for i in range(0, len(frames), batch_size)]
        return torch.cat(out)


def to_vae_input(frames, device, dtype) -> torch.Tensor:
    x = torch.as_tensor(np.asarray(frames)).to(device)
    x = x.permute(0, 3, 1, 2).to(dtype) / 127.5 - 1.0
    return x


def from_vae_output(x: torch.Tensor) -> np.ndarray:
    x = ((x.float().clamp(-1, 1) + 1.0) * 127.5).round().byte()
    return x.permute(0, 2, 3, 1).cpu().numpy()
