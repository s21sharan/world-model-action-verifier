"""Encode .npz episodes into a VAE latent cache.

    python scripts/encode_latents.py --src data/bridge --out data/bridge_latents.pt
    python scripts/encode_latents.py --src data/sim --out data/sim_latents.pt
"""

import argparse

import torch

from wmav.data.latents import build_cache
from wmav.models.vae import FrozenVAE
from wmav.utils import get_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default=None)
    p.add_argument("--fp16", action="store_true", help="half-precision VAE (about 20%% faster on MPS)")
    args = p.parse_args()
    vae = FrozenVAE(device=get_device(args.device), dtype=torch.float16 if args.fp16 else torch.float32)
    cache = build_cache(args.src, args.out, vae, args.batch_size)
    print(f"{len(cache['starts'])} episodes, {len(cache['latents'])} frames -> {args.out}")


if __name__ == "__main__":
    main()
