"""Measure world model rollout quality on held-out episodes.

    python scripts/eval_world_model.py --ckpt checkpoints/wm/finetune_best.pt --source sim
"""

import argparse
import json
from pathlib import Path

import imageio
import torch

from wmav.eval.wm_metrics import comparison_grid, evaluate_rollouts
from wmav.models.vae import FrozenVAE
from wmav.training.world_model_trainer import load_world_model
from wmav.utils import get_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--source", choices=["sim", "bridge"], default="sim")
    p.add_argument("--context", type=int, default=2)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--out", default="outputs/wm_eval")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    dev = get_device(args.device)
    wm, stats = load_world_model(args.ckpt, dev)
    vae = FrozenVAE(device=dev)
    cache = torch.load(f"data/{args.source}_latents.pt", weights_only=False)
    metrics, examples = evaluate_rollouts(wm, stats, vae, cache, f"data/{args.source}", args.source,
                                          args.context, args.horizon, args.episodes, device=dev)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.source}_metrics.json").write_text(json.dumps(metrics, indent=2))
    imageio.imwrite(out / f"{args.source}_rollouts.png", comparison_grid(examples))
    print(json.dumps({k: metrics[k] for k in ("episodes", f"ssim_at_{args.horizon}")}))
    print("per-step SSIM      ", metrics["ssim"])
    print("copy-last-frame    ", metrics["copy_ssim"])
    print("VAE ceiling        ", metrics["vae_ssim"])
    print("motion MAE (model) ", metrics["motion_mae"])
    print("motion MAE (copy)  ", metrics["copy_motion_mae"])
    print("motion MAE (VAE)   ", metrics["vae_motion_mae"])


if __name__ == "__main__":
    main()
