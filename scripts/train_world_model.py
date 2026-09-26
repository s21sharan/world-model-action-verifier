"""Train the world model.

    python scripts/train_world_model.py --stage pretrain --out checkpoints/wm
    python scripts/train_world_model.py --stage finetune --init checkpoints/wm/pretrain_best.pt --out checkpoints/wm

Override any config value with key=value, e.g. stages.pretrain.steps=2000.
"""

import argparse

from wmav.training.world_model_trainer import train_stage
from wmav.utils import load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/world_model.yaml")
    p.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
    p.add_argument("--out", default="checkpoints/wm")
    p.add_argument("--init", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)
    best = train_stage(cfg, args.stage, args.out, args.init, args.device)
    print(f"best checkpoint: {best}")


if __name__ == "__main__":
    main()
