"""Train the diffusion policy on MuJoCo demos.

    python scripts/train_policy.py --out checkpoints/policy
"""

import argparse

from wmav.training.policy_trainer import train_policy
from wmav.utils import load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/policy.yaml")
    p.add_argument("--out", default="checkpoints/policy")
    p.add_argument("--device", default=None)
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    path = train_policy(load_config(args.config, args.overrides), args.out, args.device)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
