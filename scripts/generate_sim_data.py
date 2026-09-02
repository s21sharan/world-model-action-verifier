"""Generate MuJoCo rollouts.

    python scripts/generate_sim_data.py --episodes 5000 --out data/sim
"""

import argparse

from wmav.data.sim_rollouts import generate_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--out", default="data/sim")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--start", type=int, default=0, help="first episode index (for appending)")
    args = p.parse_args()
    n = generate_dataset(args.episodes, args.out, workers=args.workers, start=args.start)
    print(f"wrote {n} episodes to {args.out}")


if __name__ == "__main__":
    main()
