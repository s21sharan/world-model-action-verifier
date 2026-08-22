"""Download and convert a BridgeData V2 subset.

    python scripts/download_bridge.py --episodes 2000 --out data/bridge
"""

import argparse

from wmav.data.bridge import download_subset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--out", default="data/bridge")
    p.add_argument("--cache", default="data/hf_cache")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    ok = download_subset(args.episodes, args.out, args.cache, args.seed, args.workers)
    print(f"converted {ok}/{args.episodes} episodes into {args.out}")


if __name__ == "__main__":
    main()
