"""Render one verifier decision: the current view plus each candidate's imagined future and score.

    python scripts/visualize_decision.py --task 0 --scorer oracle
    python scripts/visualize_decision.py --task 15 --scorer vlm   # calls Claude once
"""

import argparse
from pathlib import Path

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from wmav.envs.tabletop import TabletopEnv
from wmav.envs.tasks import task_suite
from wmav.models.vae import FrozenVAE
from wmav.training.policy_trainer import load_policy
from wmav.training.world_model_trainer import load_world_model
from wmav.utils import get_device
from wmav.verify.agent import candidate_progress
from wmav.verify.scorers import OracleSimScorer, VLMScorer
from wmav.verify.selector import Imaginer, ImagineVerifySelector, PolicyProposer


def label(img: np.ndarray, text: str) -> np.ndarray:
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, pil.width, 14], fill=(0, 0, 0))
    d.text((3, 1), text, fill=(255, 255, 255))
    return np.asarray(pil)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--steps-before", type=int, default=6, help="run the policy this many steps first so the scene is mid-task")
    p.add_argument("--scorer", choices=["vlm", "oracle"], default="oracle")
    p.add_argument("--policy", default="checkpoints/policy/policy.pt")
    p.add_argument("--wm", default="checkpoints/wm/finetune_best.pt")
    p.add_argument("--out", default="outputs/decision.png")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    dev = get_device()
    policy, pstats = load_policy(args.policy, dev)
    wm, wstats = load_world_model(args.wm, dev)
    proposer = PolicyProposer(policy, pstats, dev)
    scorer = VLMScorer() if args.scorer == "vlm" else OracleSimScorer()
    sel = ImagineVerifySelector(proposer, Imaginer(wm, wstats, FrozenVAE(device=dev), dev), scorer, max_rounds=1)

    task = task_suite()[args.task]
    env = TabletopEnv()
    obs = env.reset(seed=task.layout_seed)
    sg = task.subgoals[0]
    gen = torch.Generator().manual_seed(args.seed)
    history, prev = [obs["image"]], []
    for a in proposer(obs, sg, 1, gen)[0][: args.steps_before]:
        obs, _ = env.step(a)
        history.append(obs["image"])
        prev.append(a)
    kw = {"env": env} if args.scorer == "oracle" else {}
    d = sel.choose(obs, sg, history[-2:], prev[-1:], gen, **kw)
    truth = candidate_progress(env, sg, d.candidates[:, : sel.horizon])

    rows = []
    for i, frames in enumerate(d.imagined):
        strip = np.concatenate([frames[j] for j in (1, 3, 5, 7)], axis=1)
        mark = " <- chosen" if i == d.index else ""
        rows.append(label(strip, f"cand {i}  score {d.scores[i]:.1f}  true dprogress {truth[i]:+.2f}{mark}"))
    head = label(np.concatenate([obs["image"]] + [np.zeros_like(obs["image"])] * 3, axis=1), f"now: {sg.describe()}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(out, np.concatenate([head] + rows, axis=0))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
