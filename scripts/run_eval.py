"""Closed-loop evaluation on the 50-task MuJoCo suite.

    # baseline only (no API calls)
    python scripts/run_eval.py --modes baseline --planner oracle

    # full method: Claude plans subgoals and scores imagined rollouts (costs API credits)
    python scripts/run_eval.py --modes baseline verify --planner llm --scorer vlm

    # analysis upper bound: perfect judge on true outcomes (no API calls)
    python scripts/run_eval.py --modes verify --planner oracle --scorer oracle --out outputs/eval_oracle

Results are appended per episode to <out>/episodes.jsonl, so an interrupted run
resumes where it stopped.
"""

import argparse
import dataclasses
import json
from pathlib import Path

from wmav.envs.tabletop import TabletopEnv
from wmav.envs.tasks import task_suite
from wmav.eval.summary import summarize
from wmav.models.vae import FrozenVAE
from wmav.training.policy_trainer import load_policy
from wmav.training.world_model_trainer import load_world_model
from wmav.utils import get_device, load_config
from wmav.verify.agent import Agent, EpisodeResult, StepRecord
from wmav.verify.claude_client import ClaudeJSON
from wmav.verify.planner import LLMPlanner, OraclePlanner
from wmav.verify.scorers import OracleSimScorer, VLMScorer
from wmav.verify.selector import Imaginer, ImagineVerifySelector, PolicyProposer


def load_done(path: Path) -> tuple[set, list[EpisodeResult]]:
    done, results = set(), []
    if path.exists():
        for line in path.read_text().splitlines():
            d = json.loads(line)
            d["records"] = [StepRecord(**r) for r in d["records"]]
            r = EpisodeResult(**d)
            results.append(r)
            done.add((r.task_id, r.seed, r.mode))
    return done, results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--modes", nargs="+", default=["baseline", "verify"], choices=["baseline", "verify"])
    p.add_argument("--planner", choices=["llm", "oracle"], default="llm")
    p.add_argument("--scorer", choices=["vlm", "oracle"], default="vlm")
    p.add_argument("--out", default="outputs/eval")
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int, default=None, help="stop after this many new episodes")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)
    dev = get_device(args.device)

    policy, pstats = load_policy(cfg["checkpoints"]["policy"], dev)
    proposer = PolicyProposer(policy, pstats, dev)
    tasks = task_suite(cfg["eval"]["num_tasks"])

    needs_claude = args.planner == "llm" or (args.scorer == "vlm" and "verify" in args.modes)
    llm = ClaudeJSON(cfg["claude"]["model"], cfg["claude"]["effort"]) if needs_claude else None
    planner = LLMPlanner(llm) if args.planner == "llm" else OraclePlanner({t.instruction: t.subgoals for t in tasks})

    selector = None
    if "verify" in args.modes:
        wm, wstats = load_world_model(cfg["checkpoints"]["world_model"], dev)
        imaginer = Imaginer(wm, wstats, FrozenVAE(device=dev), dev)
        scorer = VLMScorer(llm) if args.scorer == "vlm" else OracleSimScorer()
        v = cfg["verifier"]
        selector = ImagineVerifySelector(proposer, imaginer, scorer, v["num_candidates"], v["horizon"], v["threshold"], v["max_rounds"])

    agent = Agent(proposer, planner, selector, execute_steps=cfg["eval"]["execute_steps"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "episodes.jsonl"
    done, results = load_done(log)
    env = TabletopEnv()
    new = 0
    for task in tasks:
        for seed in cfg["eval"]["seeds"]:
            for mode in args.modes:
                if (task.task_id, seed, mode) in done:
                    continue
                if args.limit is not None and new >= args.limit:
                    break
                r = agent.run(env, task, seed, mode)
                results.append(r)
                new += 1
                with open(log, "a") as f:
                    f.write(json.dumps(dataclasses.asdict(r)) + "\n")
                print(f"task {task.task_id:2d} seed {seed} {mode:8s} {'OK  ' if r.success else 'FAIL'} steps={r.steps}")
    summary = summarize(results)
    if llm is not None:
        summary["claude_usage"] = {"calls": llm.usage.calls, "input_tokens": llm.usage.input_tokens, "output_tokens": llm.usage.output_tokens}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
