"""Aggregate closed-loop episode results into the headline numbers."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from wmav.verify.agent import EpisodeResult, is_failing


def summarize(results: list[EpisodeResult]) -> dict:
    by_mode = defaultdict(list)
    for r in results:
        by_mode[r.mode].append(r)
    out = {}
    for mode, rs in by_mode.items():
        s = {
            "episodes": len(rs),
            "successes": int(sum(r.success for r in rs)),
            "success_rate": float(np.mean([r.success for r in rs])),
            "mean_decision_seconds": float(np.mean([t for r in rs for t in r.decision_seconds])),
            "mean_steps": float(np.mean([r.steps for r in rs])),
        }
        recs = [rec for r in rs for rec in r.records if rec.progress_delta]
        if recs:
            first_failing = [rec for rec in recs if is_failing(rec.progress_delta[0])]
            blocked = [rec for rec in first_failing if not is_failing(rec.progress_delta[rec.chosen])]
            chosen_failing = [rec for rec in recs if is_failing(rec.progress_delta[rec.chosen])]
            s.update(
                decisions=len(recs),
                # chunks the baseline would have run that fail, and how many the verifier swapped for a non-failing one
                first_sample_failing=len(first_failing),
                failing_blocked=len(blocked),
                failing_blocked_rate=len(blocked) / max(len(first_failing), 1),
                first_sample_failing_rate=len(first_failing) / len(recs),
                chosen_failing_rate=len(chosen_failing) / len(recs),
                resample_rate=float(np.mean([rec.rounds > 1 for rec in recs])),
                replan_rate=float(np.mean([rec.replan for rec in recs])),
            )
        out[mode] = s
    if "baseline" in out and "verify" in out:
        out["inference_cost_ratio"] = out["verify"]["mean_decision_seconds"] / max(out["baseline"]["mean_decision_seconds"], 1e-9)
    return out
