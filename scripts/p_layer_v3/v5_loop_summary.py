"""V5 closed-loop insertion summary, M against O1 (V5 pre-registration revision 2, section 3; fixed before unblinding).

  python scripts/p_layer_v3/v5_loop_summary.py --groups GM --layers LOOP1 LOOP2 --output loop-summary.json

Episodes: the out-of-range test episodes planned in the closed-loop layers (plan.json, scripts/p_layer_v3/
plan_insert.py; blind = the original episode's own insertion). Strategies: blind, oracle_hole, m_s0, o1_s0,
m_s1, o1_s1. Success = outcome.json "success" of <case>-ins-<strategy> (underscores as hyphens).
Primary, per seed k in {0, 1}: d_k = success(M-sk) - success(O1-sk) over the episodes where both have an outcome;
95 % interval by resampling the out-of-range test GROUPS with replacement (10000 draws, rng seed 20261216,
percentile), statistic recomputed on the pooled episodes of the drawn groups. Verdict: both lower bounds > 0
-> "support"; one -> "partial"; none -> "no support". McNemar's exact two-sided p per seed is descriptive.
Missing outcomes drop the episode from the comparisons involving that strategy and are listed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

STRATEGIES = ("blind", "oracle_hole", "m_s0", "o1_s0", "m_s1", "o1_s1")
DRAWS, RNG_SEED = 10000, 20261216


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n)
    return {"only_m": only_a, "only_o1": only_b, "p_two_sided": p}


def cluster_interval(groups: list[str], diff: np.ndarray, draws: int = DRAWS, seed: int = RNG_SEED) -> list[float]:
    """95 % percentile interval of the mean paired difference, resampling groups with replacement."""
    names = sorted(set(groups))
    by = {g: diff[[i for i, x in enumerate(groups) if x == g]] for g in names}
    rng = np.random.default_rng(seed)
    stats = np.empty(draws)
    for k in range(draws):
        pick = rng.integers(0, len(names), len(names))
        values = np.concatenate([by[names[j]] for j in pick])
        stats[k] = values.mean()
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def outcomes(layers: list[Path]) -> tuple[dict, dict]:
    """case -> {strategy: success or None}, case -> record (from plan.json)."""
    table, records = {}, {}
    for layer in layers:
        plan = json.loads((layer / "plan.json").read_text())
        for rec in plan["episodes"]:
            case = rec["case"]
            records.setdefault(case, rec)
            row = table.setdefault(case, {"blind": bool(rec["blind_success"])})
            for strategy in plan["strategies"]:
                path = layer / "runs" / f"{case}-ins-{strategy.replace('_', '-')}" / "episode" / "outcome.json"
                row[strategy] = bool(json.loads(path.read_text()).get("success")) if path.exists() else None
    return table, records


def summarize(groups_dir: Path, layers: list[Path]) -> dict:
    episodes = json.loads((groups_dir / "episodes.json").read_text())["episodes"]
    group_of = {e["episode_id"].lower(): e["system_group_id"] for e in episodes if e["split"] == "test-composition"}
    table, _ = outcomes(layers)
    extra = sorted(set(table) - set(group_of))
    if extra:
        raise SystemExit(f"planned cases outside the out-of-range test split: {extra[:5]}")
    missing = {s: sorted(c for c in group_of if table.get(c, {}).get(s) is None) for s in STRATEGIES}
    rates = {}
    for s in STRATEGIES:
        vals = [table[c][s] for c in group_of if table.get(c, {}).get(s) is not None]
        rates[s] = {"n": len(vals), "success": int(sum(vals)), "rate": (sum(vals) / len(vals)) if vals else None}
    seeds = {}
    for k in (0, 1):
        m, o = f"m_s{k}", f"o1_s{k}"
        cases = sorted(c for c in group_of if table.get(c, {}).get(m) is not None and table[c].get(o) is not None)
        if not cases:
            seeds[k] = {"episodes": 0, "difference": None, "interval95": None, "lower_above_zero": None}
            continue
        a = [table[c][m] for c in cases]
        b = [table[c][o] for c in cases]
        diff = np.asarray(a, float) - np.asarray(b, float)
        lo, hi = cluster_interval([group_of[c] for c in cases], diff)
        seeds[k] = {"episodes": len(cases), "groups": len({group_of[c] for c in cases}),
                    "m_rate": float(np.mean(a)), "o1_rate": float(np.mean(b)), "difference": float(diff.mean()),
                    "interval95": [lo, hi], "lower_above_zero": lo > 0, "mcnemar": mcnemar(a, b)}
    above = [seeds[k]["lower_above_zero"] for k in (0, 1)]
    if None in above:
        verdict = None  # a seed without results: no verdict
    else:
        verdict = {2: "support", 1: "partial", 0: "no support"}[sum(above)]
    return {"episodes_out_of_range_test": len(group_of), "rates": rates, "seeds": seeds, "verdict": verdict,
            "missing": {s: v for s, v in missing.items() if v}, "draws": DRAWS, "rng_seed": RNG_SEED}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--groups", type=Path, required=True, help="main manifest directory (out-of-range test split)")
    parser.add_argument("--layers", type=Path, nargs="+", required=True, help="closed-loop layers (plan.json, runs/)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = summarize(args.groups, args.layers)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"verdict": out["verdict"], "seeds": {k: v["difference"] for k, v in out["seeds"].items()}}))


if __name__ == "__main__":
    main()
