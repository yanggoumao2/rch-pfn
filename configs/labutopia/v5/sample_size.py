"""V5 out-of-range test size n* from O1 and O2 only (V5 pre-registration v3 section 2; reviewer V-2).

  python configs/labutopia/v5/sample_size.py --runs runs/mainline --config configs/labutopia/v5/system_groups_v5.json \
      --output logs/mainline/v5/sample-size.json

Must run after every O1 and O2 seed is evaluated on the out-of-range DEV set and BEFORE any evaluation
of M on that set. It opens only the ten files of ALLOWED below (O1 and O2, seeds s0-s4, dev evaluation);
every file access goes through read_allowed, which refuses any other path, so nothing of M (or any other
arm) can be read. Changing ALLOWED is a pre-registration change (lead and reviewer).
It also refuses to run at all if any M dev evaluation directory (runs/V5-M*/eval-ooddev) already exists
(only the directory names are listed, nothing in them is opened; reviewer S-1), so "n* before M's dev
evaluation" is enforced by the code. The output records the sha256 of the ten inputs and of the v5
config, whose layout gives the number of out-of-range families (reviewer S-2).

Metric (as the primary metric): hole C error at the 0 % query, |q1 offset - true offset| in mm, per episode.
Fixed formula (pre-registration v3):
  d_e      = mean over seeds of err_O1(e) - mean over seeds of err_O2(e)        (combined-test scale)
  SD_u     = max(sd(d_e), mean over seeds of sd(err_O1 - err_O2 per seed) / sqrt(5))
             * sqrt((n - 1) / chi2.ppf(0.2, n - 1))        (floor first, then the one-sided 80 % bound; F-1)
  delta    = 0.08 * min(O1, O2 dev error), dev error = mean over episodes of the seed-mean error (F-2)
  n*       = ceil(1.9 * (z_0.995 + z_0.8)^2 * SD_u^2 / delta^2 / 0.955)          (z_0.995 = 2.576: Holm, 5 comparisons)
  episodes = 180 if n* <= 180, else 180 plus whole groups of 15 added in turn over the out-of-range
             families until >= n*, at most 270 (then power_below_80 = true)
Every seed must have the same dev episodes; otherwise it stops (no partial answer).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm

SEEDS = range(5)
DEV_EVAL = "eval-ooddev"   # mainline_eval output of the out-of-range dev split
ALLOWED = tuple(f"{arm}-s{s}/{DEV_EVAL}/episodes.jsonl" for arm in ("V5-O1", "V5-O2") for s in SEEDS)
DEFF, WILCOXON_ARE, MIN_EFFECT, ALPHA, POWER = 1.9, 0.955, 0.08, 0.01, 0.8
BASE, CAP, GROUP = 180, 270, 15


def read_allowed(runs: Path, rel: str) -> bytes:
    """The only way this script reads a file: rel must be one of ALLOWED, and resolve inside runs."""
    if rel not in ALLOWED:
        raise SystemExit(f"refusing to read {rel}: not an O1/O2 dev evaluation (pre-registered whitelist)")
    path = (runs / rel).resolve()
    if not path.is_relative_to(runs.resolve()) or path != (runs.resolve() / rel):
        raise SystemExit(f"refusing to read {rel}: resolves outside the whitelisted location ({path})")
    return path.read_bytes()  # raw bytes: the recorded sha256 equals sha256sum of the file


def episode_errors(text: str) -> dict[str, float]:
    out = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if abs(r["query_fraction"]) < 1e-9:
            d = np.subtract(r["q1"]["offset_uv_mm"], r["true_offset_uv_mm"])
            out[f"{r['system_id']}/{r['episode_id']}"] = float(np.hypot(*d))
    return out


def n_star(o1: list[dict[str, float]], o2: list[dict[str, float]], families: int) -> dict:
    keys = sorted(o1[0])
    if any(sorted(e) != keys for e in o1 + o2) or not keys:
        raise SystemExit("O1 and O2 seeds do not cover the same dev episodes; not computed")
    a = np.array([[e[k] for k in keys] for e in o1])   # seeds x episodes
    b = np.array([[e[k] for k in keys] for e in o2])
    n = len(keys)
    combined = float(np.std(a.mean(0) - b.mean(0), ddof=1))
    floor = float(np.mean([np.std(x - y, ddof=1) for x, y in zip(a, b)]) / math.sqrt(len(a)))
    sd = max(combined, floor)
    sd_u = sd * math.sqrt((n - 1) / chi2.ppf(0.2, n - 1))
    delta = MIN_EFFECT * min(float(a.mean(0).mean()), float(b.mean(0).mean()))  # the stronger control (F-2)
    z = norm.ppf(1 - ALPHA / 2) + norm.ppf(POWER)
    need = math.ceil(DEFF * z * z * sd_u * sd_u / (delta * delta) / WILCOXON_ARE)
    episodes, added = BASE, 0
    while episodes < min(need, CAP):
        episodes, added = episodes + GROUP, added + 1
    return {"dev_episodes": n, "seeds": len(a), "sd_combined": combined, "sd_floor": floor, "sd": sd, "sd_upper80": sd_u,
            "o1_mean_err_mm": float(a.mean(0).mean()), "o2_mean_err_mm": float(b.mean(0).mean()), "delta_mm": delta,
            "delta_from": "O1" if a.mean(0).mean() <= b.mean(0).mean() else "O2", "z_sum": z, "n_star": need,
            "test_episodes": episodes, "groups_added": added,
            "groups_added_per_family": [added // families + (i < added % families) for i in range(families)],
            "power_below_80": need > CAP}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="configs/labutopia/v5/system_groups_v5.json (layout chosen)")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output} (n* is computed once)")
    started = sorted(p.parent.name for p in args.runs.glob("V5-M*/eval-ooddev"))
    if started:  # directory names only; nothing of M is opened
        raise SystemExit(f"M dev evaluations already exist ({started}): n* must be computed before them; not computed")
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    families = len(config["layouts"][config["layout"]]["ood_families"])
    texts = {rel: read_allowed(args.runs, rel) for rel in ALLOWED}
    errs = {rel: episode_errors(raw.decode()) for rel, raw in texts.items()}
    o1 = [errs[f"V5-O1-s{s}/{DEV_EVAL}/episodes.jsonl"] for s in SEEDS]
    o2 = [errs[f"V5-O2-s{s}/{DEV_EVAL}/episodes.jsonl"] for s in SEEDS]
    out = {"read": list(ALLOWED), "inputs_sha256": {rel: hashlib.sha256(raw).hexdigest() for rel, raw in texts.items()},
           "config": str(args.config), "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
           "layout": config["layout"], "layout_sha256": hashlib.sha256(json.dumps(
               config["layouts"][config["layout"]], sort_keys=True).encode()).hexdigest(),
           "out_of_range_families": families, **n_star(o1, o2, families)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
