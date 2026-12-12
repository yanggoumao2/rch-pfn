"""Summarize the v4 scaling curve (scripts/mainline_v4scale.sh): hole C error at the 0 % query.

  python configs/labutopia/v4scale/scale_table.py --runs runs/mainline --order RUN ... --output OUT.json

For every run and evaluation (val, scaletest-system, scaletest-composition) it reads
eval-<tag>/episodes.jsonl and reports, at query fraction 0 (after holes A and B, before C):
  err      mean |believed - true| hole offset (mm, 2-D; = summary hole_error_mm at 0.00)
  debiased the same after removing the run's mean offset error on that evaluation (the seed-specific
           constant bias seen in v4 two-pass s0, 组会纪要 section 2 item 4)
for q0 (first pass) and q1 (final pass). Cells (arm, systems) get the mean and sample sd over seeds,
and the arm differences twopass-onepass and twopass-loop paired by seed. Numbers only.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

TAGS = ("val", "scaletest-system", "scaletest-composition")
V4_REUSED = {"V4-sim_force": "twopass", "V4-rounds1": "onepass"}


def cell_of(run: str) -> tuple[str, int, int]:
    m = re.fullmatch(r"V4S-(\w+)-n(\d+)-s(\d+)", run)
    if m:
        return m[1], int(m[2]), int(m[3])
    m = re.fullmatch(r"(V4-\w+)-s(\d+)", run)
    if m and m[1] in V4_REUSED:
        return V4_REUSED[m[1]], 24, int(m[2])
    raise ValueError(f"not a scaling-curve run: {run}")


def errors(path: Path) -> dict | None:
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if abs(r["query_fraction"]) < 1e-9]
    out = {"episodes": len(rows)}
    true = np.array([r["true_offset_uv_mm"] for r in rows])
    for q in ("q0", "q1"):
        diff = np.array([r[q]["offset_uv_mm"] for r in rows]) - true
        out[q] = {"err": float(np.linalg.norm(diff, axis=1).mean()),
                  "debiased": float(np.linalg.norm(diff - diff.mean(0), axis=1).mean()),
                  "bias": [float(x) for x in diff.mean(0)]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--order", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    per_run = {}
    for run in args.order:
        arm, n, seed = cell_of(run)
        per_run[run] = {"arm": arm, "systems": n, "seed": seed,
                        **{tag: errors(args.runs / run / f"eval-{tag}" / "episodes.jsonl") for tag in TAGS}}
    cells, diffs = {}, {}
    for tag in TAGS:
        for metric in ("err", "debiased"):
            table = {}
            for r in per_run.values():
                if r[tag] is not None:
                    table.setdefault((r["arm"], r["systems"]), {})[r["seed"]] = r[tag]["q1"][metric]
            for (arm, n), by_seed in sorted(table.items()):
                v = np.array(list(by_seed.values()))
                cells.setdefault(tag, {}).setdefault(metric, {})[f"{arm}-n{n}"] = {
                    "seeds": len(v), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None}
            for other in ("onepass", "loop"):
                for n in sorted({k[1] for k in table}):
                    a, b = table.get(("twopass", n), {}), table.get((other, n), {})
                    common = sorted(set(a) & set(b))
                    if common:
                        d = np.array([a[s] - b[s] for s in common])
                        diffs.setdefault(tag, {}).setdefault(metric, {})[f"twopass-{other}-n{n}"] = {
                            "seeds": common, "mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else None}
    args.output.write_text(json.dumps({"cells": cells, "paired_differences": diffs, "runs": per_run}, indent=1) + "\n")
    for tag in TAGS:
        for key, c in cells.get(tag, {}).get("debiased", {}).items():
            print(f"{tag:22s} {key:16s} debiased q1 {c['mean']:.3f} sd {c['sd']} n={c['seeds']}")


if __name__ == "__main__":
    main()
