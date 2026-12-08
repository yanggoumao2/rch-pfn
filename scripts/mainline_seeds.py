"""Seed summary of main-line evaluations (E6): mean and spread of the C1 metrics over seeds.

  python scripts/mainline_seeds.py --runs runs/mainline --out reports/mainline/E6/seeds.json \
      sim_force=R3-sim_force-s0,E6-sim_force-s1,E6-sim_force-s2 ...

Each argument names a variant and its runs (one per seed); every run must hold
eval-<split>/summary.json from scripts/mainline_eval.py. For each split and query fraction it
reports the final-pass (q1) success, slip-in-window, wall-began and wall-contact AUROC, success
Brier and hole error, per seed and as mean and sample standard deviation, plus the per-seed
difference of the full-history variant against each other variant (paired by seed).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SPLITS = ("val", "test_system", "test_composition")
METRICS = ("success_auroc", "slip_in_window_auroc", "wall_began_auroc", "wall_contact_auroc",
           "success_brier", "hole_error_mm", "hole_offset_mae_mm")


def load(runs: Path, run: str, split: str) -> dict | None:
    path = runs / run / f"eval-{split}" / "summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def metric(summary: dict, fraction: str, name: str):
    block = summary.get("by_query_fraction", {}).get(fraction, summary)
    return block.get("q1", {}).get(name)


def stats(values: list) -> dict:
    clean = [v for v in values if v is not None]
    if not clean:
        return {"n": 0}
    return {"n": len(clean), "mean": float(np.mean(clean)),
            "sd": float(np.std(clean, ddof=1)) if len(clean) > 1 else None, "per_seed": values}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("variants", nargs="+", help="NAME=RUN,RUN,...")
    parser.add_argument("--runs", type=Path, default=Path("runs/mainline"))
    parser.add_argument("--reference", default="sim_force", help="variant compared against the others")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    variants = {item.split("=", 1)[0]: item.split("=", 1)[1].split(",") for item in args.variants}
    report = {"variants": variants, "splits": {}}
    for split in SPLITS:
        summaries = {v: [load(args.runs, r, split) for r in runs] for v, runs in variants.items()}
        fractions = sorted({f for s in summaries.values() for x in s if x for f in x.get("by_query_fraction", {})})
        block = {}
        for fraction in fractions:
            entry = {}
            for v, items in summaries.items():
                entry[v] = {m: stats([metric(x, fraction, m) if x else None for x in items]) for m in METRICS}
            ref = summaries.get(args.reference)
            if ref:
                for v, items in summaries.items():
                    if v == args.reference:
                        continue
                    diffs = {}
                    for m in METRICS:
                        pairs = [(metric(a, fraction, m), metric(b, fraction, m)) for a, b in zip(ref, items) if a and b]
                        d = [x - y for x, y in pairs if x is not None and y is not None]
                        diffs[m] = stats(d)
                    entry[f"{args.reference}_minus_{v}"] = diffs
            block[fraction] = entry
        report["splits"][split] = block
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    for split in SPLITS:
        print(f"== {split}")
        for fraction, entry in report["splits"][split].items():
            row = []
            for v in variants:
                s = entry[v]["success_auroc"]
                sl = entry[v]["slip_in_window_auroc"]
                if s.get("n"):
                    row.append(f"{v} succ {s['mean']:.3f}±{(s['sd'] or 0):.3f} slip "
                               f"{(sl.get('mean') or float('nan')):.3f}±{(sl.get('sd') or 0):.3f} (n={s['n']})")
            print(f"  q{fraction}: " + " | ".join(row))


if __name__ == "__main__":
    main()
