"""Summarize an E5 v3 insertion layer (scripts/p_layer_v3/plan_insert.py).

  python scripts/p_layer_v3/e5_summary.py E5_LAYER [--out summary.json]

Per strategy: task success over all planned episodes, over the episodes whose blind (nominal)
insertion failed (recovered) and over those where it succeeded (kept), by split and by hole
offset magnitude. ``blind`` is the original v3 episode. Episodes whose strategy run has no
outcome yet are counted as pending. Paired comparisons use McNemar's exact test on episodes
that both strategies finished.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 1.6))


def outcome(layer: Path, name: str) -> bool | None:
    path = layer / "runs" / name / "episode" / "outcome.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    return bool(result.get("success"))


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2 ** n)
    return {"only_first": only_a, "only_second": only_b, "p_two_sided": p}


def rate(values: list[bool]) -> dict:
    return {"n": len(values), "success": int(sum(values)),
            "rate": round(float(np.mean(values)), 4) if values else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("layer", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    plan = json.loads((args.layer / "plan.json").read_text())
    strategies = ["blind", *plan["strategies"]]
    rows = []
    for ep in plan["episodes"]:
        row = {"case": ep["case"], "split": ep["split"], "layer": ep["layer"],
               "r_mm": float(np.linalg.norm(ep["true_offset_uv_mm"])), "blind": ep["blind_success"]}
        for s in plan["strategies"]:
            row[s] = outcome(args.layer, f"{ep['case']}-ins-{s.replace('_', '-')}")
        rows.append(row)
    report = {"episodes": len(rows), "strategies": {}, "paired": {}}
    for s in strategies:
        done = [r for r in rows if r[s] is not None]
        entry = {"pending": len(rows) - len(done), "all": rate([r[s] for r in done]),
                 "blind_failed": rate([r[s] for r in done if not r["blind"]]),
                 "blind_succeeded": rate([r[s] for r in done if r["blind"]])}
        for split in sorted({r["split"] for r in rows}):
            entry[split] = rate([r[s] for r in done if r["split"] == split])
        for lo, hi in BINS:
            entry[f"r_{lo}-{hi}mm"] = rate([r[s] for r in done if lo <= r["r_mm"] < hi])
        report["strategies"][s] = entry
    for i, a in enumerate(strategies):
        for b in strategies[i + 1:]:
            both = [r for r in rows if r[a] is not None and r[b] is not None]
            report["paired"][f"{a}_vs_{b}"] = {"n": len(both), **mcnemar([r[a] for r in both], [r[b] for r in both])}
    report["rows"] = rows
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
