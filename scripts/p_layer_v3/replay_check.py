"""Replay determinism check for closed-loop insertion (V5 pre-registration revision 2, section 5 item 2).

  python scripts/p_layer_v3/replay_check.py --pairs ORIGINAL_RUN:REPAIR_RUN [...] --output replay-check.json

A repair run (rotor runner --repair-mode with a .repair.json) must be the original episode up to the start of
the insertion at C: same commands, so the same touches at A and B. For each pair (run directories holding
episode/model-observations.jsonl and episode/outcome.json) this compares every model-visible number of every
physics step before insert_start_s (the original's probe schedule): joint positions, velocities, actions,
and every other numeric field of those rows. Pass: the same steps and max |difference| <= TOLERANCE in every
pair. Written before any repair run (design 2026-12-12); not to be loosened after seeing results.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

TOLERANCE = 1e-6  # rad, m, rad/s, m/s: a replay of the same commands is expected to be exact


def leaves(value, prefix=""):
    """Numeric leaves of a JSON value, keyed by path (booleans and strings excluded)."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return {}
    if isinstance(value, (int, float)):
        return {prefix: float(value)}
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            out.update(leaves(v, f"{prefix}/{k}"))
        return out
    if isinstance(value, list):
        out = {}
        for i, v in enumerate(value):
            out.update(leaves(v, f"{prefix}[{i}]"))
        return out
    return {}


def insert_start(run: Path) -> float:
    outcome = json.loads((run / "episode" / "outcome.json").read_text())
    probe = outcome.get("probe") or outcome.get("case", {}).get("probe") or {}
    if "insert_start_s" not in probe:
        raise SystemExit(f"{run}: no probe.insert_start_s in outcome.json")
    return float(probe["insert_start_s"])


def rows_before(run: Path, t_end: float) -> list[dict]:
    out = []
    with (run / "episode" / "model-observations.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("time_s") is not None and row["time_s"] >= t_end:
                break
            out.append(row)
    return out


def compare(original: Path, repair: Path) -> dict:
    t_end = insert_start(original)
    a, b = rows_before(original, t_end), rows_before(repair, t_end)
    result = {"original": str(original), "repair": str(repair), "insert_start_s": t_end,
              "steps": [len(a), len(b)], "max_abs_diff": 0.0, "worst_field": None, "missing_fields": 0}
    if len(a) != len(b) or not a:
        result["pass"] = False
        return result
    for ra, rb in zip(a, b):
        la, lb = leaves(ra), leaves(rb)
        result["missing_fields"] += len(set(la) ^ set(lb))
        for k in set(la) & set(lb):
            d = abs(la[k] - lb[k]) if math.isfinite(la[k]) and math.isfinite(lb[k]) else math.inf
            if d > result["max_abs_diff"]:
                result["max_abs_diff"], result["worst_field"] = d, k
    result["pass"] = result["missing_fields"] == 0 and result["max_abs_diff"] <= TOLERANCE
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", nargs="+", required=True, help="ORIGINAL_RUN:REPAIR_RUN")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = [compare(Path(o), Path(r)) for o, r in (p.split(":", 1) for p in args.pairs)]
    out = {"tolerance": TOLERANCE, "pairs": pairs, "pass": all(p["pass"] for p in pairs)}
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(f"replay check: {sum(p['pass'] for p in pairs)}/{len(pairs)} pairs identical before the insertion; "
          f"max |diff| {max(p['max_abs_diff'] for p in pairs):.3g}")
    raise SystemExit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
