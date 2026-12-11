"""Summarise a protocol-v4 rotor P layer (manifest from scripts/make_system_groups_v4.py).

  python scripts/p_layer_v3/rotor_layer_summary.py LAYER --manifest DIR [--workers 8] [--out summary.json]

Every manifest episode is resolved to its run (a later <case>-rs<N> resample replaces the original) and
read with rotor_probe_analyze.load. Reported per split: runs with outcome, physics gate (C as the driver
and the importer check it, A/B from rotor_hole_strict_geometry), task success and insertion (depth,
axis, settled), held slip, insertion-phase slip and the in-hand change before the insertion. Per pair
kind: whether the pair got identical commands (same start seed, so the leak gate), and per pair the RMS
difference of the tracking residual over the touches at A and at B (mrad) and of the tip-to-mouth
geometry (mm). Prefix pairs share A's mouth offset, so A should be small and B large; direction pairs
mirror every hole, so both should be large.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rotor_probe_analyze import load, same_clock, window_rms  # same directory


def resolve(layer: Path, case: str) -> Path | None:
    runs = layer / "runs"
    candidates = sorted(runs.glob(f"{case}-rs*"), reverse=True) + [runs / case]
    for run in candidates:  # the latest resample with an outcome, else the original
        if (run / "episode" / "outcome.json").exists():
            return run
    return None


def read(task: tuple[str, str]) -> tuple[str, dict | None]:
    case, path = task
    r = load(Path(path))
    if r is None or "error" in r:
        return case, r
    keep = {"success", "inserted", "failure_reasons", "held_slip_mm", "insert_phase_slip_mm", "gate",
            "rotor_hole_penetration_mm", "rotor_holes_geometry_safety_pass", "strict_geometry_C_pass",
            "segment_change_xyz_mm", "in_hand_change_total_mm", "mouth_offset_uv_mm", "rotor_turn_deg", "seed"}
    out = {k: r[k] for k in keep}
    out["arrays"] = {k: r[k] for k in ("time", "target", "residual")}
    out["touches"] = r["touches"]
    return case, out


def pair_entry(a: dict, b: dict) -> dict:
    n = same_clock(a["arrays"], b["arrays"])
    entry = {"commanded_max_mrad": None if n is None else
             round(float(np.abs(a["arrays"]["target"][:n] - b["arrays"]["target"][:n]).max() * 1000), 6)}
    for hole in ("A", "B"):
        idx = [k for k, t in enumerate(a["touches"]) if t["hole"] == hole]
        res = [window_rms(a["arrays"], b["arrays"], a["touches"][k]["window"], b["touches"][k]["window"], "residual", 1000)
               for k in idx]
        geo = [float(np.linalg.norm(np.subtract(a["touches"][k]["tip_to_mouth_uv_mm"], b["touches"][k]["tip_to_mouth_uv_mm"])))
               for k in idx if a["touches"][k]["tip_to_mouth_uv_mm"] and b["touches"][k]["tip_to_mouth_uv_mm"]]
        res = [x for x in res if x is not None]
        entry[f"{hole}_residual_mrad"] = round(float(np.mean(res)), 4) if res else None
        entry[f"{hole}_geometry_mm"] = round(float(np.mean(geo)), 4) if geo else None
    return entry


def q(values) -> list | None:
    values = [v for v in values if v is not None]
    return np.round(np.quantile(values, [0, 0.25, 0.5, 0.75, 1]), 3).tolist() if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("layer", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    episodes = json.loads((args.manifest / "episodes.json").read_text())["episodes"]
    tasks, missing = [], []
    for ep in episodes:
        case = ep["episode_id"].lower()
        run = resolve(args.layer, case)
        (tasks.append((case, str(run))) if run else missing.append(case))
    with ProcessPoolExecutor(args.workers) as pool:
        runs = dict(pool.map(read, tasks, chunksize=4))
    errors = {c: (r or {}).get("error") for c, r in runs.items() if r is None or "error" in r}
    ok = {c: r for c, r in runs.items() if c not in errors}
    report: dict = {"episodes": len(episodes), "missing": missing, "errors": errors,
                    "resampled": sorted(Path(p).name for _, p in tasks if "-rs" in Path(p).name), "splits": {}, "pairs": {}}
    by_split = defaultdict(list)
    for ep in episodes:
        r = ok.get(ep["episode_id"].lower())
        if r is not None:
            by_split[ep["split"]].append(r)
    for split, rs in by_split.items():
        gate = [r for r in rs if r["gate"] or any(v > 1.0 for v in r["rotor_hole_penetration_mm"].values())]
        report["splits"][split] = {
            "runs": len(rs), "gate_failures": len(gate),
            "success": sum(bool(r["success"]) for r in rs), "inserted": sum(bool(r["inserted"]) for r in rs),
            "held_slip_mm": q([r["held_slip_mm"] for r in rs]),
            "insert_phase_slip_mm": q([r["insert_phase_slip_mm"] for r in rs]),
            "in_hand_axial_change_mm": q([r["segment_change_xyz_mm"][2] for r in rs if r["segment_change_xyz_mm"]]),
            "in_hand_lateral_change_mm": q([float(np.hypot(*r["segment_change_xyz_mm"][:2])) for r in rs if r["segment_change_xyz_mm"]]),
        }
    pairs = defaultdict(list)
    for ep in episodes:
        for pid in ep["pair_ids"]:
            pairs[pid].append(ep["episode_id"].lower())
    by_kind = defaultdict(list)
    for pid, members in pairs.items():
        if len(members) != 2 or any(m not in ok for m in members):
            continue
        a, b = (ok[m] for m in members)
        if not a["touches"] or not b["touches"]:
            continue
        kind = "prefix" if pid.endswith("-pair-prefix") else "direction"
        by_kind[kind].append({"pair": pid, **pair_entry(a, b)})
    for kind, entries in by_kind.items():
        ratio = [e["B_residual_mrad"] / e["A_residual_mrad"] for e in entries if e["A_residual_mrad"] and e["B_residual_mrad"]]
        report["pairs"][kind] = {
            "pairs": len(entries),
            "identical_commands": sum(e["commanded_max_mrad"] == 0.0 for e in entries),
            "A_residual_mrad": q([e["A_residual_mrad"] for e in entries]),
            "B_residual_mrad": q([e["B_residual_mrad"] for e in entries]),
            "B_over_A_residual": q(ratio),
            "A_geometry_mm": q([e["A_geometry_mm"] for e in entries]),
            "B_geometry_mm": q([e["B_geometry_mm"] for e in entries]),
            "entries": entries,
        }
    print(json.dumps({k: v for k, v in report.items() if k != "pairs"}, indent=1))
    for kind, value in report["pairs"].items():
        print(kind, json.dumps({k: v for k, v in value.items() if k != "entries"}))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
