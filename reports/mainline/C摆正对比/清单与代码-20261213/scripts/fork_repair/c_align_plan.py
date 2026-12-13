"""C straightening comparison: write the oracle and oracle_tip insertions from the first-half runs.

  python scripts/fork_repair/c_align_plan.py --layer <C layer> --nominal-grasp <p-layer-v4ext>/bin/nominal_grasp.json \
      [--window-s 0.05] [--after-dwell-s 0.5]

Pre-registration reports/mainline/C摆正对比/预登记-20261213 (9fb83063), sections 2, 7.1 and 8.3. Every case in
LAYER/runlist.txt has run once with the V5 rotor runner built with --repair-mode but without a repair plan
(the nominal insertion: the "first half", and the source of the decision-time truth). The runner replays the
same commands up to the start of the insertion at hole C (insert_start_s), so a repair run equals that run
up to there (checked after the runs by scripts/p_layer_v3/replay_check.py). Per case this writes two repair
cases that insert along the real hole C:
  oracle      hand_to_tube = the real hand-to-tube transform at t_d (mean over [t_d - window, t_d])
  oracle_tip  the same real tube tip, the tube axis as the grasp calibration says (plan.tip_only_hand_to_tube)
t_d = end of the last probe_dwell + after_dwell_s (0.5 s into the last retreat, no wall contact); truth after
t_d is not used. Writes cases/<case>-ins-<strategy>.json and .repair.json, runlist-phase2.txt and
c-plan.json (t_d, in-hand tilt and tip error against the calibration, drift t_d -> insert start). Reads only
the layer it is given; refuses sealed / test / dev / sweep / twin paths.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from oracle_tip import TIP_IN_TUBE, Z, tip_only_hand_to_tube, true_hand_to_tube  # same directory

STRATEGIES = ("oracle", "oracle_tip")
REFUSE = ("sealed", "test", "dev", "sweep", "v6pre", "twin")


def decision_time(motion: dict, after_dwell_s: float) -> tuple[float, float]:
    """(t_d, insert_start_s): t_d = end of the last probe_dwell + after_dwell_s; it must come before the
    insertion at C starts and fall in the last probe_retreat."""
    probe = motion["probe"]
    dwells = [s for s in probe["schedule"] if s["phase"] == "probe_dwell"]
    if not dwells:
        raise ValueError("no probe_dwell in the schedule")
    last = max(dwells, key=lambda s: s["end_s"])
    t_d = float(last["end_s"]) + after_dwell_s
    retreat = [s for s in probe["schedule"] if s["phase"] == "probe_retreat" and s["touch"] == last["touch"]
               and s["hole"] == last["hole"]]
    if len(retreat) != 1 or not retreat[0]["start_s"] <= t_d <= retreat[0]["end_s"]:
        raise ValueError(f"t_d {t_d:.3f} s is not inside the last probe_retreat")
    insert_start = float(probe["insert_start_s"])
    if not t_d < insert_start:
        raise ValueError(f"t_d {t_d:.3f} s is not before insert_start_s {insert_start:.3f}")
    return t_d, insert_start


def in_hand_error(true: np.ndarray, nominal: np.ndarray) -> dict:
    """Tilt of the real tube axis against the calibration's (mrad) and the real tip against the calibration's
    tip (mm), both in the hand frame."""
    axis_true, axis_nominal = true[:3, :3] @ Z, nominal[:3, :3] @ Z
    tilt = float(np.arctan2(np.linalg.norm(np.cross(axis_nominal, axis_true)), axis_nominal @ axis_true))
    tip_true = true[:3, :3] @ TIP_IN_TUBE + true[:3, 3]
    tip_nominal = nominal[:3, :3] @ TIP_IN_TUBE + nominal[:3, 3]
    return {"tilt_mrad": tilt * 1e3, "tip_error_mm": float(np.linalg.norm(tip_true - tip_nominal) * 1e3)}


def drift(a: np.ndarray, b: np.ndarray) -> dict:
    """In-hand change from transform a to b: axis tilt (mrad), tip move across / along the axis of a (mm)."""
    axis_a, axis_b = a[:3, :3] @ Z, b[:3, :3] @ Z  # arctan2, not arccos: accurate near zero tilt
    tilt = float(np.arctan2(np.linalg.norm(np.cross(axis_a, axis_b)), axis_a @ axis_b))
    move = (b[:3, :3] @ TIP_IN_TUBE + b[:3, 3]) - (a[:3, :3] @ TIP_IN_TUBE + a[:3, 3])
    along = float(move @ (a[:3, :3] @ Z))
    return {"tilt_mrad": tilt * 1e3, "lateral_mm": float(np.linalg.norm(move - along * (a[:3, :3] @ Z)) * 1e3),
            "axial_mm": along * 1e3}


def plans_for(motion: dict, window_s: float, after_dwell_s: float, calibration: np.ndarray | None = None) -> tuple[dict, dict]:
    t_d, insert_start = decision_time(motion, after_dwell_s)
    nominal = np.asarray(motion["hand_error"]["believed_hand_to_tube"], dtype=float)
    if calibration is not None and not np.allclose(nominal, calibration, rtol=0.0, atol=1e-12):
        # reviewer: the runner's planning grasp must be the nominal grasp file the runner was built with
        raise ValueError("believed_hand_to_tube differs from the nominal grasp file")
    true = true_hand_to_tube(motion, t_d, window_s)
    plans = {"oracle": {"hole_correction_world": "true", "hand_to_tube": true.tolist()},
             "oracle_tip": {"hole_correction_world": "true",
                            "hand_to_tube": tip_only_hand_to_tube(true, nominal).tolist()}}
    for plan in plans.values():
        plan.update({"decision_time_s": t_d, "truth_window_s": window_s})
    at_insert = true_hand_to_tube(motion, insert_start)
    record = {"decision_time_s": t_d, "insert_start_s": insert_start,
              "in_hand_at_td": in_hand_error(true, nominal),
              "drift_td_to_insert_start": drift(true, at_insert)}
    return plans, record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layer", type=Path, required=True)
    parser.add_argument("--nominal-grasp", type=Path, required=True, help="the runner's nominal_grasp.json (hand_to_tube)")
    parser.add_argument("--window-s", type=float, default=0.05)
    parser.add_argument("--after-dwell-s", type=float, default=0.5)
    args = parser.parse_args()
    layer = args.layer.resolve()
    if any(bad in str(layer).lower() for bad in REFUSE):
        raise SystemExit(f"refusing layer path {layer}")
    calibration = np.asarray(json.loads(args.nominal_grasp.read_text())["hand_to_tube"], dtype=float)
    lines, records, problems = [], [], []
    for line in (layer / "runlist.txt").read_text().splitlines():
        if not line.strip():
            continue
        case, stage = line.split()
        run = layer / "runs" / case / "episode"
        if not (run / "outcome.json").exists():
            problems.append({"case": case, "problem": "first-half run has no outcome.json"})
            continue
        motion = json.loads((run / "motion.json").read_text())
        if (motion.get("probe") or {}).get("repair") is not None:
            raise SystemExit(f"{case}: the first-half run already carries a repair plan")
        try:
            plans, record = plans_for(motion, args.window_s, args.after_dwell_s, calibration)
        except ValueError as error:
            problems.append({"case": case, "problem": str(error)})
            continue
        source_case = json.loads((layer / "cases" / f"{case}.json").read_text())
        for strategy in STRATEGIES:
            name = f"{case}-ins-{strategy.replace('_', '-')}"
            plan = {**plans[strategy], "strategy": strategy, "source_run": case}
            (layer / "cases" / f"{name}.json").write_text(json.dumps({**source_case, "case_id": name}, indent=2) + "\n")
            (layer / "cases" / f"{name}.repair.json").write_text(json.dumps(plan, indent=2) + "\n")
            lines.append(f"{name} {stage}")
        records.append({"case": case, **record})
    (layer / "runlist-phase2.txt").write_text("".join(line + "\n" for line in lines))
    (layer / "c-plan.json").write_text(json.dumps({
        "preregistration": "reports/mainline/C摆正对比/预登记-20261213 (9fb83063)", "strategies": list(STRATEGIES),
        "window_s": args.window_s, "after_dwell_s": args.after_dwell_s, "episodes": records,
        "not_planned": problems}, indent=2) + "\n")
    print(json.dumps({"planned": len(records), "cases": len(lines), "not_planned": len(problems)}))


if __name__ == "__main__":
    main()
