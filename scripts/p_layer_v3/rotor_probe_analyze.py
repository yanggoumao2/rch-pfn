"""Read the rotor multi-hole pilot (C2 v4, rotor_probe.py, make_rotor_runner.py).

  python scripts/p_layer_v3/rotor_probe_analyze.py LAYER [--out report.json]

Per run: outcome (task success, held slip, physics gate at C and at the rotor holes A and B), the
hidden rotor motion and every hole's true mouth offset, and per touch: the touched hole, the liner
contact force on that hole and on the others, whether the tube entered that hole, and the effective
tip-to-mouth offset at the dwell (actual tip minus that hole's actual mouth, minus the commanded
offset, in that hole's u/v axes, mm). In-hand state: the tube tip relative to the planning grasp, in
the hand frame (mm), over the last 30 ms before each touch's descent and before the insertion (tube
out of every bore, no contact); the accumulated change from before touch 1 to before the insertion
is the in-hand slip the eight touches and the transfers add (gate < 1 mm).

Leak gate: runs with the same start seed must get the same commands whatever the rotor motion.
Pairs, per touch: the difference of the effective tip-to-mouth offset (geometry) and the RMS
differences of the tracking residual (mrad) and of the total grip force (N) over the touch (descend,
dwell, retreat), then their means over the touches at A and at B:
  prefix     same mouth offset at A, different shift/turn split: A should nearly coincide, B differ;
  reference  different offsets at A: the size of a difference the touches do resolve;
  noise      the same case twice.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from rch_pfn.data.labutopia import HAND, TUBE, physics_sanity, task_outcome_success

TIP = np.array([0.0, 0.0, -0.126, 1.0])
PREFIX = "v4-rprobe-"
PAIRS = {
    "prefix": [("turn-p08", "shift-a-p08"), ("turn-p08", "half-p08"), ("shift-a-p08", "half-p08"),
               ("turn-m08", "shift-a-m08"), ("turn-p08-s1", "shift-a-p08-s1")],
    "reference": [("base", "turn-p08"), ("base", "shift-r08"), ("turn-p08", "turn-m08"), ("shift-a-p08", "shift-a-m08")],
    "noise": [("turn-p08", "turn-p08-again")],
}
SEED_REFERENCE = {1210001: "base", 1210002: "turn-p08-s1"}


def pose(position, wxyz) -> np.ndarray:
    matrix = np.eye(4)
    w, x, y, z = wxyz
    matrix[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    matrix[:3, 3] = position
    return matrix


def mm(values) -> list | None:
    return None if values is None or not len(values) else (np.mean(values, 0) * 1000).round(3).tolist()


def load(run: Path) -> dict | None:
    episode = run / "episode"
    if not (episode / "outcome.json").exists():
        return None
    outcome = json.loads((episode / "outcome.json").read_text())
    if not (episode / "motion.json").exists():
        return {"error": outcome.get("error") or outcome.get("failure_type"), "outcome": outcome}
    motion = json.loads((episode / "motion.json").read_text())
    frames, probe, hand = motion["frames"], motion["probe"], motion.get("hand_error") or {}
    rotor = motion["perturbation"]["rotor"]
    holes = rotor["holes"]
    believed = np.asarray(hand["believed_hand_to_tube"])
    time = np.asarray([f["time"] for f in frames])
    q = np.asarray([f["joint_positions"][:7] for f in frames], float)
    target = np.asarray([f["joint_targets"][:7] for f in frames], float)
    force = np.asarray([np.add(*[((f.get("grasp_contacts") or {}).get(side, {}) or {}).get("force_world_n") or [0., 0., 0.]
                                 for side in ("left", "right")]) for f in frames], float)
    samples = motion["actual_pose_samples_480hz"]
    s_time = np.asarray([s["time_s"] for s in samples])
    per_liner = [((s.get("liner_contact_oracle") or {}).get("per_liner") or {}) for s in samples]
    entered = [{"C": bool((s.get("strict_geometry_sample") or {}).get("entered")),
                **{k: bool(v[0]) for k, v in (s.get("rotor_hole_geometry") or {}).items()}} for s in samples]
    schedule = probe["schedule"]

    def in_hand(i: int) -> np.ndarray:
        f = frames[i]
        tube = pose(f["positions"][TUBE], f["orientations_wxyz"][TUBE])
        hand_world = pose(f["positions"][HAND], f["orientations_wxyz"][HAND])
        return (np.linalg.inv(hand_world) @ tube @ TIP - believed @ TIP)[:3]

    def free_before(t_end: float, span: float = 0.03) -> list | None:
        idx = np.flatnonzero((time >= t_end - span) & (time < t_end))
        return mm([in_hand(i) for i in idx]) if len(idx) else None

    def segment_before(t_end: float) -> list | None:
        """Mean over the whole move that ends at t_end (approach or realign): averages out the swing."""
        start = [s["start_s"] for s in schedule if abs(s["end_s"] - t_end) < 1e-9]
        return free_before(t_end, t_end - start[0]) if start else None

    touches = []
    for k, (uv, hole_name) in enumerate(zip(probe["touches_uv_m"], probe["touch_hole"])):
        hole = holes[hole_name]
        U, V = np.asarray(hole["u_world"]), np.asarray(hole["v_world"])
        mouth = np.asarray(hole["actual_mouth_world_m"])
        spans = [(s["start_s"], s["end_s"]) for s in schedule
                 if s["touch"] == k and s["phase"] in ("probe_descend", "probe_dwell", "probe_retreat")]
        dwell = [(s["start_s"], s["end_s"]) for s in schedule if s["touch"] == k and s["phase"] == "probe_dwell"]
        descend = [s["start_s"] for s in schedule if s["touch"] == k and s["phase"] == "probe_descend"]
        window = np.zeros(len(time), bool)
        for a, b in spans:
            window |= (time >= a) & (time < b)
        hold = np.zeros(len(time), bool)
        for a, b in dwell:
            hold |= (time >= a) & (time < b)
        offset = []
        for i in np.flatnonzero(hold):
            f = frames[i]
            tip = (pose(f["positions"][TUBE], f["orientations_wxyz"][TUBE]) @ TIP)[:3]
            offset.append([(tip - mouth) @ U - uv[0], (tip - mouth) @ V - uv[1]])
        # 480 Hz samples are stamped with the end of their step (t + DT); the window is in command time
        s_window = np.zeros(len(s_time), bool)
        for a, b in spans:
            s_window |= (s_time > a) & (s_time <= b + 1e-9)
        contact = {name: round(max((pl.get(name, [0, 0.0])[1] for pl, w in zip(per_liner, s_window) if w), default=0.0), 3)
                   for name in holes}
        touches.append({"hole": hole_name, "window": window,
                        "tip_to_mouth_uv_mm": mm(offset),
                        "free_in_hand_mm": free_before(descend[0]) if descend else None,
                        "segment_in_hand_mm": segment_before(descend[0]) if descend else None,
                        "liner_force_max_n": contact,
                        "entered": any(e.get(hole_name) for e, w in zip(entered, s_window) if w),
                        "entered_other": any(any(v for n, v in e.items() if n != hole_name) for e, w in zip(entered, s_window) if w)})
    insert_free = free_before(probe["insert_start_s"])
    insert_segment = segment_before(probe["insert_start_s"])
    first_free, first_segment = touches[0]["free_in_hand_mm"], touches[0]["segment_in_hand_mm"]
    b_first = next(t["free_in_hand_mm"] for t in touches if t["hole"] == touches[-1]["hole"])

    def change(a, b):
        return None if a is None or b is None else round(float(np.linalg.norm(np.subtract(b, a))), 3)
    rotor_geometry = outcome.get("rotor_hole_strict_geometry") or {}
    rotor_penetration = {k: (v.get("max_raw_excess_m") or 0.0) * 1000 for k, v in rotor_geometry.items()}
    online = outcome.get("online_monitor_480hz") or {}
    insert_window = (time >= probe["insert_start_s"]) & (time < probe["phase_ends_s"]["insert"])
    # slip during the insertion only (insert and seat, from the first insert sample), as the importer's
    # insert_phase_slip_m: separates it from the slow in-hand creep while probing and transferring
    rows = [s for s in samples if s.get("phase") in ("insert", "seat")]
    insert_slip = None
    if rows:
        rel = [Rotation.from_quat(np.asarray(r["hand_orientation_wxyz"])[[1, 2, 3, 0]]).as_matrix().T
               @ np.subtract(r["tube_position_world_m"], r["hand_position_world_m"]) for r in rows]
        insert_slip = round(float(np.linalg.norm(np.asarray(rel) - rel[0], axis=1).max()) * 1000, 3)
    return {
        "time": time, "target": target, "residual": q - target, "force": force, "touches": touches,
        "insert_window": insert_window, "seed": motion["case"].get("initial_pose_seed"),
        "insert_phase_slip_mm": insert_slip,
        "success": bool(outcome.get("success")), "inserted": task_outcome_success(outcome),
        "failure_reasons": outcome.get("failure_reasons"),
        "held_slip_mm": None if outcome.get("held_relative_slip_m") is None else round(outcome["held_relative_slip_m"] * 1000, 3),
        "gate": physics_sanity(outcome),
        "strict_geometry_C_pass": outcome.get("strict_geometry_pass"),
        "rotor_holes_geometry_safety_pass": outcome.get("rotor_holes_geometry_safety_pass"),
        "rotor_hole_penetration_mm": {k: round(v, 4) for k, v in rotor_penetration.items()},
        "rotor_turn_deg": rotor["turn_deg"], "rotor_shift_mm": [round(x * 1000, 4) for x in rotor["shift_xy_m"]],
        "mouth_offset_uv_mm": {k: [round(x * 1000, 3) for x in h["mouth_offset_uv_m"]] for k, h in holes.items()},
        "axis_change_deg": {k: round(h["axis_change_deg"], 3) for k, h in holes.items()},
        "free_in_hand_first_touch_mm": first_free, "free_in_hand_before_insert_mm": insert_free,
        "in_hand_change_A_mm": change(first_free, b_first), "in_hand_change_total_mm": change(first_free, insert_free),
        "segment_in_hand_first_touch_mm": first_segment, "segment_in_hand_before_insert_mm": insert_segment,
        "segment_change_xyz_mm": None if first_segment is None or insert_segment is None
        else np.round(np.subtract(insert_segment, first_segment), 3).tolist(),
        "max_arm_tracking_error_mrad": None if online.get("max_abs_arm_tracking_error_rad") is None
        else round(online["max_abs_arm_tracking_error_rad"] * 1000, 2),
        "max_joint_speed_rad_s": online.get("max_abs_arm_joint_speed_rad_s"),
        "episode_s": probe["episode_s"], "insert_start_s": probe["insert_start_s"],
    }


def fmt(xs) -> str:
    return " ".join("-" if x is None else f"{x:.3f}" for x in xs)


def same_clock(a: dict, b: dict) -> int | None:
    n = min(len(a["time"]), len(b["time"]))
    return n if np.allclose(a["time"][:n], b["time"][:n]) else None


def window_rms(a: dict, b: dict, mask_a: np.ndarray, mask_b: np.ndarray, key: str, scale: float) -> float | None:
    n = same_clock(a, b)
    if n is None:
        return None
    mask = mask_a[:n] & mask_b[:n]
    if not mask.any():
        return None
    return round(float(np.sqrt(np.mean((a[key][:n][mask] - b[key][:n][mask]) ** 2)) * scale), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("layer", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    loaded = {p.name.removeprefix(PREFIX): load(p) for p in sorted((args.layer / "runs").glob(PREFIX + "*"))}
    missing = [k for k, v in loaded.items() if v is None]
    errors = {k: v["error"] for k, v in loaded.items() if v is not None and "error" in v}
    runs = {k: v for k, v in loaded.items() if v is not None and "error" not in v}
    report: dict = {"missing": missing, "errors": errors, "runs": {}, "pairs": {}, "pair_summary": {}}
    for name, r in runs.items():
        row = {key: r[key] for key in ("success", "inserted", "failure_reasons", "held_slip_mm", "insert_phase_slip_mm", "gate",
                                       "strict_geometry_C_pass",
                                       "rotor_holes_geometry_safety_pass", "rotor_hole_penetration_mm", "rotor_turn_deg",
                                       "rotor_shift_mm", "mouth_offset_uv_mm", "axis_change_deg", "free_in_hand_first_touch_mm",
                                       "free_in_hand_before_insert_mm", "in_hand_change_A_mm", "in_hand_change_total_mm",
                                       "segment_in_hand_first_touch_mm", "segment_in_hand_before_insert_mm", "segment_change_xyz_mm",
                                       "max_arm_tracking_error_mrad", "max_joint_speed_rad_s", "episode_s", "insert_start_s")}
        row["touches"] = [{k: v for k, v in t.items() if k != "window"} for t in r["touches"]]
        reference = runs.get(SEED_REFERENCE.get(r["seed"], ""))
        if reference is not None and reference is not r:
            n = same_clock(r, reference)
            row["commanded_vs_seed_reference_max_mrad"] = None if n is None else round(
                float(np.abs(r["target"][:n] - reference["target"][:n]).max() * 1000), 6)
        report["runs"][name] = row
        print(name, json.dumps({k: v for k, v in row.items() if k != "touches"}))
        for k, t in enumerate(row["touches"]):
            print(f"   touch {k + 1} at {t['hole']}: tip-to-mouth {t['tip_to_mouth_uv_mm']} mm, liner force max {t['liner_force_max_n']} N, "
                  f"entered {t['entered']} (other hole {t['entered_other']}), in hand last 30 ms {t['free_in_hand_mm']} "
                  f"move mean {t['segment_in_hand_mm']} mm")
    for kind, pairs in PAIRS.items():
        for a, b in pairs:
            if a not in runs or b not in runs:
                continue
            A, B = runs[a], runs[b]
            entry = {"geometry_mm": [], "residual_mrad": [], "grip_force_n": []}
            for k in range(min(len(A["touches"]), len(B["touches"]))):
                ga, gb = A["touches"][k]["tip_to_mouth_uv_mm"], B["touches"][k]["tip_to_mouth_uv_mm"]
                entry["geometry_mm"].append(None if ga is None or gb is None else round(float(np.linalg.norm(np.subtract(ga, gb))), 3))
                wa, wb = A["touches"][k]["window"], B["touches"][k]["window"]
                entry["residual_mrad"].append(window_rms(A, B, wa, wb, "residual", 1000))
                entry["grip_force_n"].append(window_rms(A, B, wa, wb, "force", 1))
            entry["insert_residual_mrad"] = window_rms(A, B, A["insert_window"], B["insert_window"], "residual", 1000)
            holes = [t["hole"] for t in A["touches"]]
            summary = {}
            for hole in dict.fromkeys(holes):
                idx = [k for k, h in enumerate(holes) if h == hole]
                for key in ("geometry_mm", "residual_mrad", "grip_force_n"):
                    vals = [entry[key][k] for k in idx if entry[key][k] is not None]
                    summary[f"{hole}_{key}"] = round(float(np.mean(vals)), 4) if vals else None
            summary["insert_residual_mrad"] = entry["insert_residual_mrad"]
            report["pairs"][f"{kind}:{a}|{b}"] = entry
            report["pair_summary"][f"{kind}:{a}|{b}"] = summary
            print(f"{kind:9s} {a:15s} {b:15s} geometry mm [{fmt(entry['geometry_mm'])}]\n"
                  f"{'':41s} residual mrad [{fmt(entry['residual_mrad'])}]  insert {entry['insert_residual_mrad']}\n"
                  f"{'':41s} grip force N [{fmt(entry['grip_force_n'])}]\n{'':41s} means {summary}")
    if missing:
        print("runs without outcome:", missing)
    if errors:
        print("runs with an execution error:", errors)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
