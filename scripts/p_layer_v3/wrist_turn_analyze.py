"""Read the wrist-turn probe (wrist_turn_probe.py): does turning the hand separate a hole offset
from an in-hand shift that the touches of one orientation cannot tell apart?

  python scripts/p_layer_v3/wrist_turn_analyze.py LAYER [--out report.json]

Per run: outcome (task success, held slip, physics gate), how much of the spawn shift survived the
grip (hand_error), and per touch the realized geometry at the dwell: the in-hand tip error (actual
tube tip minus the tip the controller believes, from the hand pose and the planning grasp) and the
effective tip-to-hole offset (actual tip minus actual hole mouth, minus the touch's commanded
offset), both in the hole u/v frame, mm. Leak gate: runs with the same start seed must get the same
commands whatever the hole and the shift. For pairs of runs, per touch, the difference of the
effective tip-to-hole offset (geometry) and the RMS difference of the tracking residual (mrad) and
of the total grip force (N) over the touch (descend, dwell, retreat):
  twins      same effective offset before the turn by design: touches 1-4 should coincide,
             touches 5-8 should differ;
  reference  different hole, no shift: the size of a difference the touches do resolve;
  noise      the same case twice.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from rch_pfn.data.labutopia import HAND, TUBE, _hole_frames, physics_sanity, task_outcome_success

TIP = np.array([0.0, 0.0, -0.126, 1.0])
PAIRS = {
    "twins": [("hx10-s00", "h00-sx10m"), ("hx10-s00", "hx5-sx5m"), ("h00-sx10m", "hx5-sx5m"),
              ("hx10-s00-s1", "h00-sx10m-s1")],
    "reference": [("h00-s00", "hx10-s00"), ("hx10-s00", "hp10-s00"), ("h00-s00", "h00-sx10m")],
    "noise": [("hx10-s00", "hx10-s00-again")],
}


def pose(position, wxyz) -> np.ndarray:
    matrix = np.eye(4)
    w, x, y, z = wxyz
    matrix[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    matrix[:3, 3] = position
    return matrix


def load(run: Path) -> dict | None:
    episode = run / "episode"
    if not (episode / "outcome.json").exists():
        return None
    motion = json.loads((episode / "motion.json").read_text())
    outcome = json.loads((episode / "outcome.json").read_text())
    frames, probe, hand = motion["frames"], motion["probe"], motion.get("hand_error") or {}
    hole = _hole_frames(motion)
    U, V = hole["axes"][:, 0], hole["axes"][:, 1]
    mouth = np.asarray(hole["actual_mouth"])
    believed = np.asarray(hand["believed_hand_to_tube"])
    time = np.asarray([f["time"] for f in frames])
    q = np.asarray([f["joint_positions"][:7] for f in frames], float)
    target = np.asarray([f["applied_targets"][:7] for f in frames], float)
    force = np.asarray([np.add(*[((f.get("grasp_contacts") or {}).get(side, {}) or {}).get("force_world_n") or [0., 0., 0.]
                                 for side in ("left", "right")]) for f in frames], float)
    touches = probe["touches_uv_m"]
    wrist = probe.get("touch_wrist_deg") or [0.0] * len(touches)
    per_touch = []
    for k in range(len(touches)):
        spans = [(s["start_s"], s["end_s"]) for s in probe["schedule"]
                 if s["touch"] == k and s["phase"] in ("probe_descend", "probe_dwell", "probe_retreat")]
        dwell = [(s["start_s"], s["end_s"]) for s in probe["schedule"] if s["touch"] == k and s["phase"] == "probe_dwell"]
        window = np.zeros(len(time), bool)
        for a, b in spans:
            window |= (time >= a) & (time < b)
        hold = np.zeros(len(time), bool)
        for a, b in dwell:
            hold |= (time >= a) & (time < b)
        tip_error, in_hand, offset = [], [], []
        for i in np.flatnonzero(hold):
            f = frames[i]
            tube = pose(f["positions"][TUBE], f["orientations_wxyz"][TUBE])
            hand_world = pose(f["positions"][HAND], f["orientations_wxyz"][HAND])
            actual_tip, believed_tip = (tube @ TIP)[:3], (hand_world @ believed @ TIP)[:3]
            tip_error.append([(actual_tip - believed_tip) @ U, (actual_tip - believed_tip) @ V])
            in_hand.append((np.linalg.inv(hand_world) @ tube @ TIP - believed @ TIP)[:3])
            offset.append([(actual_tip - mouth) @ U - touches[k][0], (actual_tip - mouth) @ V - touches[k][1]])
        # free in-hand error: the last 30 ms before the descent of this touch (tube above the mouth,
        # no contact), so contact deflection does not enter
        before = [s["end_s"] for s in probe["schedule"]
                  if s["touch"] == k and s["phase"] in ("approach", "probe_realign")]
        free_hand, free_uv = [], []
        if before:
            for i in np.flatnonzero((time >= before[-1] - 0.03) & (time < before[-1])):
                f = frames[i]
                tube = pose(f["positions"][TUBE], f["orientations_wxyz"][TUBE])
                hand_world = pose(f["positions"][HAND], f["orientations_wxyz"][HAND])
                e = (tube @ TIP)[:3] - (hand_world @ believed @ TIP)[:3]
                free_uv.append([e @ U, e @ V])
                free_hand.append((np.linalg.inv(hand_world) @ tube @ TIP - believed @ TIP)[:3])
        mean_mm = lambda xs: (np.mean(xs, 0) * 1000).round(3).tolist() if xs else None
        per_touch.append({"wrist_deg": wrist[k], "window": window, "tip_error_uv_mm": mean_mm(tip_error),
                          "tip_in_hand_mm": mean_mm(in_hand), "tip_to_hole_uv_mm": mean_mm(offset),
                          "free_tip_error_uv_mm": mean_mm(free_uv), "free_tip_in_hand_mm": mean_mm(free_hand)})
    return {"time": time, "target": target, "residual": q - target, "force": force, "touches": per_touch,
            "success": bool(outcome.get("success")), "inserted": task_outcome_success(outcome),
            "held_slip_mm": None if outcome.get("held_relative_slip_m") is None else round(outcome["held_relative_slip_m"] * 1000, 3),
            "gate": physics_sanity(outcome),
            "shift_mm": hand.get("hand_shift_m") and [x * 1000 for x in hand["hand_shift_m"]],
            "spawn_shift_uv_mm": hand.get("spawn_shift_uv_m") and [round(x * 1000, 3) for x in hand["spawn_shift_uv_m"]],
            "grip_tip_error_uv_mm": hand.get("tip_error_uv_m") and [round(x * 1000, 3) for x in hand["tip_error_uv_m"]],
            "tube_x_uv": hand.get("tube_x_uv"),
            "hole_uv_mm": [round(x * 1000, 3) for x in motion["case"]["translation_uv_m"]],
            "max_joint_speed_rad_s": float(np.abs(np.asarray([f["joint_velocities"][:7] for f in frames])).max())}


def same_clock(a: dict, b: dict) -> int | None:
    n = min(len(a["time"]), len(b["time"]))
    return n if np.allclose(a["time"][:n], b["time"][:n]) else None


def window_rms(a: dict, b: dict, k: int, key: str, scale: float) -> float | None:
    n = same_clock(a, b)
    if n is None:
        return None
    mask = a["touches"][k]["window"][:n] & b["touches"][k]["window"][:n]
    if not mask.any():
        return None
    return round(float(np.sqrt(np.mean((a[key][:n][mask] - b[key][:n][mask]) ** 2)) * scale), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("layer", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    runs = {p.name.removeprefix("v3-wprobe-"): load(p) for p in sorted((args.layer / "runs").glob("v3-wprobe-*"))}
    missing = [k for k, v in runs.items() if v is None]
    runs = {k: v for k, v in runs.items() if v is not None}
    report: dict = {"missing": missing, "runs": {}, "pairs": {}}
    references = {0: runs.get("h00-s00"), 1: runs.get("hx10-s00-s1")}
    for name, r in runs.items():
        row = {key: r[key] for key in ("success", "inserted", "held_slip_mm", "gate", "hole_uv_mm", "shift_mm", "spawn_shift_uv_mm",
                                       "grip_tip_error_uv_mm", "tube_x_uv", "max_joint_speed_rad_s")}
        row["touch_tip_error_uv_mm"] = [t["tip_error_uv_mm"] for t in r["touches"]]
        row["touch_tip_in_hand_mm"] = [t["tip_in_hand_mm"] for t in r["touches"]]
        row["touch_tip_to_hole_uv_mm"] = [t["tip_to_hole_uv_mm"] for t in r["touches"]]
        row["touch_free_tip_error_uv_mm"] = [t["free_tip_error_uv_mm"] for t in r["touches"]]
        row["touch_free_tip_in_hand_mm"] = [t["free_tip_in_hand_mm"] for t in r["touches"]]
        reference = references[1 if name.endswith("-s1") else 0]
        if reference is not None and reference is not r:
            n = same_clock(r, reference)
            row["commanded_vs_reference_max_mrad"] = None if n is None else round(
                float(np.abs(r["target"][:n] - reference["target"][:n]).max() * 1000), 4)
        report["runs"][name] = row
        print(name, json.dumps({k: v for k, v in row.items() if not k.startswith("touch_")}))
        print("   tip error per touch (world u/v)", row["touch_tip_error_uv_mm"])
        print("   tip error per touch (hand x/y/z)", row["touch_tip_in_hand_mm"])
        print("   free tip error before each touch (world u/v)", row["touch_free_tip_error_uv_mm"])
        print("   free tip error before each touch (hand x/y/z)", row["touch_free_tip_in_hand_mm"])
        print("   tip-to-hole per touch", row["touch_tip_to_hole_uv_mm"])
    for kind, pairs in PAIRS.items():
        for a, b in pairs:
            if a not in runs or b not in runs:
                continue
            A, B = runs[a], runs[b]
            entry = {"geometry_mm": [], "residual_mrad": [], "grip_force_n": []}
            for k in range(min(len(A["touches"]), len(B["touches"]))):
                ga, gb = A["touches"][k]["tip_to_hole_uv_mm"], B["touches"][k]["tip_to_hole_uv_mm"]
                entry["geometry_mm"].append(None if ga is None or gb is None else round(float(np.linalg.norm(np.subtract(ga, gb))), 3))
                entry["residual_mrad"].append(window_rms(A, B, k, "residual", 1000))
                entry["grip_force_n"].append(window_rms(A, B, k, "force", 1))
            report["pairs"][f"{kind}:{a}|{b}"] = entry
            fmt = lambda xs: " ".join("-" if x is None else f"{x:.3f}" for x in xs)
            print(f"{kind:9s} {a:14s} {b:14s} geometry mm [{fmt(entry['geometry_mm'])}]\n"
                  f"{'':40s} residual mrad [{fmt(entry['residual_mrad'])}]\n{'':40s} grip force N [{fmt(entry['grip_force_n'])}]")
    if missing:
        print("runs without outcome:", missing)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
