# Usage: python scripts/fork_repair/detail.py LAYER  (from the repo root; read-only)
"""E5 per-case detail (read-only): outcomes per strategy, and for model strategies the error of the
hole frame and hand-tube transform they used, against the truth (actual geometry / oracle plan)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, "src")
from rch_pfn.data.labutopia import _hole_frames, BASE

E = Path(sys.argv[1])
episodes = {}
for plan in sorted(E.glob("plan*.json")):
    for r in json.loads(plan.read_text())["episodes"]:
        episodes[r["case"]] = r
names = [l.split()[0] for l in (E / "runlist.txt").read_text().splitlines() if l.strip()]


def outcome(name):
    found = sorted((E / "runs" / name).glob("**/outcome.json"))
    return json.loads(found[0].read_text()) if found else None


def motion(name):
    found = sorted((E / "runs" / name).glob("**/motion.json"))
    return json.loads(found[0].read_text()) if found else None


def quat(wxyz):
    w, x, y, z = wxyz
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def angle(R):
    return float(np.degrees(Rotation.from_matrix(R).magnitude()))


out = {}
for name in names:
    case, strategy = name.split("-fork-")
    rec = out.setdefault(case, {k: episodes[case][k] for k in ("role", "split", "slip_at_fork_m", "fork_time_s")})
    o = outcome(name)
    cell = {"success": None if o is None else bool(o.get("success")),
            "failure_reasons": None if o is None else o.get("failure_reasons"),
            "held_relative_slip_m": None if o is None else o.get("held_relative_slip_m")}
    repair = json.loads((E / "cases" / f"{name}.repair.json").read_text())
    m = motion(name)
    if m is not None:
        hole = _hole_frames(m)
        base = quat(m["frames"][0]["orientations_wxyz"][BASE])
        axes = hole["axes"]
        true_off = axes.T @ (hole["actual_mouth"] - hole["nominal_mouth"])
        rec["true_hole_uv_mm"] = (true_off[:2] * 1000).round(3).tolist()
        rec["true_tilt_deg"] = round(angle(hole["tilt"]), 3)
        hyp = repair.get("hypothesis_record_frame")
        if hyp:
            h = np.asarray(hyp["hole"])
            pred_off = axes.T @ (base @ h[:3])
            pred_tilt = base @ Rotation.from_rotvec(h[3:]).as_matrix() @ base.T
            cell["pred_hole_uv_mm"] = (pred_off[:2] * 1000).round(3).tolist()
            cell["hole_uv_err_mm"] = round(float(np.linalg.norm((pred_off - true_off)[:2]) * 1000), 3)
            cell["hole_down_err_mm"] = round(float((pred_off - true_off)[2] * 1000), 3)
            cell["tilt_err_deg"] = round(angle(hole["tilt"].T @ pred_tilt), 3)
            cell["pred_tilt_deg"] = round(angle(pred_tilt), 3)
            cell["_hand_to_tube"] = repair["hand_to_tube"]
    if strategy == "oracle":
        rec["_oracle_h2t"] = repair["hand_to_tube"]
    rec[strategy] = cell

for case, rec in out.items():
    truth = rec.pop("_oracle_h2t", None)
    for strategy in ("full", "last"):
        cell = rec.get(strategy, {})
        h2t = cell.pop("_hand_to_tube", None)
        if truth is not None and h2t is not None:
            T, P = np.asarray(truth), np.asarray(h2t)
            cell["hand_tube_pos_err_mm"] = round(float(np.linalg.norm(T[:3, 3] - P[:3, 3]) * 1000), 3)
            cell["hand_tube_rot_err_deg"] = round(angle(T[:3, :3].T @ P[:3, :3]), 3)
print(json.dumps(out, indent=1))
