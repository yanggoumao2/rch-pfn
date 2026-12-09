"""Read the hidden-grasp-error probe (hand_error_probe.py): can the history tell a hole offset
from an in-hand tilt with the same tip-to-hole offset?

  python scripts/p_layer_v3/hand_error_analyze.py LAYER [--out report.json]

For every run: outcome (task success, held slip, physics gate), the commanded joint targets
against the untilted run (they should coincide: the controller does not know the tilt), and how
much of the spawn tilt survived the grip (believed vs measured tube tip in the hand frame; with
the nominal-grasp runner the tip error at the insertion pose, tip_error_uv_mm). Leak gate: runs
with the same start seed must get the same commands (max difference ~0) whatever the hole and grasp.
Pair differences are also given per touch and per half of the insertion, for the tracking
residual and for the total grip contact force (the sim_force channel).
For pairs of runs, the RMS difference of the arm's tracking residual (joint position minus
target, the signal the round-5 models read, in mrad) over the touches and over the insertion:
  confounded  same tip-to-hole offset, different hole: small over the touches is expected; the
              redesign needs them to differ clearly over the insertion;
  reference   tip-to-hole offsets 0.3 mm apart, no tilt: the size of a difference the touches do resolve;
  noise       the same case twice, and the same pair with another start seed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rch_pfn.data.labutopia import physics_sanity, task_outcome_success

TOUCH = {"approach", "probe_realign", "probe_descend", "probe_dwell", "probe_retreat"}
PAIRS = {
    "confounded": [("hu6-t00", "h00-tu6m"), ("hu6-t00", "hu3-tu3m"), ("h00-tu6m", "hu3-tu3m"),
                   ("hu10-t00", "h00-tu10m"), ("hu3-t00", "h00-tu3m"), ("hv6-t00", "h00-tv6m")],
    "reference": [("hu6-t00", "hu3-t00"), ("h00-t00", "hu3-t00"), ("h00-tu6m", "h00-tu3m")],
    "noise": [("hu6-t00", "hu6-t00-again"), ("hu6-t00-s1", "h00-tu6m-s1")],
}


def load(run: Path) -> dict | None:
    episode = run / "episode"
    if not (episode / "motion.json").exists():
        return None
    motion = json.loads((episode / "motion.json").read_text())
    outcome = json.loads((episode / "outcome.json").read_text()) if (episode / "outcome.json").exists() else {}
    frames = motion["frames"]
    phase = np.asarray([str(f.get("phase", "")) for f in frames])
    q = np.asarray([f["joint_positions"][:7] for f in frames], float)
    target = np.asarray([f["applied_targets"][:7] for f in frames], float)
    hand = motion.get("hand_error") or {}
    survived = None
    if hand.get("measured_hand_to_tube"):
        tip = np.array([0., 0., -.126, 1.])
        measured = np.asarray(hand["measured_hand_to_tube"]) @ tip
        believed = np.asarray(hand["believed_hand_to_tube"]) @ tip
        survived = float(np.linalg.norm((measured - believed)[:3]) * 1000)
    force = np.asarray([np.add(*[(f.get("grasp_contacts") or {}).get(side, {}).get("force_world_n") or [0., 0., 0.]
                                 for side in ("left", "right")]) for f in frames], float)
    return {"phase": phase, "time": np.asarray([f["time"] for f in frames]), "target": target,
            "residual": q - target, "force": force, "window": windows(phase, np.asarray([f["time"] for f in frames])),
            "success": task_outcome_success(outcome),
            "held_slip_mm": None if outcome.get("held_relative_slip_m") is None else outcome["held_relative_slip_m"] * 1000,
            "gate": physics_sanity(outcome), "tip_shift_in_hand_mm": survived,
            "planning_grasp": hand.get("planning_grasp", "measured_without_spawn_tilt" if hand else None),
            "tip_error_uv_mm": None if hand.get("tip_error_uv_m") is None else [x * 1000 for x in hand["tip_error_uv_m"]],
            "axis_tilt_deg": hand.get("axis_tilt_deg"),
            "spawn_tip_offset_uv_mm": [x * 1000 for x in hand.get("spawn_tip_offset_uv_m", [0, 0])]}


def windows(phase: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Per-frame window name: touch1..touchK (realign through retreat of each scripted touch),
    insert_early / insert_late (the two halves of the insert phase by time), else ''."""
    out = np.full(len(phase), "", dtype=object)
    touch = 0
    for i, name in enumerate(phase):
        if name == "probe_realign" and (i == 0 or phase[i - 1] != "probe_realign"):
            touch += 1
        if name in TOUCH and name != "approach" and touch:
            out[i] = f"touch{touch}"
    insert = np.flatnonzero(phase == "insert")
    if insert.size:
        middle = (time[insert[0]] + time[insert[-1]]) / 2
        out[insert] = np.where(time[insert] <= middle, "insert_early", "insert_late")
    return out


def rms(a: dict, b: dict, phases: set[str], key: str, scale: float = 1000, by: str = "phase") -> float | None:
    n = min(len(a["time"]), len(b["time"]))
    if not np.allclose(a["time"][:n], b["time"][:n]):
        return None
    mask = np.isin(a[by][:n], list(phases)) & np.isin(b[by][:n], list(phases))
    if not mask.any():
        return None
    return float(np.sqrt(np.mean((a[key][:n][mask] - b[key][:n][mask]) ** 2)) * scale)


def max_abs(a: dict, b: dict, key: str) -> float | None:
    """Largest difference of ``key`` over the whole run, x1000 (mrad for joint targets)."""
    n = min(len(a["time"]), len(b["time"]))
    if not np.allclose(a["time"][:n], b["time"][:n]):
        return None
    return float(np.abs(a[key][:n] - b[key][:n]).max() * 1000)


WINDOWS = ["touch1", "touch2", "touch3", "touch4", "insert_early", "insert_late"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("layer", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    runs = {p.name.removeprefix("v3-hprobe-"): load(p) for p in sorted((args.layer / "runs").glob("v3-hprobe-*"))}
    runs = {k: v for k, v in runs.items() if v is not None}
    base = runs.get("h00-t00")
    report: dict = {"runs": {}, "pairs": {}}
    base_s1 = runs.get("hu6-t00-s1")
    for name, r in runs.items():
        row = {key: r[key] for key in ("success", "held_slip_mm", "gate", "planning_grasp", "tip_error_uv_mm",
                                       "axis_tilt_deg", "tip_shift_in_hand_mm", "spawn_tip_offset_uv_mm")}
        reference = base_s1 if name.endswith("-s1") else base
        if reference is not None and reference is not r:
            # the leak gate: same start seed, so the commands must coincide whatever the hole and grasp
            row["commanded_vs_reference_rms_mrad"] = rms(r, reference, TOUCH | {"insert"}, "target")
            row["commanded_vs_reference_max_mrad"] = max_abs(r, reference, "target")
        report["runs"][name] = row
        print(name, json.dumps(row))
    for kind, pairs in PAIRS.items():
        for a, b in pairs:
            if a in runs and b in runs:
                entry = {"touches_mrad": rms(runs[a], runs[b], TOUCH, "residual"),
                         "insert_mrad": rms(runs[a], runs[b], {"insert"}, "residual"),
                         "residual_mrad": {w: rms(runs[a], runs[b], {w}, "residual", by="window") for w in WINDOWS},
                         "grip_force_n": {w: rms(runs[a], runs[b], {w}, "force", scale=1, by="window") for w in WINDOWS}}
                report["pairs"][f"{kind}:{a}|{b}"] = entry
                fmt = lambda d: " ".join("-" if d[w] is None else f"{d[w]:.3f}" for w in WINDOWS)
                print(f"{kind:10s} {a:14s} {b:14s} residual[t1..t4,ins_e,ins_l] {fmt(entry['residual_mrad'])} | "
                      f"force N {fmt(entry['grip_force_n'])}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
