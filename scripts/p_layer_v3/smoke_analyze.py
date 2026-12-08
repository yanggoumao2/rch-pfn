"""Per-touch response of a P-layer v3 (probing) run directory.

  python scripts/p_layer_v3/smoke_analyze.py LAYER [--out report.json]

For every finished run under LAYER/runs, reads motion.json (probe schedule, true hole offset)
and supervision.jsonl (state truth at 480 Hz) and reports for each scripted touch:
  rel_uv_mm        true hole offset minus the touch offset (what the touch can sense)
  force_uv_n       liner contact force on the tube, mean over the dwell, in the nominal u/v frame
  tube_defl_uv_mm  lateral tube displacement from the clear pose before the descent to the dwell
  hand_defl_uv_mm  the same for the hand (arm compliance; deployable channel sees this through joints)
  contact_at_clear whether any liner contact remains when the tube is back at clear height
and per run: success, slip, outcome checks. Read-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def frame(motion: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    station = motion["nominal_geometry"]
    down = np.asarray(station.get("insertion_axis_world") or station.get("down_world"), dtype=float)
    down /= np.linalg.norm(down)
    u = np.cross(down, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(down, u)
    return down, u, v / np.linalg.norm(v)


def analyse(run: Path) -> dict | None:
    episode = run / "episode"
    if not (episode / "outcome.json").exists():
        return None
    motion = json.loads((episode / "motion.json").read_text())
    outcome = json.loads((episode / "outcome.json").read_text())
    probe = motion.get("probe")
    if probe is None:
        return None
    down, u, v = frame(motion)
    uv = np.stack([u, v])
    hole = np.asarray(motion["case"]["translation_uv_m"]) * 1000
    rows = []
    with (episode / "supervision.jsonl").open() as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("record_type") != "state_truth":
                continue
            t = r["truth"]
            rows.append((r["time_s"], r["phase"], np.asarray(t["tube_position_world_m"]),
                         np.asarray(t["hand_position_world_m"]),
                         np.asarray(t["liner_contact_oracle"]["force_world_n"], dtype=float),
                         t["liner_contact_oracle"]["contact_count"]))
    times = np.array([r[0] for r in rows])

    def at(time_s: float) -> int:
        return int(np.clip(np.searchsorted(times, time_s), 0, len(rows) - 1))

    touches = []
    schedule = probe["schedule"]
    for k, touch_uv in enumerate(probe["touches_uv_m"]):
        seg = {s["phase"]: s for s in schedule if s["touch"] == k and s["phase"] in
               ("probe_descend", "probe_dwell", "probe_retreat")}
        i0 = at(seg["probe_descend"]["start_s"])
        dwell = range(at(seg["probe_dwell"]["start_s"]), at(seg["probe_dwell"]["end_s"]))
        i_clear = at(seg["probe_retreat"]["end_s"]) - 1
        force = np.mean([rows[i][4] for i in dwell], axis=0)
        tube = np.mean([rows[i][2] for i in dwell], axis=0) - rows[i0][2]
        hand = np.mean([rows[i][3] for i in dwell], axis=0) - rows[i0][3]
        touches.append({
            "touch_uv_mm": (np.asarray(touch_uv) * 1000).round(3).tolist(),
            "rel_uv_mm": (hole - np.asarray(touch_uv) * 1000).round(3).tolist(),
            "force_uv_n": (uv @ force).round(3).tolist(),
            "force_axial_n": round(float(force @ down), 3),
            "tube_defl_uv_mm": (uv @ tube * 1000).round(4).tolist(),
            "hand_defl_uv_mm": (uv @ hand * 1000).round(4).tolist(),
            "dwell_contact_fraction": round(float(np.mean([rows[i][5] > 0 for i in dwell])), 3),
            "contact_at_clear": bool(rows[i_clear][5] > 0),
        })
    result = outcome.get("result", outcome)
    checks = result.get("legacy_task_checks", {})
    return {"case": run.name, "family": motion["case"].get("family"),
            "friction_static": motion["case"].get("friction_static"),
            "hole_uv_mm": hole.round(3).tolist(), "success": result.get("success"),
            "failed_checks": [k for k, ok in checks.items() if not ok],
            "episode_s": probe["episode_s"], "touches": touches}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("layer", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    reports = [r for run in sorted((args.layer / "runs").iterdir()) if (r := analyse(run))]
    for r in reports:
        print(f"{r['case']} hole {r['hole_uv_mm']} mu {r['friction_static']} success {r['success']} "
              f"failed {r['failed_checks']}")
        for t in r["touches"]:
            print(f"   touch {t['touch_uv_mm']} rel {t['rel_uv_mm']} F_uv {t['force_uv_n']} "
                  f"F_ax {t['force_axial_n']} tube {t['tube_defl_uv_mm']} hand {t['hand_defl_uv_mm']} "
                  f"contact {t['dwell_contact_fraction']} at_clear {t['contact_at_clear']}")
    if args.out:
        args.out.write_text(json.dumps(reports, indent=1))


if __name__ == "__main__":
    main()
