"""Cases of the rotor multi-hole feasibility pilot (C2 v4, reports/mainline/C2rotor/设计.md).

  python scripts/p_layer_v3/rotor_probe.py --groups data/system-groups-v3-20261207 --group G --output DIR

Runs with make_rotor_runner.py (touch hole A = -45 deg, then B = +45 deg, insert at C = the existing
hole). The hidden state is a rigid motion of the rotor: a turn theta about its axis and a horizontal
shift t; hole k's mouth moves by t plus the turn along k's tangent. Design (12 runs, one group,
friction scale 1, no station tilt):
  base        no motion;
  pure        a turn of +-0.8 deg (every mouth moves ~1.0 mm along its own tangent), a shift of
              0.8 mm along C's radial direction;
  prefix      same mouth offset at A from different splits of t and theta: turn +0.8 deg, the shift
              that moves A's mouth by the same vector, and half of each (and the mirror pair with
              -0.8 deg). The four touches at A meet the same mouth, so their signals should nearly
              coincide (only A's axis direction differs, by up to 0.47 deg); at B the mouths differ by
              about 1.4 mm, so the touches there should tell them apart;
  general     a mixed motion and one near the 1.5 mm limit at every hole;
  repeats     a run again (simulator determinism) and a prefix pair with another start seed.
Bounds as in the design: |t| <= 1 mm, |theta| <= 1 deg, every hole's mouth offset <= 1.5 mm.
Writes cases/<id>.json, runlist.txt and probe.json (the design, with each hole's offset) into DIR.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from make_rotor_runner import (  # same directory
    DEFAULT_HOLES,
    NOMINAL_DOWN,
    NOMINAL_MOUTH,
    ROTOR_CENTRE_XY,
)
from make_system_groups_v3 import runner_case  # scripts/ on sys.path

SEEDS = (1210001, 1210002)
# (name, shift spec, turn deg, seed index). A shift spec is a list of (direction, mm) with directions
# e<hole> (tangent, counter-clockwise seen from above) or r<hole> (radial, away from the axis), or
# ("matchA", turn): the shift that gives hole A the mouth offset of a pure turn by that many degrees.
DESIGN = [
    ("base", [], 0.0, 0),
    ("turn-p08", [], 0.8, 0),
    ("shift-a-p08", ("matchA", 0.8), 0.0, 0),
    ("half-p08", ("matchA", 0.8), 0.4, 0),
    ("turn-m08", [], -0.8, 0),
    ("shift-a-m08", ("matchA", -0.8), 0.0, 0),
    ("turn-p08-again", [], 0.8, 0),
    ("turn-p08-s1", [], 0.8, 1),
    ("shift-a-p08-s1", ("matchA", 0.8), 0.0, 1),
    ("shift-r08", [("rC", 0.8)], 0.0, 0),
    ("mixed", [("eB", 0.3), ("rC", -0.4)], -0.5, 0),
    ("big", [("rC", 0.25)], 1.0, 0),
]
LIMITS = {"shift_mm": 1.0, "turn_deg": 1.0, "offset_mm": 1.5}


def rotor_geometry() -> dict:
    centre = np.r_[ROTOR_CENTRE_XY, 0.0]
    mouth, down = np.asarray(NOMINAL_MOUTH), np.asarray(NOMINAL_DOWN) / np.linalg.norm(NOMINAL_DOWN)
    u = np.cross(down, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(down, u)
    holes = {}
    for name, deg in {"C": 0.0, **DEFAULT_HOLES}.items():
        rot = turn_matrix(deg)
        m = centre + rot @ (mouth - centre)
        radial = (m - centre) * [1, 1, 0]
        radial /= np.linalg.norm(radial)
        holes[name] = {"deg": deg, "mouth": m, "u": rot @ u, "v": rot @ v, "r": radial,
                       "e": np.cross([0.0, 0.0, 1.0], radial)}
    return {"centre": centre, "holes": holes}


def turn_matrix(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def mouth_offset(geo: dict, hole: str, shift: np.ndarray, turn_deg: float) -> np.ndarray:
    m = geo["holes"][hole]["mouth"]
    return geo["centre"] + turn_matrix(turn_deg) @ (m - geo["centre"]) + shift - m


def shift_of(geo: dict, spec, turn_deg: float) -> np.ndarray:
    if isinstance(spec, tuple) and spec[0] == "matchA":
        return mouth_offset(geo, "A", np.zeros(3), spec[1]) - mouth_offset(geo, "A", np.zeros(3), turn_deg)
    shift = np.zeros(3)
    for direction, mm in spec:
        shift += geo["holes"][direction[1]][direction[0]] * mm / 1000
    return shift


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    groups = {g["system_group_id"]: g for g in json.loads((args.groups / "system_groups.json").read_text())["groups"]}
    group = groups[args.group]
    geo = rotor_geometry()
    (args.output / "cases").mkdir(parents=True)
    runlist, design = [], []
    for name, spec, turn_deg, seed in DESIGN:
        shift = shift_of(geo, spec, turn_deg)
        offsets = {k: mouth_offset(geo, k, shift, turn_deg) for k in geo["holes"]}
        if (np.linalg.norm(shift) * 1000 > LIMITS["shift_mm"] + 1e-9 or abs(turn_deg) > LIMITS["turn_deg"] or
                any(np.linalg.norm(o) * 1000 > LIMITS["offset_mm"] for o in offsets.values())):
            raise SystemExit(f"{name} is outside the design bounds")
        ep = {"episode_id": f"v4-rprobe-{name}", "layer": "rotor_probe", "initial_pose_seed": SEEDS[seed],
              "latent": {"lateral_mm": 0.0, "lateral_dir_rad": 0.0, "tilt_deg": 0.0, "tilt_dir_rad": 0.0,
                         "friction_scale": 1.0}}
        case = runner_case(ep, group["params"])
        case["rotor_shift_xy_m"] = [round(float(shift[0]), 9), round(float(shift[1]), 9)]
        case["rotor_turn_deg"] = turn_deg
        (args.output / "cases" / f"{case['case_id']}.json").write_text(json.dumps(case, indent=2) + "\n")
        runlist.append(f"{case['case_id']} {group['prepared_stage']}\n")
        row = {"case_id": case["case_id"], "seed": SEEDS[seed], "turn_deg": turn_deg,
               "shift_mm": [round(float(x) * 1000, 4) for x in shift[:2]],
               "offset_mm": {k: round(float(np.linalg.norm(o)) * 1000, 4) for k, o in offsets.items()},
               "offset_uv_mm": {k: [round(float(o @ geo["holes"][k]["u"]) * 1000, 4),
                                    round(float(o @ geo["holes"][k]["v"]) * 1000, 4)] for k, o in offsets.items()}}
        design.append(row)
        print(f"{name:16s} turn {turn_deg:+.2f} deg shift {row['shift_mm']} mm  offsets uv mm "
              + "  ".join(f"{k} {row['offset_uv_mm'][k]}" for k in ("A", "B", "C")))
    (args.output / "runlist.txt").write_text("".join(runlist))
    (args.output / "probe.json").write_text(json.dumps({
        "group": args.group, "params": group["params"], "holes_deg": {"C": 0.0, **DEFAULT_HOLES},
        "rotor_centre_xy_m": ROTOR_CENTRE_XY, "limits": LIMITS, "runs": design}, indent=2) + "\n")
    print(f"{len(design)} cases for {args.group}")


if __name__ == "__main__":
    main()
