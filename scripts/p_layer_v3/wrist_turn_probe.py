"""Cases of the wrist-turn feasibility probe (C2 reversal design, 2026-12-10).

  python scripts/p_layer_v3/wrist_turn_probe.py --groups data/system-groups-v3-20261207 --group G \
      --pad-uv -0.264,0.965 --output DIR

Runs with make_probe_runner.py touches "u,v" then "u,v,90": four touches as in protocol v3, then
the same four with the hand turned 90 deg about the tube axis. The hidden in-hand error is a
shift of the tube along the finger pads (case key hand_shift_m; the pads do not centre it). The
hole offset stays fixed in the world while the shift turns with the hand, so:
  twins      hole offset a along the pad direction with no shift, against no hole offset with a
             shift of -a (and the half-half split): the first four touches see the same
             tip-to-hole offset, so their signals should coincide; after the turn the tip-to-hole
             offsets differ by about a*sqrt(2), so the last four touches should tell them apart;
  sweep      larger shifts both ways, and a shift in the closing direction (expected to be
             centred again by the grip), for the physics gate and how much of the shift survives;
  reference  a hole offset across the pad direction, no shift;
  repeats    the same case again (simulator noise) and a twin pair with another start seed.
All runs share the group's parameters, friction scale 1, no hole tilt. --pad-uv is the tube x
axis (pad direction) in the hole u/v frame, measured on the v3h2 probe (tube x at the first touch).
Writes cases/<id>.json, runlist.txt and probe.json (the design) into DIR.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from make_system_groups_v3 import runner_case  # scripts/ on sys.path

# (name, hole offset mm along the pad direction, across it, in-hand shift mm along tube x, along tube y, seed)
DESIGN = [
    ("h00-s00", 0.0, 0.0, 0.0, 0.0, 0),
    ("hx10-s00", 1.0, 0.0, 0.0, 0.0, 0),
    ("h00-sx10m", 0.0, 0.0, -1.0, 0.0, 0),
    ("hx5-sx5m", 0.5, 0.0, -0.5, 0.0, 0),
    ("h00-sx15m", 0.0, 0.0, -1.5, 0.0, 0),
    ("h00-sx15", 0.0, 0.0, 1.5, 0.0, 0),
    ("h00-sy10", 0.0, 0.0, 0.0, 1.0, 0),
    ("hp10-s00", 0.0, 1.0, 0.0, 0.0, 0),
    ("hx10-s00-again", 1.0, 0.0, 0.0, 0.0, 0),
    ("hx10-s00-s1", 1.0, 0.0, 0.0, 0.0, 1),
    ("h00-sx10m-s1", 0.0, 0.0, -1.0, 0.0, 1),
]
SEEDS = (1209001, 1209002)  # the v3h probes' start seeds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--pad-uv", required=True, help="pad direction (tube x) in hole u,v")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    pu, pv = (float(x) for x in args.pad_uv.split(","))
    norm = math.hypot(pu, pv)
    if not 0.9 < norm < 1.1:
        raise SystemExit("--pad-uv must be a unit vector")
    pu, pv = pu / norm, pv / norm
    groups = {g["system_group_id"]: g for g in json.loads((args.groups / "system_groups.json").read_text())["groups"]}
    group = groups[args.group]
    (args.output / "cases").mkdir(parents=True)
    runlist, design = [], []
    for name, along, across, shift_x, shift_y, seed in DESIGN:
        hole = (along * pu - across * pv, along * pv + across * pu)  # across = pad direction turned +90 deg
        ep = {"episode_id": f"v3-wprobe-{name}", "layer": "wrist_turn_probe", "initial_pose_seed": SEEDS[seed],
              "latent": {"lateral_mm": math.hypot(*hole), "lateral_dir_rad": math.atan2(hole[1], hole[0]),
                         "tilt_deg": 0.0, "tilt_dir_rad": 0.0, "friction_scale": 1.0}}
        case = runner_case(ep, group["params"])
        case["hand_shift_m"] = [shift_x / 1000, shift_y / 1000]
        (args.output / "cases" / f"{case['case_id']}.json").write_text(json.dumps(case, indent=2) + "\n")
        runlist.append(f"{case['case_id']} {group['prepared_stage']}\n")
        design.append({"case_id": case["case_id"], "hole_uv_mm": [round(hole[0], 6), round(hole[1], 6)],
                       "hand_shift_mm": [shift_x, shift_y], "seed": SEEDS[seed]})
    (args.output / "runlist.txt").write_text("".join(runlist))
    (args.output / "probe.json").write_text(json.dumps({"group": args.group, "params": group["params"],
                                                        "pad_uv": [pu, pv], "runs": design}, indent=2) + "\n")
    print(f"{len(design)} cases for {args.group}")


if __name__ == "__main__":
    main()
