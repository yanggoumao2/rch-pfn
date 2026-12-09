"""Cases of the hidden-grasp-error feasibility probe (protocol v3h, 2026-12-09).

  python scripts/p_layer_v3/hand_error_probe.py --groups data/system-groups-v3-20261207 --group G --output DIR

Before generating a v3h data set, check on one training group that a hidden in-hand tilt
(make_probe_runner.py, case key hand_tip_offset_uv_m) does what the C2 redesign needs:
  confounded runs  hole offset h with tip offset t such that t - h is the same: the touches see
                   the same tip-to-hole offset, so their signals should nearly coincide, while the
                   insertion (the tilted tube against the bore) should tell them apart;
  sweep            tip offsets alone, for the physics gate and nominal success;
  repeats          the same case again (simulator noise) and with another start seed.
All runs share the group's parameters, friction scale 1, no hole tilt and one start seed.
Writes cases/<id>.json, runlist.txt and probe.json (the design) into DIR.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from make_system_groups_v3 import runner_case  # scripts/ on sys.path

# (name, hole u/v mm, tip offset u/v mm, seed index)
DESIGN = [
    ("h00-t00", (0.0, 0.0), (0.0, 0.0), 0),
    ("hu6-t00", (0.6, 0.0), (0.0, 0.0), 0),
    ("h00-tu6m", (0.0, 0.0), (-0.6, 0.0), 0),
    ("hu3-tu3m", (0.3, 0.0), (-0.3, 0.0), 0),
    ("h00-tu6", (0.0, 0.0), (0.6, 0.0), 0),
    ("hu6m-t00", (-0.6, 0.0), (0.0, 0.0), 0),
    ("hv6-t00", (0.0, 0.6), (0.0, 0.0), 0),
    ("h00-tv6m", (0.0, 0.0), (0.0, -0.6), 0),
    ("hu10-t00", (1.0, 0.0), (0.0, 0.0), 0),
    ("h00-tu10m", (0.0, 0.0), (-1.0, 0.0), 0),
    ("hu3-t00", (0.3, 0.0), (0.0, 0.0), 0),
    ("h00-tu3m", (0.0, 0.0), (-0.3, 0.0), 0),
    ("hu6-t00-again", (0.6, 0.0), (0.0, 0.0), 0),
    ("hu6-t00-s1", (0.6, 0.0), (0.0, 0.0), 1),
    ("h00-tu6m-s1", (0.0, 0.0), (-0.6, 0.0), 1),
]
SEEDS = (1209001, 1209002)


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
    (args.output / "cases").mkdir(parents=True)
    runlist, design = [], []
    for name, hole, tip, seed in DESIGN:
        ep = {"episode_id": f"v3-hprobe-{name}", "layer": "hand_error_probe", "initial_pose_seed": SEEDS[seed],
              "latent": {"lateral_mm": math.hypot(*hole), "lateral_dir_rad": math.atan2(hole[1], hole[0]),
                         "tilt_deg": 0.0, "tilt_dir_rad": 0.0, "friction_scale": 1.0}}
        case = runner_case(ep, group["params"])
        case["hand_tip_offset_uv_m"] = [tip[0] / 1000, tip[1] / 1000]
        (args.output / "cases" / f"{case['case_id']}.json").write_text(json.dumps(case, indent=2) + "\n")
        runlist.append(f"{case['case_id']} {group['prepared_stage']}\n")
        design.append({"case_id": case["case_id"], "hole_uv_mm": hole, "tip_offset_uv_mm": tip,
                       "tip_minus_hole_uv_mm": [tip[0] - hole[0], tip[1] - hole[1]], "seed": SEEDS[seed]})
    (args.output / "runlist.txt").write_text("".join(runlist))
    (args.output / "probe.json").write_text(json.dumps({"group": args.group, "params": group["params"],
                                                        "runs": design}, indent=2) + "\n")
    print(f"{len(design)} cases for {args.group}")


if __name__ == "__main__":
    main()
