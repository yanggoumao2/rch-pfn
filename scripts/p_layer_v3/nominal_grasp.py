"""Fixed nominal grasp calibration for protocol v3h: the mean measured post-grasp hand-to-tube pose.

  python scripts/p_layer_v3/nominal_grasp.py <v3 P layer> --out nominal_grasp.json

The pinned runner plans every motion with the hand-to-tube pose it measures after the grip
closes (privileged, per run). In v3h the tube's pose in the hand is a hidden quantity, so the
controller must not see it: it plans with one fixed calibration for every run instead
(make_probe_runner.py --nominal-grasp). This takes it from runs without an in-hand error, the
measured calibrations ("grasp-calibrated" in each run's episode.log): the chordal mean rotation
(the nearest rotation to the mean matrix) and the mean translation. It also reports how far the
individual runs' tube tips sit from it, i.e. the in-hand error a run has without any added tilt.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

TIP = np.array([0.0, 0.0, -0.126, 1.0])  # tube tip in the tube frame (the runner's definition)


def measured(log: Path) -> np.ndarray | None:
    for line in log.read_text(errors="replace").splitlines():
        if "grasp-calibrated" in line and "measured_hand_to_tube" in line:
            match = re.search(r"\{.*\}", line)
            if match:
                return np.asarray(json.loads(match.group(0))["measured_hand_to_tube"], dtype=np.float64)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("layer", type=Path)
    parser.add_argument("--prefix", default="v3-", help="run directory prefix")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = {}
    for log in sorted(args.layer.glob(f"runs/{args.prefix}*/episode.log")):
        matrix = measured(log)
        if matrix is not None:
            runs[log.parent.name] = matrix
    if not runs:
        raise SystemExit("no measured grasp calibration found")
    stack = np.stack(list(runs.values()))
    u, _, vt = np.linalg.svd(stack[:, :3, :3].mean(axis=0))
    rotation = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    nominal = np.eye(4)
    nominal[:3, :3] = rotation
    nominal[:3, 3] = stack[:, :3, 3].mean(axis=0)
    tips = (stack @ TIP)[:, :3] - (nominal @ TIP)[:3]
    distance = np.linalg.norm(tips, axis=1) * 1e3
    axis = np.degrees(np.arccos(np.clip(stack[:, :3, 2] @ rotation[:, 2], -1.0, 1.0)))
    summary = {
        "runs": len(runs), "tip_offset_mm": {"median": float(np.median(distance)), "p90": float(np.percentile(distance, 90)),
                                             "max": float(distance.max())},
        "axis_tilt_deg": {"median": float(np.median(axis)), "p90": float(np.percentile(axis, 90)), "max": float(axis.max())},
    }
    args.out.write_text(json.dumps({"hand_to_tube": nominal.tolist(), "source_layer": str(args.layer),
                                    "method": "chordal mean rotation, mean translation of measured post-grasp calibrations",
                                    "spread_without_hand_error": summary}, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
