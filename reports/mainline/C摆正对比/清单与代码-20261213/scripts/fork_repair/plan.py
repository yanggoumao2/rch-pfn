"""Write fork-repair cases (experiment E5): each selected run is replayed to its query time and
repaired by every strategy.

  python scripts/fork_repair/plan.py --groups data/system-groups-v2.1-20261108 \
      --runs <p-layer>/runs <resample>/runs --layer <fork layer> --splits validation test-system \
      --fraction 0.5 --model full=runs/mainline/R2-sim_force-s0/best.pt@data/mainline-r2-v2.1-p-sim_force

Selection: runs that fail but whose in-hand slip at the fork is still below the 3 mm success
limit (a repair can still succeed), plus the pair partners of those runs that succeeded
(paired controls: same start, different hidden hole). Strategies:
  blind        retreat and reinsert along the nominal plan
  oracle_hole  the real hole frame; the grasp-time hand-tube calibration
  oracle       the real hole frame and the real hand-tube transform at the fork
  oracle_tip   (C straightening comparison, pre-registration 9fb83063 section 8.3) the real hole frame;
               the real tube tip at the decision time, but the tube axis as the grasp calibration says
               (tip_only_hand_to_tube): it differs from oracle only by the in-hand tilt
  <label>      a checkpoint's most probable joint hypothesis at the fork: its hole pose gives the
               hole frame, its tube pose with the measured hand pose the hand-tube transform
Writes cases/<case>-fork-<strategy>.json (the original case, renamed) and .repair.json, appends
runlist.txt and records the selection in plan.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from rch_pfn.config import config_from_dict
from rch_pfn.data import EpisodeDataset, collate_episodes
from rch_pfn.data.labutopia import (
    BASE,
    HAND,
    _hand_slip,
    _hole_frames,
    _query_cutoff_indices,
    _resolve_run,
    query_episode_id,
)
from rch_pfn.losses import scales
from rch_pfn.runner import build_model, evaluation_sample, load_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_tip import tip_only_hand_to_tube, true_hand_to_tube  # noqa: E402  (numpy/scipy only)

SLIP_LIMIT_M = 0.003  # protocol success limit on held slip
SEED_PAIRS = ("-pair-prefix", "-pair-direction")


def _pose(rotation: np.ndarray, position: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, position
    return matrix


def _quat(wxyz) -> np.ndarray:
    w, x, y, z = wxyz
    return Rotation.from_quat([x, y, z, w]).as_matrix()


class Model:
    """A checkpoint read at the fork: the most probable joint hypothesis, in world coordinates."""

    def __init__(self, checkpoint: Path, data: Path, split: str):
        state = load_checkpoint(checkpoint)
        self.cfg = config_from_dict(state["config"])
        self.model, _ = build_model(self.cfg, state, torch.device("cpu"))
        self.model.eval()
        self.dataset = EpisodeDataset(data, split, self.cfg)
        self.index = {(r["system_id"], r["episode_id"]): i for i, r in enumerate(self.dataset.records)}

    def poses(self, system_id: str, episode_id: str, fraction: float) -> dict[str, np.ndarray]:
        index = self.index[(system_id, query_episode_id(episode_id, fraction, self.cfg))]
        evidence, target = collate_episodes([evaluation_sample(self.dataset, index, self.cfg)])
        with torch.no_grad():
            belief = self.model(evidence, target.future_actions).final
        mode = int(belief.weights[0].argmax())
        mean = (belief.mean[0, mode] * scales(self.cfg.model, "cpu")).numpy().astype(np.float64)
        return {"tube": mean[0], "hole": mean[1]}


def _task_frame(motion: dict) -> tuple[np.ndarray, np.ndarray]:
    """World origin and rotation of the record frame (nominal mouth, base axes at the first frame)."""
    hole = _hole_frames(motion)
    return hole["nominal_mouth"], _quat(motion["frames"][0]["orientations_wxyz"][BASE])


def _fork_frame(frames: list[dict], fork: float) -> dict:
    return [row for row in frames if row["time"] <= fork + 1e-9][-1]


def plan_for(strategy: str, motion: dict, fork: float, hypothesis: dict | None) -> dict:
    plan = {"strategy": strategy, "fork_time_s": fork}
    if strategy == "blind":
        return plan
    if strategy == "oracle_tip":
        nominal = np.asarray(motion["hand_error"]["believed_hand_to_tube"], dtype=float)
        plan["hole_correction_world"] = "true"
        plan["hand_to_tube"] = tip_only_hand_to_tube(true_hand_to_tube(motion, fork), nominal).tolist()
        return plan
    if strategy in ("oracle", "oracle_hole"):
        plan["hole_correction_world"] = "true"
        if strategy == "oracle":
            sample = [s for s in motion["actual_pose_samples_480hz"] if s["time_s"] <= fork + 1e-9][-1]
            hand = _pose(_quat(sample["hand_orientation_wxyz"]), np.asarray(sample["hand_position_world_m"]))
            tube = _pose(_quat(sample["tube_orientation_wxyz"]), np.asarray(sample["tube_position_world_m"]))
            plan["hand_to_tube"] = (np.linalg.inv(hand) @ tube).tolist()
        return plan
    origin, base = _task_frame(motion)
    hole = hypothesis["hole"]
    tilt = base @ Rotation.from_rotvec(hole[3:]).as_matrix() @ base.T
    mouth = origin + base @ hole[:3]
    plan["hole_correction_world"] = _pose(tilt, mouth - tilt @ origin).tolist()
    tube = hypothesis["tube"]
    tube_world = _pose(base @ Rotation.from_rotvec(tube[3:]).as_matrix(), origin + base @ tube[:3])
    row = _fork_frame(motion["frames"], fork)
    hand = _pose(_quat(row["orientations_wxyz"][HAND]), np.asarray(row["positions"][HAND]))
    plan["hand_to_tube"] = (np.linalg.inv(hand) @ tube_world).tolist()
    plan["hypothesis_record_frame"] = {name: value.tolist() for name, value in hypothesis.items()}
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--layer", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", required=True, help="protocol split names")
    parser.add_argument("--fraction", type=float, default=0.5, help="fork at this fraction of the insert phase")
    parser.add_argument("--retreat-m", type=float, default=0.005)
    parser.add_argument("--model", action="append", default=[], help="LABEL=CHECKPOINT@DATA (dataset split as protocol)")
    parser.add_argument("--baselines", nargs="*", default=["blind", "oracle_hole", "oracle"])
    parser.add_argument("--only", nargs="*", help="restrict the selection to these cases (smoke tests)")
    args = parser.parse_args()
    episodes = json.loads((args.groups / "episodes.json").read_text())["episodes"]
    prepared = {g["system_group_id"]: g["prepared_stage"] for g in json.loads((args.groups / "system_groups.json").read_text())["groups"]}
    splits = {"train": "train", "validation": "val", "test-system": "test_system", "test-composition": "test_composition"}
    models = {}
    for item in args.model:
        label, _, location = item.partition("=")
        checkpoint, _, data = location.partition("@")
        models[label] = (Path(checkpoint), Path(data))

    status = {}
    for spec in episodes:
        if spec["split"] not in args.splits or (args.only and spec["episode_id"].lower() not in args.only):
            continue
        case = spec["episode_id"].lower()
        run = _resolve_run(case, args.runs)
        motion = json.loads((run / "motion.json").read_text())
        outcome = json.loads((run / "outcome.json").read_text())
        _, fork = _query_cutoff_indices(motion["frames"], "insert", args.fraction)
        fork = _fork_frame(motion["frames"], fork)["time"]
        times, slip = _hand_slip(motion["actual_pose_samples_480hz"])
        status[case] = {"spec": spec, "run": run, "fork": fork, "success": bool(outcome["task_success"]),
                        "slip_at_fork_m": float(slip[times <= fork][-1])}
    selected = {c for c, s in status.items() if not s["success"] and s["slip_at_fork_m"] < SLIP_LIMIT_M}
    controls = set()
    for case in selected:
        pairs = [p for p in status[case]["spec"]["pair_ids"] if p.endswith(SEED_PAIRS)]
        controls |= {c for c, s in status.items() if s["success"] and any(p in s["spec"]["pair_ids"] for p in pairs)}

    readers = {label: {split: None for split in args.splits} for label in models}
    args.layer.mkdir(parents=True, exist_ok=True)
    (args.layer / "cases").mkdir(exist_ok=True)
    original_cases = args.groups / "cases"
    lines, records = [], []
    for case in sorted(selected | controls):
        s = status[case]
        spec = s["spec"]
        hypotheses = {}
        for label, (checkpoint, data) in models.items():
            if readers[label][spec["split"]] is None:
                readers[label][spec["split"]] = Model(checkpoint, data, splits[spec["split"]])
            hypotheses[label] = readers[label][spec["split"]].poses(spec["system_group_id"], spec["episode_id"].rsplit("-", 1)[-1], args.fraction)
        layer_case = s["run"].parent.parent.parent / "cases" / f"{s['run'].parent.name}.json"
        source_case = json.loads((layer_case if layer_case.exists() else original_cases / f"{case}.json").read_text())
        motion = json.loads((s["run"] / "motion.json").read_text())
        for strategy in [*args.baselines, *models]:
            name = f"{case}-fork-{strategy.replace('_', '-')}"
            plan = plan_for(strategy, motion, s["fork"], hypotheses.get(strategy))
            plan.update({"retreat_m": args.retreat_m, "source_run": s["run"].parent.name})
            (args.layer / "cases" / f"{name}.json").write_text(json.dumps({**source_case, "case_id": name}, indent=2) + "\n")
            (args.layer / "cases" / f"{name}.repair.json").write_text(json.dumps(plan, indent=2) + "\n")
            lines.append(f"{name} {prepared[spec['system_group_id']]}")
        records.append({"case": case, "source_run": s["run"].parent.name, "split": spec["split"], "layer": spec["layer"],
                        "role": "recoverable_failure" if case in selected else "paired_control",
                        "fork_time_s": s["fork"], "slip_at_fork_m": s["slip_at_fork_m"]})
    with (args.layer / "runlist.txt").open("a") as handle:
        handle.write("".join(line + "\n" for line in lines))
    (args.layer / "plan.json").write_text(json.dumps({
        "fraction": args.fraction, "retreat_m": args.retreat_m, "strategies": [*args.baselines, *models],
        "models": {k: [str(v[0]), str(v[1])] for k, v in models.items()}, "episodes": records}, indent=2) + "\n")
    print(json.dumps({"failures": len(selected), "controls": len(controls), "cases": len(lines)}))


if __name__ == "__main__":
    main()
