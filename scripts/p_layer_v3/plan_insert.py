"""Write E5 v3 insertion cases: insert along the believed hole after the scripted touches.

  python scripts/p_layer_v3/plan_insert.py --groups data/system-groups-v3-20261207 \
      --runs <v3 P layer>/runs --layer <E5 v3 layer> --splits validation test-system test-composition \
      --model full=runs/mainline/R4-sim_force-s0/best.pt@data/mainline-r4-v3-sim_force \
      --model last=runs/mainline/R4-sim_force_history1-s0/best.pt@data/mainline-r4-v3-sim_force

Every selected episode of the v3 P layer already is the blind strategy: after the touches it
inserts along the nominal hole. The runner (insertion_probe_v3 --repair) replays the episode
unchanged up to the end of the touches (deterministic) and then inserts along another hole:
  oracle_hole  the real hole frame
  <label>      the hole pose of a checkpoint's most probable joint hypothesis, read at the 0 %
               insert query (after the last retreat; the current frame has no contact)
  <label>_mean with --constant: one fixed hole pose for every episode, the mean of that
               checkpoint's beliefs over the planned episodes (model outputs, no labels). It
               separates per-episode inference from a fixed shift of the insertion pose: in E5 v3
               (round-4 checkpoints) every belief was the same 0.13 mm / 1.0 deg pose.
Both keep the grasp-time hand-tube calibration, so the comparison isolates the hole belief.
Writes cases/<case>-ins-<strategy>.json and .repair.json, appends runlist.txt and records the
selection and every belief in plan.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fork_repair"))
from plan import Model, _pose, _task_frame  # noqa: E402
from v5_unblind_gate import require_unblinded  # noqa: E402

from rch_pfn.data.labutopia import _resolve_run, query_episode_id  # noqa: E402

SPLITS = {"train": "train", "validation": "val", "test-system": "test_system", "test-composition": "test_composition"}


def write_cases(args, lines: list, case: str, run: Path, source_case: dict, stage: str, plans: dict) -> None:
    for strategy, plan in plans.items():
        name = f"{case}-ins-{strategy.replace('_', '-')}"
        plan.update({"strategy": strategy, "source_run": run.parent.name, "query_fraction": args.fraction})
        (args.layer / "cases" / f"{name}.json").write_text(json.dumps({**source_case, "case_id": name}, indent=2) + "\n")
        (args.layer / "cases" / f"{name}.repair.json").write_text(json.dumps(plan, indent=2) + "\n")
        lines.append(f"{name} {stage}")


def _planned_hole(hole, tilt: str) -> np.ndarray:
    """The hole pose the insertion follows: the full belief, or its mouth with nominal (zero) tilt."""
    hole = np.array(hole, dtype=np.float64)
    if tilt == "nominal":
        hole[3:] = 0.0
    return hole


def hole_plan(motion: dict, hole: np.ndarray) -> dict:
    origin, base = _task_frame(motion)
    tilt = base @ Rotation.from_rotvec(hole[3:]).as_matrix() @ base.T
    mouth = origin + base @ hole[:3]
    return {"hole_correction_world": _pose(tilt, mouth - tilt @ origin).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--layer", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", required=True, help="protocol split names")
    parser.add_argument("--fraction", type=float, default=0.0, help="query fraction of the insert phase")
    parser.add_argument("--model", action="append", default=[], help="LABEL=CHECKPOINT@DATA")
    parser.add_argument("--baselines", nargs="*", default=["oracle_hole"])
    parser.add_argument("--only", nargs="*", help="restrict to these cases (smoke tests)")
    parser.add_argument("--constant", nargs="*", default=[], help="model labels that also get a <label>_mean strategy")
    parser.add_argument("--tilt", choices=["belief", "nominal"], default="belief",
                        help="nominal: insert along the believed hole mouth with the hole tilt left at nominal "
                             "(zero), for model and _mean strategies; plan.json still records the full belief")
    args = parser.parse_args()
    manifest = json.loads((args.groups / "episodes.json").read_text())
    require_unblinded(manifest, args.splits)  # V5 test episodes: only after UNBLIND_TEST + registered sha
    episodes = manifest["episodes"]
    prepared = {g["system_group_id"]: g["prepared_stage"]
                for g in json.loads((args.groups / "system_groups.json").read_text())["groups"]}
    models = {}
    for item in args.model:
        label, _, location = item.partition("=")
        checkpoint, _, data = location.partition("@")
        models[label] = (Path(checkpoint), Path(data))
    readers = {label: {} for label in models}
    args.layer.mkdir(parents=True, exist_ok=True)
    (args.layer / "cases").mkdir(exist_ok=True)
    lines, records, planned = [], [], []
    unknown = set(args.constant) - set(models)
    if unknown:
        parser.error(f"--constant names no --model: {sorted(unknown)}")
    for spec in episodes:
        case = spec["episode_id"].lower()
        if spec["split"] not in args.splits or (args.only and case not in args.only):
            continue
        run = _resolve_run(case, args.runs)
        if run is None or not (run / "motion.json").exists():
            continue
        if models:  # episodes the import left out (physics gate) have no belief to plan from
            first_label = next(iter(models))
            split = SPLITS[spec["split"]]
            if split not in readers[first_label]:
                readers[first_label][split] = Model(*models[first_label], split)
            key = (spec["system_group_id"], spec["episode_id"].rsplit("-", 1)[-1])
            record_id = query_episode_id(key[1], args.fraction, readers[first_label][split].cfg)
            if (key[0], record_id) not in readers[first_label][split].index:
                continue
        motion = json.loads((run / "motion.json").read_text())
        outcome = json.loads((run / "outcome.json").read_text())
        record = {"case": case, "source_run": run.parent.name, "split": spec["split"], "layer": spec["layer"],
                  "blind_success": bool(outcome.get("success")), "true_offset_uv_mm":
                  (np.asarray(motion["case"]["translation_uv_m"]) * 1e3).round(4).tolist(), "beliefs": {}}
        plans = {strategy: {"hole_correction_world": "true"} for strategy in args.baselines}
        for label, (checkpoint, data) in models.items():
            split = SPLITS[spec["split"]]
            if split not in readers[label]:
                readers[label][split] = Model(checkpoint, data, split)
            hypothesis = readers[label][split].poses(spec["system_group_id"], spec["episode_id"].rsplit("-", 1)[-1],
                                                     args.fraction)
            plans[label] = hole_plan(motion, _planned_hole(hypothesis["hole"], args.tilt))
            record["beliefs"][label] = hypothesis["hole"].tolist()
        source_case = json.loads((run.parent.parent.parent / "cases" / f"{run.parent.name}.json").read_text())
        write_cases(args, lines, case, run, source_case, prepared[spec["system_group_id"]], plans)
        planned.append((case, run, source_case, prepared[spec["system_group_id"]], motion))
        records.append(record)
    constants = {}
    for label in args.constant:
        mean = _planned_hole(np.mean([r["beliefs"][label] for r in records], axis=0), args.tilt)
        constants[f"{label}_mean"] = mean.tolist()
        for case, run, source_case, stage, motion in planned:
            write_cases(args, lines, case, run, source_case, stage, {f"{label}_mean": hole_plan(motion, mean)})
    with (args.layer / "runlist.txt").open("a") as handle:
        handle.write("".join(line + "\n" for line in lines))
    (args.layer / "plan.json").write_text(json.dumps({
        "fraction": args.fraction, "tilt": args.tilt, "strategies": [*args.baselines, *models, *constants],
        "models": {k: [str(v[0]), str(v[1])] for k, v in models.items()}, "constant_beliefs": constants,
        "episodes": records}, indent=2) + "\n")
    print(json.dumps({"episodes": len(records), "cases": len(lines)}))


if __name__ == "__main__":
    main()
