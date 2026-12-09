"""E5 tilt check: re-plan an E5 v3 layer's episodes with the hole tilt left at nominal.

  python scripts/p_layer_v3/plan_insert_lateral.py --from <E5 layer> --runs <v3 P layer>/runs \
      --layer <new layer> --labels full

In the E5 rerun with round-5 checkpoints (2026-12-09) the full-history belief located the hole
mouth to about 0.3 mm on every episode, yet insertion along it succeeded less often than blind
insertion; the belief also carried a hole tilt of 0.25-0.97 deg (true tilts 0-0.49 deg) that the
plan applied. This layer separates the two parts of the belief, on the same episodes and runner:
  <label>_lateral  the label's believed mouth position from plan.json, tilt nominal (zero)
  oracle_lateral   the true mouth position, tilt nominal
Compared with <label> and oracle_hole of the source layer (same episodes, paired), it shows how
much the believed tilt costs and how much the true tilt is worth. Writes cases, runlist.txt and
plan.json (beliefs copied from the source layer) into --layer; source/ and the runner config are
copied from --from so the replay stays identical.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fork_repair"))
from plan import _task_frame  # noqa: E402
from plan_insert import hole_plan  # noqa: E402

from rch_pfn.data.labutopia import _hole_frames, _resolve_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="source", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--layer", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", default=["full"])
    args = parser.parse_args()
    if args.layer.exists():
        raise SystemExit(f"refusing to overwrite {args.layer}")
    plan = json.loads((args.source / "plan.json").read_text())
    args.layer.mkdir(parents=True)
    shutil.copytree(args.source / "source", args.layer / "source")
    for name in ("runner.txt", "sim_env.txt", "startup_hold_s.txt", "source.sha256"):
        if (args.source / name).exists():
            shutil.copy2(args.source / name, args.layer / name)
    (args.layer / "cases").mkdir()
    stages = dict(line.split() for line in (args.source / "runlist.txt").read_text().splitlines() if line.strip())
    lines = []
    for ep in plan["episodes"]:
        run = _resolve_run(ep["case"], args.runs)
        motion = json.loads((run / "motion.json").read_text())
        origin, base = _task_frame(motion)
        true_mouth = base.T @ (_hole_frames(motion)["actual_mouth"] - origin)
        holes = {"oracle_lateral": np.r_[true_mouth, 0.0, 0.0, 0.0]}
        for label in args.labels:
            holes[f"{label}_lateral"] = np.r_[np.asarray(ep["beliefs"][label][:3]), 0.0, 0.0, 0.0]
        template = f"{ep['case']}-ins-oracle-hole"
        source_case = json.loads((args.source / "cases" / f"{template}.json").read_text())
        for strategy, hole in holes.items():
            name = f"{ep['case']}-ins-{strategy.replace('_', '-')}"
            repair = {**hole_plan(motion, hole), "strategy": strategy, "source_run": run.parent.name,
                      "query_fraction": plan["fraction"]}
            (args.layer / "cases" / f"{name}.json").write_text(json.dumps({**source_case, "case_id": name}, indent=2) + "\n")
            (args.layer / "cases" / f"{name}.repair.json").write_text(json.dumps(repair, indent=2) + "\n")
            lines.append(f"{name} {stages[template]}")
    (args.layer / "runlist.txt").write_text("".join(line + "\n" for line in lines))
    (args.layer / "plan.json").write_text(json.dumps({
        "fraction": plan["fraction"], "strategies": ["oracle_lateral", *[f"{x}_lateral" for x in args.labels]],
        "source_layer": str(args.source), "models": plan.get("models"), "episodes": plan["episodes"]}, indent=2) + "\n")
    print(json.dumps({"episodes": len(plan["episodes"]), "cases": len(lines)}))


if __name__ == "__main__":
    main()
