"""Label-as-belief check of the closed-loop coordinate path (V5 revision 2 preparation; lead 2026-12-12).

  plan:  python scripts/p_layer_v3/plan_label_check.py plan --groups GD --runs LD/runs --layer E --data DD \
             --config configs/labutopia/v5/import.yaml
  check: python scripts/p_layer_v3/plan_label_check.py check --layer E --output label-check.json

Before unblinding, the model-belief path of the closed loop (plan_insert.py: belief -> hole_plan -> 4x4
hole_correction_world) must be shown to mean the same hole as the runner's "true" (rigid_transform: station
and rotor motion). plan writes one more strategy per dev episode, label_hole: the IMPORTED hole label
(targets["poses"][1] of the record at the 0 % insert query, the same record a model is read at) put through
plan_insert's own _planned_hole and hole_plan, exactly as a model belief is. check compares, per episode, the
runner's resolved correction (outcome.json probe.repair.resolved.correction_world) of label_hole with that
of oracle_hole ("true"): max |difference| <= TOLERANCE, and the same insertion success. Fixed before any run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TOLERANCE = 1e-6
STRATEGY, TRUE = "label_hole", "oracle_hole"


def _case_dir(layer: Path, case: str, strategy: str) -> Path:
    return layer / "runs" / f"{case}-ins-{strategy.replace('_', '-')}" / "episode"


def plan(args) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plan_insert import _planned_hole, hole_plan, write_cases  # the model-belief code path
    from v5_unblind_gate import require_unblinded

    from rch_pfn.config import load_config
    from rch_pfn.data.dataset import read_record
    from rch_pfn.data.labutopia import _resolve_run, query_episode_id

    groups_manifest = json.loads((args.groups / "episodes.json").read_text())
    require_unblinded(groups_manifest, args.splits)  # before any record is read
    episodes = groups_manifest["episodes"]
    cfg = load_config(args.config)
    manifest = json.loads((args.data / "manifest.json").read_text())
    entries = {(e["system_id"], e["episode_id"]): e for e in manifest["episodes"]}
    prepared = {g["system_group_id"]: g["prepared_stage"]
                for g in json.loads((args.groups / "system_groups.json").read_text())["groups"]}
    lines, records = [], []
    for spec in episodes:
        if spec["split"] not in args.splits:
            continue
        case = spec["episode_id"].lower()
        run = _resolve_run(case, [args.runs])
        if run is None or not (run / "motion.json").exists():
            continue
        key = (spec["system_group_id"], query_episode_id(spec["episode_id"].rsplit("-", 1)[-1], 0.0, cfg))
        if key not in entries:
            continue  # not imported (physics gate): no record, as for a model
        episode, _ = read_record(args.data, entries[key])
        label = np.asarray(episode.targets["poses"][1], dtype=np.float64)
        motion = json.loads((run / "motion.json").read_text())
        p = hole_plan(motion, _planned_hole(label, "belief"))
        source_case = json.loads((run.parent.parent.parent / "cases" / f"{run.parent.name}.json").read_text())
        write_cases(args, lines, case, run, source_case, prepared[spec["system_group_id"]], {STRATEGY: p})
        records.append({"case": case, "label_hole": label.tolist(), "hole_correction_world": p["hole_correction_world"]})
    with (args.layer / "runlist.txt").open("a") as handle:
        handle.write("".join(line + "\n" for line in lines))
    (args.layer / "label-plan.json").write_text(json.dumps({"strategy": STRATEGY, "data": str(args.data),
                                                            "episodes": records}, indent=1) + "\n")
    print(json.dumps({"label_cases": len(lines)}))


def _resolved(outcome_path: Path) -> tuple[np.ndarray, bool]:
    outcome = json.loads(outcome_path.read_text())
    resolved = ((outcome.get("probe") or {}).get("repair") or {}).get("resolved")
    if not resolved:
        raise SystemExit(f"{outcome_path}: no probe.repair.resolved (not a --repair-mode run?)")
    return np.asarray(resolved["correction_world"], dtype=np.float64), bool(outcome.get("success"))


def check(layer: Path) -> dict:
    cases = [r["case"] for r in json.loads((layer / "label-plan.json").read_text())["episodes"]]
    rows, missing = [], []
    for case in cases:
        a, b = _case_dir(layer, case, STRATEGY) / "outcome.json", _case_dir(layer, case, TRUE) / "outcome.json"
        if not (a.exists() and b.exists()):
            missing.append(case)
            continue
        (ma, sa), (mb, sb) = _resolved(a), _resolved(b)
        rows.append({"case": case, "max_abs_diff": float(np.abs(ma - mb).max()), "label_success": sa, "true_success": sb})
    worst = max((r["max_abs_diff"] for r in rows), default=None)
    ok = bool(rows) and not missing and worst <= TOLERANCE and all(r["label_success"] == r["true_success"] for r in rows)
    return {"tolerance": TOLERANCE, "episodes": len(rows), "missing": missing, "max_abs_diff": worst,
            "success_mismatch": [r["case"] for r in rows if r["label_success"] != r["true_success"]],
            "rows": rows, "pass": ok}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--groups", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--layer", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="imported dev data (manifest.json)")
    p.add_argument("--config", type=Path, required=True, help="the import config (query ids)")
    p.add_argument("--splits", nargs="+", default=["test-composition"])
    c = sub.add_parser("check")
    c.add_argument("--layer", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "plan":
        args.fraction = 0.0  # write_cases records the query fraction
        plan(args)
        return
    out = check(args.layer)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(f"label check: {out['episodes']} episodes, max |diff| {out['max_abs_diff']}, "
          f"success mismatches {len(out['success_mismatch'])}, missing {len(out['missing'])} -> "
          f"{'PASS' if out['pass'] else 'FAIL'}")
    raise SystemExit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
