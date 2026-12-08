"""Tabulate a fork-repair layer (experiment E5): success per strategy, for the recoverable failures
and for their paired controls.

  python scripts/fork_repair/summary.py LAYER [--output LAYER/summary.json]

Reads LAYER/plan.json (the selection; one plan.json per planning call, older ones kept as
plan-*.json) and each run's outcome.json. A case counts once it has an outcome; cases still
queued or without outcome are listed as pending. Success is the protocol label (outcome "success").
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _outcome(run: Path) -> dict | None:
    found = sorted(run.glob("**/outcome.json"))
    return json.loads(found[0].read_text()) if found else None


def summarize(layer: Path) -> dict:
    episodes = {}
    for plan in sorted(layer.glob("plan*.json")):
        for record in json.loads(plan.read_text())["episodes"]:
            episodes[record["case"]] = record
    queued = [line.split()[0] for line in (layer / "runlist.txt").read_text().splitlines() if line.strip()]
    table: dict = defaultdict(lambda: defaultdict(lambda: {"done": 0, "success": 0, "pending": 0, "cases": {}}))
    for name in queued:
        case, strategy = name.split("-fork-")
        role = episodes[case]["role"]
        cell = table[strategy][role]
        outcome = _outcome(layer / "runs" / name)
        if outcome is None:
            cell["pending"] += 1
            continue
        cell["done"] += 1
        cell["success"] += bool(outcome.get("success"))
        cell["cases"][case] = {"success": bool(outcome.get("success")),
                               "held_relative_slip_m": outcome.get("held_relative_slip_m"),
                               "failure_reasons": outcome.get("failure_reasons")}
    return {"layer": layer.name, "episodes": len(episodes),
            "roles": {role: sum(r["role"] == role for r in episodes.values()) for role in ("recoverable_failure", "paired_control")},
            "strategies": {s: {r: dict(v) for r, v in roles.items()} for s, roles in table.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("layer", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = summarize(args.layer)
    text = json.dumps(summary, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    brief = {s: {r: f"{v['success']}/{v['done']} (+{v['pending']} pending)" for r, v in roles.items()}
             for s, roles in summary["strategies"].items()}
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
