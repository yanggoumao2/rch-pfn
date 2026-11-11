"""Import existing LabUtopia physics runs into one training dataset (pipeline check, 2026-11-08).

Purpose: exercise import -> train -> evaluate end to end. This is NOT the v2.1 system-group split:
each run is its own system and the split is a stable hash of the run name (70/15/15).
Runs failing the protocol v2 physics-sanity gate (slip > 100 mm or penetration > 1 mm) are skipped.
--include-v3 (2026-11-11) adds the v3 failure-generation runs (fam-A wedge jams, split friction);
without it the root list is unchanged, so earlier datasets stay reproducible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from rch_pfn.config import load_config
from rch_pfn.data.labutopia import import_labutopia_episode, task_outcome_success

ROOTS = [Path("/home/yxy/data/projects/labutopia-20261021/artifacts/calibration-sweep-20261106/runs"),
         Path("/home/yxy/data/projects/labutopia-20261021/artifacts/generator-v2-20261106/runs")]
V3_ROOT = Path("/home/yxy/data/projects/labutopia-20261021/artifacts/generator-v3-failure-20261110/runs")
EXCLUDE = {"v2-fama-nominal", "v2-fama2-nominal"}


def split_of(name: str) -> str:
    bucket = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 70 else "val" if bucket < 85 else "test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-v3", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    report = {"imported": [], "skipped": [], "success_label": cfg.model.recorder_success_label}
    for root in ROOTS + ([V3_ROOT] if args.include_v3 else []):
        for run in sorted(root.iterdir()):
            ep = run / "episode"
            motion, outcome = ep / "motion.json", ep / "outcome.json"
            if run.name in EXCLUDE or not motion.exists() or not outcome.exists():
                report["skipped"].append([run.name, "no motion/outcome"])
                continue
            o = json.loads(outcome.read_text())
            slip = o.get("held_relative_slip_m")
            pen = (o.get("strict_geometry") or {}).get("max_raw_excess_m") or 0.0
            if slip is None or slip * 1000 > 100 or pen * 1000 > 1.0:
                report["skipped"].append([run.name, "physics sanity gate"])
                continue
            split = split_of(run.name)
            import_labutopia_episode(motion, args.output, config=cfg, system_id=run.name,
                                     episode_id="e0", split=split, policy=cfg.model.recorder_policy)
            label = task_outcome_success(o) if cfg.model.recorder_success_label == "task_outcome" else o.get("task_success")
            report["imported"].append([run.name, split, label])
            print(run.name, split, flush=True)
    (args.output / "import_report.json").write_text(json.dumps(report, indent=2) + "\n")
    counts = {s: sum(r[1] == s for r in report["imported"]) for s in ("train", "val", "test")}
    fails = {s: sum(r[1] == s and r[2] is False for r in report["imported"]) for s in ("train", "val", "test")}
    print("imported", len(report["imported"]), counts, "failures", fails, "skipped", len(report["skipped"]))


if __name__ == "__main__":
    main()
