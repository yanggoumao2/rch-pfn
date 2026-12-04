"""Inspect and resample a LabUtopia physics (P) layer directory.

A layer directory holds cases/<case>.json, runlist.txt ("<case> <prepared stage>" per line),
runs/<case>/episode/{motion,outcome}.json, failed/<case>-tryN and status.log. It is run by
scripts/p_layer_run.sh.

  status    progress, task success and physics-sanity failures per family, throughput
  resample  one resample per gate failure (protocol v2 section 9, rule of 2026-12-04)

Resample rule: keep the case's layer, latent and group parameters; the new start seed is
sha256(case + "-rs1")[:8] mod 2^31. Episodes sharing the failed episode's start seed through
a pair (5.2 prefix pair, v2.1 direction pair) are rerun with the same new seed so the pair
stays valid. A resample that fails again leaves the slot missing. A run counts as a gate
failure when its outcome fails ``physics_sanity`` or when it ended without an outcome after
all retries.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from rch_pfn.data.labutopia import physics_sanity

SEED_PAIRS = ("-pair-prefix", "-pair-direction")  # pairs whose episodes share one start seed
RETRIES = 2  # p_layer_run.sh retries a run without outcome this many times
END = re.compile(r"^(\S+) end (\S+) exit=(\S+) elapsed=(\d+)s outcome=(\w+)")


def runlist(layer: Path) -> list[tuple[str, str]]:
    return [tuple(line.split()) for line in (layer / "runlist.txt").read_text().splitlines() if line.strip()]


def outcome(layer: Path, case: str) -> dict | None:
    path = layer / "runs" / case / "episode" / "outcome.json"
    return json.loads(path.read_text()) if path.exists() else None


def retries_exhausted(layer: Path, case: str) -> bool:
    return len(list((layer / "failed").glob(f"{case}-try*"))) >= RETRIES


def resample_seed(case: str) -> int:
    return int(hashlib.sha256(f"{case}-rs1".encode()).hexdigest()[:8], 16) % 2**31


def gate_failure(layer: Path, case: str) -> dict | None:
    """Why the finished run of ``case`` must be resampled, or None."""
    if not (layer / "runs" / case).is_dir():
        return None
    result = outcome(layer, case)
    if result is None:
        return {"reason": "no outcome after retries"} if retries_exhausted(layer, case) else None
    reason = physics_sanity(result)
    if reason is None:
        return None
    return {"reason": reason, "held_relative_slip_m": result.get("held_relative_slip_m"),
            "max_raw_excess_m": (result.get("strict_geometry") or {}).get("max_raw_excess_m")}


def resample(manifest: Path, layer: Path) -> list[dict]:
    """Write <case>-rs1 cases for gate failures and their seed partners; return the new records."""
    episodes = json.loads((manifest / "episodes.json").read_text())["episodes"]
    order = [ep["episode_id"].lower() for ep in episodes]
    prepared = dict(runlist(layer))
    partners = defaultdict(set)
    for pair in {pid for ep in episodes for pid in ep["pair_ids"] if pid.endswith(SEED_PAIRS)}:
        members = {ep["episode_id"].lower() for ep in episodes if pair in ep["pair_ids"]}
        for case in members:
            partners[case] |= members
    done = {path.name.rsplit("-rs", 1)[0] for path in (layer / "cases").glob("*-rs*.json")}
    failures = {case: why for case in order if case in prepared and case not in done
                if (why := gate_failure(layer, case))}
    plan: dict[str, tuple[int, str]] = {}
    for case in (case for case in order if case in failures):
        if case in plan:
            continue
        seed = resample_seed(case)
        for member in sorted(partners[case] | {case}, key=order.index):
            if member not in done and member in prepared:
                plan[member] = (seed, "gate_failure" if member in failures else f"pair_partner_of_{case}")
    records = []
    for case, (seed, role) in sorted(plan.items(), key=lambda item: order.index(item[0])):
        spec = json.loads((layer / "cases" / f"{case}.json").read_text())
        new_id = f"{case}-rs1"
        new = {**spec, "case_id": new_id, "initial_pose_seed": seed}
        (layer / "cases" / f"{new_id}.json").write_text(json.dumps(new, indent=2) + "\n")
        with (layer / "runlist.txt").open("a") as handle:
            handle.write(f"{new_id} {prepared[case]}\n")
        records.append({"resample_id": new_id, "original_case": case, "role": role,
                        "old_initial_pose_seed": spec["initial_pose_seed"], "new_initial_pose_seed": seed,
                        "original_physics_sanity": failures.get(case)})
    if records:
        path = layer / "resamples.json"
        previous = json.loads(path.read_text()) if path.exists() else []
        path.write_text(json.dumps(previous + records, indent=2) + "\n")
    return records


def driver_running(layer: Path) -> bool:
    path = layer / ".driver.lock"
    if not path.exists():
        return False
    with path.open() as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def family(case: str) -> str:
    return case.split("-")[2].upper()  # v2-fam-a-g01-e01 -> A


def status(layer: Path) -> list[str]:
    cases = [case for case, _ in runlist(layer)]
    stats: dict[str, Counter] = defaultdict(Counter)
    for case in cases:
        s = stats[family(case)]
        s["listed"] += 1
        result = outcome(layer, case)
        if result is not None:
            s["done"] += 1
            s["task_success"] += bool(result.get("task_success"))
            s["gate_fail"] += physics_sanity(result) is not None
    ends = [m for line in (layer / "status.log").read_text().splitlines() if (m := END.match(line))]
    finished = [m for m in ends if m[5] == "yes"]
    total, done = len(cases), sum(s["done"] for s in stats.values())
    lines = [f"{layer.name}: {done}/{total} with outcome; driver {'running' if driver_running(layer) else 'stopped'}"
             + (" (PAUSED)" if (layer / "PAUSED").exists() else "")]
    for fam, s in sorted(stats.items()):
        lines.append(f"  fam-{fam}: {s['done']}/{s['listed']} done, task_success {s['task_success']}, gate_fail {s['gate_fail']}")
    if finished:
        times = [dt.datetime.fromisoformat(m[1]) for m in finished]
        window = [t for t in times if t >= times[-1] - dt.timedelta(hours=6)]
        hours = max((times[-1] - min(window)).total_seconds() / 3600, 1e-9)
        rate = (len(window) - 1) / hours if len(window) > 1 else 0.0
        median = statistics.median(int(m[4]) for m in finished) / 60
        eta = f", ETA {(total - done) / rate:.1f} h" if rate > 0 and done < total else ""
        lines.append(f"  median run {median:.1f} min, {rate:.1f} runs/h over the last 6 h{eta}")
    retried = sorted({path.name.rsplit("-try", 1)[0] for path in (layer / "failed").glob("*-try*")}) if (layer / "failed").exists() else []
    if retried:
        lines.append(f"  retried {len(retried)}: {' '.join(retried[:8])}{' ...' if len(retried) > 8 else ''}")
    gate = sum(s["gate_fail"] for s in stats.values())
    if done and gate > 0.1 * done:
        lines.append(f"ALERT physics-sanity failures {gate} > 10% of {done} finished runs")
    if done < total and not driver_running(layer) and not (layer / "PAUSED").exists():
        lines.append("ALERT driver stopped before every listed case has an outcome")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("status")
    show.add_argument("layer", type=Path)
    again = commands.add_parser("resample")
    again.add_argument("layer", type=Path)
    again.add_argument("--manifest", type=Path, required=True, help="system-group manifest directory (episodes.json)")
    args = parser.parse_args()
    if args.command == "status":
        print("\n".join(status(args.layer)))
    else:
        records = resample(args.manifest, args.layer)
        print(json.dumps({"resampled": [r["resample_id"] for r in records]}))


if __name__ == "__main__":
    main()
