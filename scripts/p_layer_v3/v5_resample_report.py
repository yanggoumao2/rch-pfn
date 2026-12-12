"""Retry and resample report of a V5 simulation layer (V5 pre-registration revision 5, sections 3-4).

  python scripts/p_layer_v3/v5_resample_report.py --layer <p-layer-v5main-...> --manifest data/system-groups-v5ae-20261213 \
      --output resample-report.json --table resample-report.md

Reads only the driver's bookkeeping: status.log, failed/<case>-tryN/, runs/<case>/, resamples.json and the manifest
(episodes.json, system_groups.json); never a model output. Fixed (sha) before the layer ends.

Every attempt of a case (failed/<case>-try1, -try2, ..., then runs/<case>) gets a stage:
  ok        outcome.json and the physics gate passes
  gate      outcome.json but the physics gate fails (rch_pfn.data.labutopia.physics_sanity): after physics start
  starting  no outcome; the driver logged a stall for that attempt, or physics-status.json is missing or still
            in phase "starting": physics never began, unrelated to the episode
  physics   no outcome; physics-status.json left "starting" (timeout or crash during physics): may depend on the
            episode
  running   the last attempt has no end line yet, or its run directory exists but the driver is still waiting
            for the Kit startup lock (no start line, no physics-status.json) (only with --allow-running)
Attempts are matched to status.log start lines in order; if the counts differ, the stall flags are not used
(physics-status.json alone decides) and the case is listed under warnings.
Report: per case attempts; per resample (resamples.json) the original case, family, group, split, reason
(retries exhausted / physics gate / seed partner), the stages of the original's attempts and the rs1 result; per
family and split the episodes, retried, resampled for own failure, resampled as seed partner; the physics-related
table (any physics or gate attempt, plus the seed partners resampled with them) and its test-split cases (the
revision-5 sensitivity analysis drops those).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from rch_pfn.data.labutopia import physics_sanity

EVENT = re.compile(r"^\S+ (start|end|stall|requeue) (\S+)(.*)$")
END = re.compile(r"exit=(\S+) elapsed=(\d+)s outcome=(\w+)")
RESAMPLE = "-rs"
PHYSICS_RELATED = ("physics", "gate")
TEST_SPLITS = ("test-system", "test-composition")


def log_attempts(status_log: Path) -> dict[str, list[dict]]:
    """Per case, its attempts in order as the driver logged them."""
    attempts: dict[str, list[dict]] = defaultdict(list)
    for line in status_log.read_text().splitlines():
        m = EVENT.match(line)
        if not m:
            continue
        kind, case, rest = m.groups()
        if kind == "start":
            attempts[case].append({"stall": False, "end": None})
        elif kind in ("stall", "end") and attempts[case]:
            if kind == "stall":
                attempts[case][-1]["stall"] = True
            else:
                e = END.search(rest)
                attempts[case][-1]["end"] = {"exit": e.group(1), "elapsed_s": int(e.group(2)),
                                             "outcome": e.group(3) == "yes"} if e else {}
    return attempts


def attempt_dirs(layer: Path, case: str) -> list[Path]:
    tries = sorted((layer / "failed").glob(f"{case}-try*"), key=lambda p: int(p.name.rsplit("-try", 1)[1]))
    final = layer / "runs" / case
    return tries + ([final] if final.is_dir() else [])


def stage_of(episode: Path, stall: bool) -> str:
    outcome = episode / "outcome.json"
    if outcome.is_file():
        return "gate" if physics_sanity(json.loads(outcome.read_text())) else "ok"
    if stall:
        return "starting"
    status = episode / "physics-status.json"
    if not status.is_file():
        return "starting"
    return "starting" if json.loads(status.read_text()).get("phase") == "starting" else "physics"


def case_attempts(layer: Path, case: str, logged: list[dict], allow_running: bool, warnings: list) -> list[dict]:
    dirs = attempt_dirs(layer, case)
    queued = None
    if (allow_running and len(dirs) == len(logged) + 1 and dirs[-1].name == case
            and not any((dirs[-1] / "episode" / f).exists() for f in ("outcome.json", "physics-status.json"))):
        queued, dirs = dirs[-1], dirs[:-1]  # run directory made, waiting for the Kit startup lock (no start line yet)
    aligned = len(dirs) == len(logged)
    if not aligned:
        warnings.append({"case": case, "dirs": len(dirs), "logged_starts": len(logged)})
    out = []
    for i, d in enumerate(dirs):
        log = logged[i] if aligned else {"stall": False, "end": "unknown"}
        if log["end"] is None:  # still running
            if not allow_running:
                raise SystemExit(f"{case}: attempt {d.name} has no end line (layer still running?)")
            out.append({"dir": str(d.relative_to(layer)), "stage": "running", "stall": log["stall"]})
            continue
        out.append({"dir": str(d.relative_to(layer)), "stage": stage_of(d / "episode", log["stall"]),
                    "stall": log["stall"], "end": log["end"] if isinstance(log["end"], dict) else None})
    if queued is not None:
        out.append({"dir": str(queued.relative_to(layer)), "stage": "running", "stall": False})
    return out


def report(layer: Path, manifest: Path, allow_running: bool = False) -> dict:
    meta_eps = json.loads((manifest / "episodes.json").read_text())
    dev = (meta_eps.get("meta") or {}).get("manifest") == "out_of_range_dev"
    family = {g["system_group_id"]: g["system_family_id"]
              for g in json.loads((manifest / "system_groups.json").read_text())["groups"]}
    spec = {e["episode_id"].lower(): e for e in meta_eps["episodes"]}
    status = (layer / "status.log").read_text()
    if "driver done" not in status and not allow_running:
        raise SystemExit("the layer driver has not logged 'driver done'")
    logged = log_attempts(layer / "status.log")
    resamples = json.loads((layer / "resamples.json").read_text()) if (layer / "resamples.json").is_file() else []

    def where(case: str) -> dict:
        e = spec[case.split(RESAMPLE, 1)[0]]
        return {"family": family[e["system_group_id"]], "group": e["system_group_id"],
                "split": "dev" if dev else e["split"]}

    warnings: list = []
    cases = {}
    for case in sorted(set(spec) | {r["resample_id"] for r in resamples}):
        attempts = case_attempts(layer, case, logged.get(case, []), allow_running, warnings)
        if attempts or case in spec:
            cases[case] = {**where(case), "attempts": attempts,
                           "retried": len(attempts) > 1, "final": attempts[-1]["stage"] if attempts else "not run"}

    rows = []
    for r in resamples:
        orig, rs = r["original_case"], r["resample_id"]
        role = r["role"]
        reason = ("seed partner of " + role.removeprefix("pair_partner_of_") if role.startswith("pair_partner_of_")
                  else "retries exhausted" if (r.get("original_physics_sanity") or {}).get("reason") ==
                  "no outcome after retries" else "physics gate")
        rows.append({"resample_id": rs, "original_case": orig, **where(orig), "reason": reason,
                     "gate_detail": r.get("original_physics_sanity"),
                     "original_stages": [a["stage"] for a in cases.get(orig, {}).get("attempts", [])],
                     "rs1_result": cases.get(rs, {}).get("final", "not run")})

    related = {c for c, v in cases.items() if any(a["stage"] in PHYSICS_RELATED for a in v["attempts"])}
    base_related = {c.split(RESAMPLE, 1)[0] for c in related}
    partners = {r["original_case"] for r in rows
                if r["reason"].startswith("seed partner of ") and r["reason"].removeprefix("seed partner of ") in base_related}
    related_rows = sorted(base_related | partners)

    table: dict = defaultdict(lambda: defaultdict(lambda: {"episodes": 0, "retried": 0, "resampled_self": 0,
                                                           "resampled_partner": 0}))
    for case in spec:
        w = where(case)
        cell = table[w["family"]][w["split"]]
        cell["episodes"] += 1
        cell["retried"] += int(case in cases and cases[case]["retried"])
    for r in rows:
        table[r["family"]][r["split"]]["resampled_partner" if r["reason"].startswith("seed") else "resampled_self"] += 1

    return {
        "layer": str(layer), "manifest": str(manifest), "dev_layer": dev, "driver_done": "driver done" in status,
        "cases": cases, "resamples": rows, "by_family_split": {f: dict(s) for f, s in sorted(table.items())},
        "physics_related": [{"case": c, **where(c), "partner_only": c in partners and c not in base_related,
                             "stages": [a["stage"] for a in cases.get(c, {}).get("attempts", [])]}
                            for c in related_rows],
        "sensitivity_drop_test_cases": [c for c in related_rows if where(c)["split"] in TEST_SPLITS],
        "stage_counts": {s: sum(a["stage"] == s for v in cases.values() for a in v["attempts"])
                         for s in ("ok", "gate", "starting", "physics", "running")},
        "warnings": warnings,
    }


def markdown(r: dict) -> str:
    out = [f"# 重跑与重抽报告：{Path(r['layer']).name}", "",
           f"驱动已结束：{'是' if r['driver_done'] else '否（未结束，仅供预览）'}；各阶段尝试次数 {r['stage_counts']}", "",
           "## 按族、按划分", "", "| 族 | 划分 | 回合 | 重跑过 | 重抽（自身失败） | 重抽（种子伙伴） |", "|---|---|---|---|---|---|"]
    for f, splits in r["by_family_split"].items():
        for s, c in sorted(splits.items()):
            out.append(f"| {f} | {s} | {c['episodes']} | {c['retried']} | {c['resampled_self']} | {c['resampled_partner']} |")
    out += ["", "## 每个重抽", "", "| rs1 | 原回合 | 族 | 组 | 划分 | 原因 | 原回合各次尝试 | rs1 结果 |", "|---|---|---|---|---|---|---|---|"]
    for x in r["resamples"]:
        out.append(f"| {x['resample_id']} | {x['original_case']} | {x['family']} | {x['group']} | {x['split']} | "
                   f"{x['reason']} | {' → '.join(x['original_stages'])} | {x['rs1_result']} |")
    out += ["", "## 物理开始后失败（physics / gate）及其种子伙伴：交审稿人判断", "",
            "| 回合 | 族 | 划分 | 仅因伙伴 | 各次尝试 |", "|---|---|---|---|---|"]
    for x in r["physics_related"]:
        out.append(f"| {x['case']} | {x['family']} | {x['split']} | {'是' if x['partner_only'] else ''} | "
                   f"{' → '.join(x['stages'])} |")
    out += ["", f"敏感性分析剔除的测试回合（{len(r['sensitivity_drop_test_cases'])} 个）："
            f"{', '.join(r['sensitivity_drop_test_cases']) or '无'}"]
    if r["warnings"]:
        out += ["", f"注意：{len(r['warnings'])} 个回合的尝试目录数与日志 start 行数不一致，失败阶段只按 physics-status.json 判：",
                ", ".join(w["case"] for w in r["warnings"])]
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layer", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="the layer's system-group manifest directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table", type=Path, help="also write the Chinese markdown table here")
    parser.add_argument("--allow-running", action="store_true", help="preview of a layer that is still running")
    args = parser.parse_args()
    r = report(args.layer, args.manifest, args.allow_running)
    args.output.write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
    if args.table:
        args.table.write_text(markdown(r))
    print(json.dumps({"cases": len(r["cases"]), "resamples": len(r["resamples"]), "physics_related": len(r["physics_related"]),
                      "sensitivity_drop": len(r["sensitivity_drop_test_cases"]), "stages": r["stage_counts"],
                      "warnings": len(r["warnings"])}))


if __name__ == "__main__":
    main()
