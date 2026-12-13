"""Summarize the v4 scaling curve (scripts/mainline_v4scale.sh): hole C error at the 0 % query.

  python configs/labutopia/v4scale/scale_table.py --runs runs/mainline --order RUN ... --output OUT.json \
      [--scaletest [--tags TAG ...] [--expect-episodes N] [--registered-missing RUN ...]]

Per run, from eval-<tag>/episodes.jsonl at query fraction 0 (after holes A and B, before C), q1:
  err        mean |believed - true| hole offset, mm (= summary hole_error_mm at 0.00): the primary metric
  bias       the run's mean 2-D offset error on val
  debiased   val: err after removing that val bias (in-sample, descriptive);
             scaletest: err after removing the VAL bias (never the test set's own mean; reviewer M1),
             descriptive only, not a criterion
  best_step  the step of best.pt (lowest validation loss among validation-*.json), and steps done
Without --scaletest only val is read (before UNBLIND_TEST; reviewer F1).

With --scaletest (the fresh test episodes of every --tags evaluation pooled: the 90 of the 6 v4 test
groups, plus the 90 of the 6 new unseen groups when scalenew-system is given), C4 pre-registration
(team-20261212/design/C4scale-预注册-草稿.md):
  primary (two-pass arm only): seed-mean err at 6 / 12 / 24 systems and whether it decreases;
    24 vs 6 at the episode level: per episode the mean err over the seeds of each cell, the difference
    (6 minus 24, positive = 24 better), one-sided Wilcoxon signed-rank, and a 95 % interval of the mean
    difference by a bootstrap clustered on test groups (groups with replacement, then episodes within
    each drawn group; 10000 draws, seed 0) (reviewer M2);
  descriptive: the same for 12 vs 6 and 24 vs 12; arm differences twopass-onepass (not compute-matched)
    and twopass-loop (same parameters and forward passes; auxiliary to C2 only) per size; every cell
    per test group, and the number of test groups whose mean difference is positive.
Completeness (reviewer 审-design-A2 R2): every run of the pre-registered seeds (6 systems s0-s4, 12 and 24
systems s0-s2) must have exactly --expect-episodes scale-test episodes, the same ones for every run. A
run that does not is left out of all comparisons and listed under "missing"; if any of these is not
named by --registered-missing (missing by the pre-registration's rules), criterion_met is null.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

V4_REUSED = {"V4-sim_force": "twopass", "V4-rounds1": "onepass"}
SCALETEST = ("scaletest-system", "scaletest-composition")
BOOT_DRAWS, BOOT_SEED = 10000, 0
PREREG_SEEDS = {6: range(5), 12: range(3), 24: range(3)}  # C4 pre-registration section 2
ARMS = ("twopass", "onepass", "loop")


def run_name(arm: str, n: int, seed: int) -> str:
    reused = {v: k for k, v in V4_REUSED.items()}
    return f"{reused[arm]}-s{seed}" if n == 24 and arm in reused else f"V4S-{arm}-n{n}-s{seed}"


def cell_of(run: str) -> tuple[str, int, int]:
    m = re.fullmatch(r"V4S-(\w+)-n(\d+)-s(\d+)", run)
    if m:
        return m[1], int(m[2]), int(m[3])
    m = re.fullmatch(r"(V4-\w+)-s(\d+)", run)
    if m and m[1] in V4_REUSED:
        return V4_REUSED[m[1]], 24, int(m[2])
    raise ValueError(f"not a scaling-curve run: {run}")


def rows_at_zero(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if any(not r["system_id"].startswith("v4-") for r in rows):  # reviewer C-8: never read v5 (or other) episodes here
        raise SystemExit(f"{path}: not a v4 evaluation")
    return [r for r in rows if abs(r["query_fraction"]) < 1e-9]


def offset_errors(rows: list[dict], q: str = "q1") -> tuple[np.ndarray, list[tuple[str, str]]]:
    diff = np.array([r[q]["offset_uv_mm"] for r in rows]) - np.array([r["true_offset_uv_mm"] for r in rows])
    return diff, [(r["system_id"], r["episode_id"]) for r in rows]


def best_step(run_dir: Path) -> dict:
    losses = []
    for f in run_dir.glob("validation-*.json"):
        loss = json.loads(f.read_text()).get("loss")
        if isinstance(loss, (int, float)):
            losses.append((float(loss), int(f.stem.split("-")[1])))
    if not losses:
        return {"best_step": None, "last_validation_step": None}
    return {"best_step": min(losses)[1], "last_validation_step": max(s for _, s in losses)}


def run_record(runs: Path, run: str, scaletest: bool, tags: tuple[str, ...] = SCALETEST) -> dict:
    arm, n, seed = cell_of(run)
    rec = {"arm": arm, "systems": n, "seed": seed, **best_step(runs / run)}
    val = rows_at_zero(runs / run / "eval-val" / "episodes.jsonl")
    bias = None
    if val:
        diff, _ = offset_errors(val)
        bias = diff.mean(0)
        rec["val"] = {"episodes": len(val), "err": float(np.linalg.norm(diff, axis=1).mean()),
                      "debiased_in_sample": float(np.linalg.norm(diff - bias, axis=1).mean()),
                      "bias": bias.tolist()}
    if scaletest:
        rows = []
        for tag in tags:
            rows += rows_at_zero(runs / run / f"eval-{tag}" / "episodes.jsonl") or []
        if rows:
            diff, keys = offset_errors(rows)
            err = np.linalg.norm(diff, axis=1)
            rec["scaletest"] = {
                "episodes": len(rows), "err": float(err.mean()),
                "debiased_with_val_bias": None if bias is None else float(np.linalg.norm(diff - bias, axis=1).mean()),
                "by_group": {g: float(err[[k[0] == g for k in keys]].mean()) for g in sorted({k[0] for k in keys})},
                "per_episode": {f"{g}/{e}": float(x) for (g, e), x in zip(keys, err)}}
    return rec


def mean_sd(values: list[float]) -> dict:
    v = np.asarray(values, dtype=float)
    return {"seeds": len(v), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None}


def seed_mean_per_episode(recs: list[dict]) -> dict[str, float]:
    keys = set.intersection(*(set(r["scaletest"]["per_episode"]) for r in recs))
    return {k: float(np.mean([r["scaletest"]["per_episode"][k] for r in recs])) for k in sorted(keys)}


def cluster_boot(diff: dict[str, float], draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> list[float]:
    """95 % interval of the mean of per-episode differences, resampling test groups, then episodes."""
    groups: dict[str, list[float]] = {}
    for key, d in diff.items():
        groups.setdefault(key.split("/")[0], []).append(d)
    names, rng, means = sorted(groups), np.random.default_rng(seed), []
    for _ in range(draws):
        picked = [groups[names[i]] for i in rng.integers(0, len(names), len(names))]
        means.append(np.mean(np.concatenate([rng.choice(g, len(g)) for g in picked])))
    return np.percentile(means, [2.5, 97.5]).tolist()


def compare(small: list[dict], large: list[dict]) -> dict:
    """Episode-level comparison of two cells: d = err(small) - err(large), seed means per episode."""
    from scipy.stats import wilcoxon

    a, b = seed_mean_per_episode(small), seed_mean_per_episode(large)
    common = sorted(set(a) & set(b))
    diff = {k: a[k] - b[k] for k in common}
    d = np.array(list(diff.values()))
    groups = {g: float(np.mean([v for k, v in diff.items() if k.startswith(g + "/")]))
              for g in sorted({k.split("/")[0] for k in diff})}
    return {"episodes": len(d), "mean_difference_mm": float(d.mean()),
            "wilcoxon_one_sided_p": float(wilcoxon(d, alternative="greater").pvalue),
            "cluster_bootstrap_95": cluster_boot(diff),
            "by_group": groups, "groups_positive": f"{sum(v > 0 for v in groups.values())}/{len(groups)}"}


def incomplete(runs: dict[str, dict], arms: tuple[str, ...], expect: int) -> dict[str, str]:
    """Pre-registered runs of these arms without exactly the expected scale-test episodes (reviewer R2)."""
    reference, missing = None, {}
    for arm in arms:
        for n, seeds in PREREG_SEEDS.items():
            for seed in seeds:
                name = run_name(arm, n, seed)
                st = runs.get(name, {}).get("scaletest")
                if name not in runs:
                    missing[name] = "not in --order"
                elif st is None:
                    missing[name] = "no scale-test evaluation"
                elif st["episodes"] != expect:
                    missing[name] = f"{st['episodes']} of {expect} scale-test episodes"
                elif reference is None:
                    reference = set(st["per_episode"])
                elif set(st["per_episode"]) != reference:
                    missing[name] = "scale-test episodes differ from the other runs"
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--order", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scaletest", action="store_true", help="read the scale test (only after UNBLIND_TEST)")
    parser.add_argument("--tags", nargs="+", default=list(SCALETEST), help="scale-test evaluations (eval-<tag>) pooled")
    parser.add_argument("--expect-episodes", type=int, default=90, help="scale-test episodes every run must have")
    parser.add_argument("--registered-missing", nargs="*", default=[], help="runs missing by the pre-registration's rules")
    args = parser.parse_args()
    runs = {run: run_record(args.runs, run, args.scaletest, tuple(args.tags)) for run in args.order}
    cells: dict[str, dict] = {}
    for r in runs.values():
        cells.setdefault(f"{r['arm']}-n{r['systems']}", []).append(r)
    table = {}
    for key, recs in sorted(cells.items()):
        row = {"best_step": [r["best_step"] for r in recs]}
        if all("val" in r for r in recs):
            row["val_err"] = mean_sd([r["val"]["err"] for r in recs])
        if all("scaletest" in r for r in recs):
            row["scaletest_err"] = mean_sd([r["scaletest"]["err"] for r in recs])
            row["scaletest_debiased_with_val_bias"] = mean_sd([r["scaletest"]["debiased_with_val_bias"] for r in recs])
            row["scaletest_by_group"] = {g: float(np.mean([r["scaletest"]["by_group"][g] for r in recs]))
                                         for g in recs[0]["scaletest"]["by_group"]}
        table[key] = row
    out = {"cells": table, "runs": {k: {kk: vv for kk, vv in v.items() if kk != "scaletest"} |
                                    ({"scaletest": {kk: vv for kk, vv in v["scaletest"].items() if kk != "per_episode"}}
                                     if "scaletest" in v else {}) for k, v in runs.items()}}
    if args.scaletest:
        missing = incomplete(runs, ARMS, args.expect_episodes)
        primary_missing = {k: v for k, v in incomplete(runs, ("twopass",), args.expect_episodes).items()}
        unregistered = sorted(set(primary_missing) - set(args.registered_missing))
        out["completeness"] = {"expect_episodes": args.expect_episodes, "tags": args.tags, "missing": missing,
                               "registered_missing": sorted(args.registered_missing),
                               "unregistered_missing_primary": unregistered}
        bad = set(missing)

        def ready(arm: str, n: int) -> list[dict] | None:
            recs = [r for r in cells.get(f"{arm}-n{n}", []) if run_name(arm, n, r["seed"]) not in bad and "scaletest" in r]
            return recs or None
        two = {n: ready("twopass", n) for n in (6, 12, 24)}
        if all(two.values()):
            means = {n: float(np.mean([r["scaletest"]["err"] for r in two[n]])) for n in (6, 12, 24)}
            primary = compare(two[6], two[24])
            out["primary"] = {"twopass_seed_mean_err": means, "decreasing": means[6] > means[12] > means[24],
                              "24_vs_6": primary,
                              "seeds": {n: sorted(r["seed"] for r in two[n]) for n in (6, 12, 24)},
                              "criterion_met": None if unregistered else
                              bool(means[6] > means[12] > means[24] and primary["wilcoxon_one_sided_p"] < 0.05
                                   and primary["cluster_bootstrap_95"][0] > 0)}
        else:
            out["primary"] = {"criterion_met": None, "reason": "a two-pass cell has no complete run"}
        # descriptive 12 vs 6 and 24 vs 12 (pre-registration section 5), whether or not the primary can be computed,
        # only when both cells have complete runs (pre-registration 8.2 item 2: they were in the else branch only)
        for small, large in ((6, 12), (12, 24)):
            if two[small] and two[large]:
                out.setdefault("descriptive", {})[f"twopass_{large}_vs_{small}"] = compare(two[small], two[large])
        for other in ("onepass", "loop"):
            for n in (6, 12, 24):
                a, b = ready("twopass", n), ready(other, n)
                if a and b:  # d = other - twopass, positive = two passes better
                    out.setdefault("descriptive", {})[f"{other}_minus_twopass_n{n}"] = {
                        **compare(b, a), "note": "not compute-matched (descriptive)" if other == "onepass"
                        else "same parameters and forward passes; auxiliary to C2 only"}
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    for key, row in table.items():
        line = f"{key:16s} best_step {row['best_step']}"
        if "val_err" in row:
            line += f" val {row['val_err']['mean']:.3f}"
        if "scaletest_err" in row:
            line += f" scaletest {row['scaletest_err']['mean']:.3f}"
        print(line)
    if "completeness" in out and out["completeness"]["missing"]:
        print("missing", json.dumps(out["completeness"]["missing"]))
    if "24_vs_6" in out.get("primary", {}):
        print("primary", json.dumps({k: v for k, v in out["primary"].items() if k != "24_vs_6"}),
              "24_vs_6", {k: out["primary"]["24_vs_6"][k] for k in ("mean_difference_mm", "wilcoxon_one_sided_p", "cluster_bootstrap_95")})


if __name__ == "__main__":
    main()
