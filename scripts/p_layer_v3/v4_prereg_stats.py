"""Hypotheses H1-H3 of the C2 v4 pre-registration (reports/mainline/C2rotor/预注册.md, sections 2-4).

  python scripts/p_layer_v3/v4_prereg_stats.py --runs runs/mainline --reference REF.json --output STATS.json

Reads runs/mainline/V4-<variant>-s<k>/eval-<split>/episodes.jsonl (scripts/mainline_eval.py on the combined
v4 evaluation data) for the variants sim_force (two passes), rounds1, bonly, lastwin (seeds 0-2) and
history1 (seed 0), and the known-rotor references of rotor_reference.py. Error = |believed - true| of
hole C's offset in its u/v axes (mm), q1 unless noted. Main test set: test_system + test_composition at
the 0 % insert query, the test-only prefix-pair extension (layer prefix_pair_ext) excluded; H2 uses every
test prefix pair (base and extension). Wilcoxon signed-rank tests are paired by episode (or pair) and
two-sided; "direction positive" means the mean difference favours the claimed side. Validation is
reported the same way, apart. Numbers only; the verdict text goes in the report.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # p_layer_v3, scripts
from rotor_probe import rotor_geometry  # noqa: E402
from rotor_reference import offsets_uv  # noqa: E402

SEEDS = (0, 1, 2)
VARIANTS = ("sim_force", "rounds1", "bonly", "lastwin")
OPTIONAL = ("bonly",)  # withdrawn (Kunyu 2026-12-12): H1 records its comparison as missing, nothing else changes
QUERY_A, QUERY_C0 = -0.5, 0.0
ALPHA = 0.05


def load(runs: Path, split_names: tuple[str, ...]) -> dict:
    """{(variant, seed): {(episode key, query): row}}."""
    out = {}
    for variant, seeds in [(v, SEEDS) for v in VARIANTS] + [("history1", (0,))]:
        for seed in seeds:
            rows = {}
            for split in split_names:
                path = runs / f"V4-{variant}-s{seed}" / f"eval-{split}" / "episodes.jsonl"
                if not path.exists():
                    continue
                for line in path.read_text().splitlines():
                    row = json.loads(line)
                    rows[(f"{row['system_id']}-{row['episode_id']}", round(row["query_fraction"], 3))] = row
            if rows:
                out[(variant, seed)] = rows
    return out


def err(row: dict, name: str = "q1") -> float:
    return float(np.linalg.norm(np.subtract(row[name]["offset_uv_mm"], row["true_offset_uv_mm"])))


def test(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired two-sided Wilcoxon of a - b; claimed side: a smaller."""
    d = np.asarray(a) - np.asarray(b)
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"n": int(len(d)), "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "mean_diff": float(d.mean()),
            "median_diff": float(np.median(d)), "p": p, "direction_positive": bool(d.mean() < 0)}


def holm(tests: list[dict], family: int | None = None) -> None:
    """Holm step-down; family >= len(tests) keeps a missing test's place (more conservative, never less)."""
    m = max(len(tests), family or 0)
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p"])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * tests[i]["p"]))
        tests[i]["p_holm"] = running


def bootstrap_median(d: np.ndarray, rng, n: int = 10000) -> list[float]:
    d = np.asarray(d)
    meds = np.median(d[rng.integers(0, len(d), (n, len(d)))], axis=1)
    return [float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))]


def ambiguity_direction(geo: dict) -> np.ndarray:
    """Direction of hole C's offset along the rotor motions that leave hole A's offset unchanged."""
    def stacked(x):
        return np.concatenate([offsets_uv(geo, h, x[:2], x[2])[0] for h in ("A", "C")])
    base = stacked(np.zeros(3))
    jac = np.stack([(stacked(e * 1e-4) - base) / 1e-4 for e in np.eye(3)], 1)  # [4, 3]
    null = np.linalg.svd(jac[:2])[2][-1]
    direction = jac[2:] @ null
    return direction / np.linalg.norm(direction)


def spread(row: dict, direction: np.ndarray) -> float:
    """Weighted std of the first-pass hypotheses' C offsets along ``direction`` (mm)."""
    w = np.asarray(row["q0"]["hypothesis_weights"])
    x = np.asarray(row["q0"]["hypothesis_offsets_uv_mm"]) @ direction
    mean = float(w @ x)
    return float(np.sqrt(w @ (x - mean) ** 2))


def analyse(data: dict, references: dict, direction: np.ndarray, rng) -> dict:
    main = data[("sim_force", 0)]
    keys = sorted(k for (k, q), row in main.items() if q == QUERY_C0 and row.get("layer") != "prefix_pair_ext")
    queries = sorted({q for _, q in main})
    result: dict = {"episodes": len(keys)}

    def errors(variant, seed, query=QUERY_C0, name="q1", subset=None):
        return np.asarray([err(data[(variant, seed)][(k, query)], name) for k in (subset or keys)])

    nominal = np.asarray([np.linalg.norm(main[(k, QUERY_C0)]["true_offset_uv_mm"]) for k in keys])
    result["mean_error_mm"] = {"nominal": float(nominal.mean())}
    for (variant, seed) in data:
        result["mean_error_mm"][f"{variant}-s{seed}"] = {f"{q:+.3f}": {"q0": float(errors(variant, seed, q, "q0").mean()),
                                                                     "q1": float(errors(variant, seed, q).mean())}
                                                       for q in queries}
    ref = [references[k] for k in keys]
    result["references_mean_error_mm"] = {name: float(np.mean([r[f"{name}_error_mm"] for r in ref]))
                                          for name in ("bayes_a", "ls_true", "ls_noisy")}
    result["reference_geometry_check_max_mm"] = float(max(
        np.linalg.norm(np.subtract(r["true_c_uv_mm"], main[(k, QUERY_C0)]["true_offset_uv_mm"])) for k, r in zip(keys, ref)))

    # H1: the two-pass model against the nominal hole, hole B only and the last window, per seed (Holm over 3)
    # A missing comparison stays in the Holm family size (3), so dropping it never makes the others easier.
    h1 = {}
    for seed in SEEDS:
        main_err = errors("sim_force", seed)
        names = [n for n in ("nominal", "bonly", "lastwin") if n == "nominal" or (n, seed) in data]
        tests = [test(main_err, nominal if n == "nominal" else errors(n, seed)) for n in names]
        holm(tests, family=3)
        h1[f"s{seed}"] = dict(zip(names, tests))
    done = [t for s in SEEDS for t in h1[f"s{s}"].values()]
    h1["missing_comparisons"] = [f"{n}-s{s}" for s in SEEDS for n in ("bonly", "lastwin") if n not in h1[f"s{s}"]]
    h1["passed"] = None if h1["missing_comparisons"] else all(t["direction_positive"] and t["p_holm"] < ALPHA for t in done)
    h1["passed_on_available"] = all(t["direction_positive"] and t["p_holm"] < ALPHA for t in done)
    h1["all_directions_positive"] = all(t["direction_positive"] for t in done)
    result["H1"] = h1

    # H2: prefix pairs (every test pair, base and extension)
    pairs = defaultdict(list)
    for (k, q), row in main.items():
        if q == QUERY_C0:
            for pid in row["pair_ids"]:
                if pid.endswith("-pair-prefix"):
                    pairs[pid].append(k)
    pairs = {pid: sorted(ks) for pid, ks in pairs.items() if len(ks) == 2}
    h2 = {"pairs": len(pairs)}

    def pair_stats(variant, seed):
        rows = data[(variant, seed)]
        out = {"sep_a": [], "sep_c0": [], "diff_error_c0": [], "true_sep_c0": [], "diff_error_c0_q0": []}
        for k1, k2 in pairs.values():
            def believed(k, q, name="q1"):
                return np.asarray(rows[(k, q)][name]["offset_uv_mm"])
            truth = np.subtract(rows[(k1, QUERY_C0)]["true_offset_uv_mm"], rows[(k2, QUERY_C0)]["true_offset_uv_mm"])
            out["sep_a"].append(float(np.linalg.norm(believed(k1, QUERY_A) - believed(k2, QUERY_A))))
            out["sep_c0"].append(float(np.linalg.norm(believed(k1, QUERY_C0) - believed(k2, QUERY_C0))))
            out["diff_error_c0"].append(float(np.linalg.norm(believed(k1, QUERY_C0) - believed(k2, QUERY_C0) - truth)))
            out["diff_error_c0_q0"].append(float(np.linalg.norm(believed(k1, QUERY_C0, "q0") - believed(k2, QUERY_C0, "q0") - truth)))
            out["true_sep_c0"].append(float(np.linalg.norm(truth)))
        return {key: np.asarray(v) for key, v in out.items()}

    if pairs:
        for seed in SEEDS:
            s = pair_stats("sim_force", seed)
            h2a = {"mean_sep_a_mm": float(s["sep_a"].mean()), "vs_c0": test(s["sep_a"], s["sep_c0"])}
            h2a["passed"] = h2a["mean_sep_a_mm"] <= 0.25 and h2a["vs_c0"]["direction_positive"] and h2a["vs_c0"]["p"] < ALPHA
            h2b = {"mean_diff_error_mm": float(s["diff_error_c0"].mean()), "mean_true_sep_mm": float(s["true_sep_c0"].mean()),
                   "vs_true_sep": test(s["diff_error_c0"], s["true_sep_c0"])}
            h2b["passed"] = (h2b["mean_diff_error_mm"] <= 0.5 * h2b["mean_true_sep_mm"] and
                             h2b["vs_true_sep"]["direction_positive"] and h2b["vs_true_sep"]["p"] < ALPHA)
            one = pair_stats("rounds1", seed)
            h2[f"s{seed}"] = {"H2a": h2a, "H2b": h2b, "secondary_two_vs_one_diff_error": test(s["diff_error_c0"], one["diff_error_c0"]),
                              "secondary_q0_diff_error_mm": float(s["diff_error_c0_q0"].mean())}
        h2["passed"] = all(h2[f"s{s}"][h]["passed"] for s in SEEDS for h in ("H2a", "H2b"))
    result["H2"] = h2

    # H3: two passes against one pass, per seed and pooled over seeds
    h3 = {}
    two = np.stack([errors("sim_force", s) for s in SEEDS])
    one = np.stack([errors("rounds1", s) for s in SEEDS])
    for i, seed in enumerate(SEEDS):
        h3[f"s{seed}"] = {**test(two[i], one[i]), "median_diff_ci95": bootstrap_median(two[i] - one[i], rng)}
    h3["pooled"] = {**test(two.mean(0), one.mean(0)), "median_diff_ci95": bootstrap_median(two.mean(0) - one.mean(0), rng)}
    directions = [h3[f"s{s}"]["direction_positive"] for s in SEEDS]
    significant = sum(h3[f"s{s}"]["direction_positive"] and h3[f"s{s}"]["p"] < ALPHA for s in SEEDS)
    pooled_ok = h3["pooled"]["direction_positive"] and h3["pooled"]["p"] < ALPHA
    if all(directions) and significant >= 2 and pooled_ok:
        h3["verdict"] = "supported"
    elif all(directions) or pooled_ok:
        h3["verdict"] = "partly supported"
    else:
        h3["verdict"] = "not supported"
    # secondary: gain against the reread demand, q0 -> q1, first-pass spread along A's ambiguity
    demand = np.asarray([references[k]["demand_mm"] for k in keys])
    gain = one.mean(0) - two.mean(0)
    rho = spearmanr(gain, demand)
    h3["secondary_gain_vs_demand_spearman"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
    h3["secondary_q0_to_q1_mm"] = {f"s{s}": [float(errors("sim_force", s, name="q0").mean()), float(two[i].mean())]
                                   for i, s in enumerate(SEEDS)}
    h3["secondary_first_pass_spread_mm"] = {
        f"s{s}": {f"{q:+.3f}": float(np.mean([spread(data[("sim_force", s)][(k, q)], direction) for k in keys]))
                  for q in (QUERY_A, QUERY_C0)} for s in SEEDS}
    result["H3"] = h3

    # descriptive splits: hole-diameter family and test split
    by = defaultdict(list)
    for i, k in enumerate(keys):
        row = main[(k, QUERY_C0)]
        by[f"family-{row.get('family')}"].append(i)
        by[f"layer-{row.get('layer')}"].append(i)
    result["by_subset_mean_error_mm"] = {
        name: {"n": len(idx), "nominal": float(nominal[idx].mean()), "two": float(two[:, idx].mean()), "one": float(one[:, idx].mean()),
               **({"bonly": float(np.mean([errors("bonly", s)[idx] for s in SEEDS]))}
                  if all(("bonly", s) in data for s in SEEDS) else {}),
               "lastwin": float(np.mean([errors("lastwin", s)[idx] for s in SEEDS]))}
        for name, idx in sorted(by.items())}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()
    reference = {r["episode_id"]: r for r in json.loads(args.reference.read_text())["episodes"]}
    direction = ambiguity_direction(rotor_geometry())
    rng = np.random.default_rng(args.seed)
    out = {"ambiguity_direction_c_uv": direction.tolist()}
    for name, splits in (("test", ("test_system", "test_composition")), ("val", ("val",))):
        data = load(args.runs, splits)
        missing = [f"{v}-s{s}" for v in VARIANTS for s in SEEDS if (v, s) not in data]
        if any(not m.startswith(OPTIONAL) for m in missing):
            out[name] = {"missing_runs": missing}
            continue
        out[name] = {"missing_runs": missing, **analyse(data, reference, direction, rng)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    for name in ("test", "val"):
        part = out.get(name, {})
        if "H3" in part:
            print(name, "H1", part["H1"]["passed"], "H2", part["H2"].get("passed"), "H3", part["H3"]["verdict"])
        else:
            print(name, part)


if __name__ == "__main__":
    main()
