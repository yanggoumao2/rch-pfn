"""V5 statistics table: H-C2a, H-C2b (K curve) and gate P2, as pre-registered (reads results only).

  python scripts/v5_stats.py --runs runs/mainline --output reports/mainline/V5/stats

Inputs (scripts/mainline_v5.sh writes them; nothing is evaluated here): runs/mainline/V5-<arm>-s<i>/eval-<tag>/
episodes.jsonl from scripts/mainline_eval.py. Writes stats.json and stats.md. Rules (reviewer/论点2证法草稿.md
section 3 with the V5 pre-registration's revisions; fixed before unblinding, design 2026-12-12):

Primary metric: out-of-range test set (eval-test-ood), insert query 0 % (after B), hole C error in mm =
|q1.offset_uv_mm - true_offset_uv_mm| (2-D norm of the final belief's weighted mean). Episodes pair by
(system_id, episode_id). Seed indices pair only in the per-seed tests (criterion 1); every interval resamples
the seeds of each arm on their own (rule a below).

H-C2a: M against O1, O2, O3, O4, O4b (5 comparisons). Per comparison:
  1. per seed, two-sided paired Wilcoxon signed-rank test; at least n_seeds - 1 seeds with M better
     (mean difference > 0) and no seed significantly worse (p < 0.05 with M worse);
  2. merged test: per episode the seed-mean error, two-sided paired Wilcoxon; Holm over the 5 merged p values,
     family alpha 0.05 (the strictest step is 0.01, z 2.576 of the sample-size rule); adjusted p < 0.05;
  3. effect: 1 - mean(M) / mean(control) >= 0.08 (the 8 % threshold, pending Kunyu: MIN_EFFECT).
  pass = all three for all 5; otherwise partial / no, with the comparisons that fail listed. The verdict is the
  pre-registered tests (Holm, 8 %) alone: the bootstrap interval reports the effect size only. Where they
  disagree (Holm significant but the interval's lower bound <= 0, or not significant but > 0) the test
  decides and stats.md marks the comparison (reviewer, 审-design-v5统计口径.md, point 3).
  Bootstrap (every interval here; lead and reviewer 2026-12-12, before any data), fixed:
  (a) two levels, groups x seeds: each draw resamples the system groups with replacement, the SAME drawn groups
      for both arms (paired comparison; all episodes of a drawn group, as often as it is drawn), then the seeds
      of EACH arm with replacement on their own (no pairing of seed indices across arms: s0 of M and s0 of O1
      have nothing in common);
  (b) percentile interval (not BCa), 10000 draws, rng 20261212. With 5 seeds the seed level slightly
      underestimates the variance (about x 4/5, and discrete), so the group-only interval of the seed means
      (seeds averaged first, then groups resampled) is reported next to it as a reference; conclusions in the
      text use the two-level interval. Clustering by group matches the design effect 1.9 of the sample size.
  Reported, not judged: debiased error (minus the model's mean in-range validation bias), the in-range test
  set, and the wide-prior sensitivity Mwide against O1-O3 (decides the reading of "M beats O1-O3").
H-C2b: eval-test-ood-k, K in {1,3,5,9,17,33}, error k_err_mm (mean over the candidate / dropout seeds).
  Per run and episode the least-squares slope of error on log2 K; per episode the seed mean. Criteria: M's
  slope interval (cluster bootstrap) upper bound < 0; mean error at K 33 <= at K 9 for M; slope difference
  M - O4b upper bound < 0 (primary control, pre-registration line 163). M - O4 (second control) and M - O5 are
  reported with the same test, not judged.
P2 (gate): in-range validation (eval-val), query 0 %: O1 against B-only (B-only is O1 with hole A's history cut,
  nothing else: tests/test_v5_groups_configs.py; lead 2026-12-12); O1's seed-mean error smaller and the merged
  paired Wilcoxon p < 0.05. M against B-only is reported only (it mixes in the structural difference); stats.md
  states whether its direction agrees with O1's (the reviewer's condition for saying M merges both holes too).
MIN_EFFECT 0.08: the 8 % threshold, pending Kunyu's confirmation (pre-registration section 9).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

FRACTION = 0.0
CONTROLS = ("O1", "O2", "O3", "O4", "O4b")
FAMILY_ALPHA, SEED_ALPHA, P2_ALPHA = 0.05, 0.05, 0.05
MIN_EFFECT = 0.08  # 8 %: pending Kunyu's confirmation
DRAWS, RNG_SEED = 10000, 20261212
KS = (1, 3, 5, 9, 17, 33)


def load(runs: Path, arm: str, tag: str) -> dict[int, dict[tuple[str, str], dict]]:
    """seed index -> {(system_id, episode_id): row at the 0 % query} for every V5-<arm>-s<i> with that evaluation."""
    out = {}
    for run in sorted(runs.glob(f"V5-{arm}-s*")):
        suffix = run.name.rsplit("-s", 1)[-1]
        path = run / f"eval-{tag}" / "episodes.jsonl"
        if not suffix.isdigit() or not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        out[int(suffix)] = {(r["system_id"], r["episode_id"]): r for r in rows
                            if abs(float(r["query_fraction"]) - FRACTION) < 1e-9}
    return out


def error(row: dict, bias=(0.0, 0.0)) -> float:
    uv = np.subtract(row["q1"]["offset_uv_mm"], bias)
    return float(np.linalg.norm(uv - np.asarray(row["true_offset_uv_mm"])))


def matrix(runs: dict, keys: list, value) -> np.ndarray:
    """[seeds, episodes] of value(row), seeds in index order."""
    return np.array([[value(runs[s][k]) for k in keys] for s in sorted(runs)], dtype=float)


def common(*arms: dict) -> list:
    keys = None
    for arm in arms:
        for rows in arm.values():
            keys = set(rows) if keys is None else keys & set(rows)
    return sorted(keys or [])


def p_wilcoxon(diff: np.ndarray) -> float:
    if np.allclose(diff, 0):
        return 1.0
    return float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    order = sorted(pvalues, key=pvalues.get)
    m, running, out = len(order), 0.0, {}
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        out[name] = running
    return out


def _members(groups: list) -> list[np.ndarray]:
    names = sorted(set(groups))
    return [np.array([i for i, g in enumerate(groups) if g == name]) for name in names]


def bootstrap(a: np.ndarray, b: np.ndarray, groups: list, draws: int = DRAWS, seed: int = RNG_SEED) -> list[float]:
    """95 % percentile interval of mean over episodes of (seed-mean a - seed-mean b); a, b [seeds, episodes],
    groups[i] = the system group of episode i. Rule (a): the same resampled groups for both arms, the seeds of
    each arm resampled on their own."""
    rng = np.random.default_rng(seed)
    members = _members(groups)
    stats = np.empty(draws)
    for d in range(draws):
        e = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        sa = rng.integers(0, a.shape[0], a.shape[0])
        sb = rng.integers(0, b.shape[0], b.shape[0])
        stats[d] = (a[sa][:, e].mean(0) - b[sb][:, e].mean(0)).mean()
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def bootstrap_groups_only(a: np.ndarray, b: np.ndarray, groups: list, draws: int = DRAWS,
                          seed: int = RNG_SEED) -> list[float]:
    """Reference interval, rule (b): seeds averaged first, then only the groups resampled (percentile)."""
    rng = np.random.default_rng(seed)
    members = _members(groups)
    diff = a.mean(0) - b.mean(0)
    stats = np.array([diff[np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])].mean()
                      for _ in range(draws)])
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def compare(m: dict, c: dict, value, draws: int) -> dict:
    """M against one control: per-seed tests (seed indices paired), merged test, effect and intervals (control - M)."""
    seeds = sorted(set(m) & set(c))
    keys = common({s: m[s] for s in seeds}, {s: c[s] for s in seeds})
    if len(seeds) < 1 or len(keys) < 2:
        return {"seeds": seeds, "episodes": len(keys), "missing": True}
    em, ec = matrix({s: m[s] for s in seeds}, keys, value), matrix({s: c[s] for s in seeds}, keys, value)
    per_seed = []
    for i, s in enumerate(seeds):
        d = ec[i] - em[i]
        per_seed.append({"seed": s, "mean_diff_mm": float(d.mean()), "p": p_wilcoxon(d)})
    merged = ec.mean(0) - em.mean(0)
    return {"seeds": seeds, "episodes": len(keys), "m_mm": float(em.mean()), "control_mm": float(ec.mean()),
            "reduction": float(1 - em.mean() / ec.mean()), "per_seed": per_seed, "p_merged": p_wilcoxon(merged),
            "interval95_control_minus_m": bootstrap(ec, em, [k[0] for k in keys], draws),
            "interval95_groups_only": bootstrap_groups_only(ec, em, [k[0] for k in keys], draws)}


def judge(v: dict, better: int, worse: list) -> dict:
    """Pre-registered criteria of one H-C2a comparison; the interval is reported, and only flagged when it
    disagrees with the Holm test (the test decides)."""
    n = len(v["seeds"])
    v["criteria"] = {"1_direction": n >= 2 and better >= n - 1 and not worse,
                     "2_merged_holm": v["p_holm"] < FAMILY_ALPHA,
                     "3_effect": v["reduction"] >= MIN_EFFECT}
    v["seeds_m_better"], v["seeds_m_significantly_worse"] = better, worse
    v["interval_disagrees_with_test"] = v["criteria"]["2_merged_holm"] != (v["interval95_control_minus_m"][0] > 0)
    v["pass"] = all(v["criteria"].values())
    return v


def hc2a(runs: Path, draws: int) -> dict:
    m = load(runs, "M", "test-ood")
    out = {"comparisons": {}}
    for c in CONTROLS:
        out["comparisons"][c] = compare(m, load(runs, c, "test-ood"), error, draws)
    failing = []
    present = {c: v for c, v in out["comparisons"].items() if not v.get("missing")}
    adjusted = holm({c: v["p_merged"] for c, v in present.items()}) if present else {}
    for c, v in out["comparisons"].items():
        if v.get("missing"):
            v.update({"pass": False, "criteria": {}})
            failing.append(c)
            continue
        better = sum(s["mean_diff_mm"] > 0 for s in v["per_seed"])
        worse = [s["seed"] for s in v["per_seed"] if s["mean_diff_mm"] < 0 and s["p"] < SEED_ALPHA]
        v["p_holm"] = adjusted[c]
        judge(v, better, worse)
        if not v["pass"]:
            failing.append(c)
    strongest = min(present, key=lambda c: present[c]["control_mm"]) if present else None
    out.update({"strongest_control": strongest, "failing": failing,
                "verdict": "pass" if not failing else "no" if len(failing) == len(CONTROLS) else "partial"})
    # reported only: debiased errors, in-range test, wide-prior sensitivity
    out["debiased_mm"] = {}
    for arm in ("M", *CONTROLS):
        val, test = load(runs, arm, "val"), load(runs, arm, "test-ood")
        vals = []
        for s in sorted(set(val) & set(test)):
            bias = np.mean([np.subtract(r["q1"]["offset_uv_mm"], r["true_offset_uv_mm"]) for r in val[s].values()], 0)
            vals.append(np.mean([error(r, bias) for r in test[s].values()]))
        out["debiased_mm"][arm] = float(np.mean(vals)) if vals else None
    m_in = load(runs, "M", "test-inrange")
    out["in_range"] = {c: {k: v for k, v in compare(m_in, load(runs, c, "test-inrange"), error, draws).items()
                           if k in ("m_mm", "control_mm", "reduction", "p_merged", "episodes", "seeds", "missing")}
                       for c in CONTROLS} if m_in else {}
    wide = load(runs, "Mwide", "test-ood")
    out["wide_prior"] = {c: {k: v for k, v in compare(wide, load(runs, c, "test-ood"), error, draws).items()
                             if k in ("m_mm", "control_mm", "reduction", "p_merged", "episodes", "seeds", "missing")}
                         for c in ("O1", "O2", "O3")} if wide else {}
    return out


def slopes(runs: dict, keys: list) -> np.ndarray:
    """[seeds, episodes] least-squares slope of k_err_mm on log2 K."""
    x = np.log2(KS)
    return np.array([[np.polyfit(x, [runs[s][k]["k_err_mm"][str(kk)] for kk in KS], 1)[0] for k in keys]
                     for s in sorted(runs)])


def hc2b(runs: Path, draws: int) -> dict:
    arms = {a: load(runs, a, "test-ood-k") for a in ("M", "O4b", "O4", "O5")}
    if not arms["M"]:
        return {"verdict": None, "note": "no eval-test-ood-k for M"}
    keys = common(*[v for v in arms.values() if v])
    sm = slopes(arms["M"], keys)
    err = {k: float(np.mean([[arms["M"][s][e]["k_err_mm"][str(k)] for e in keys] for s in arms["M"]])) for k in KS}
    groups = [k[0] for k in keys]
    zero = np.zeros((1, sm.shape[1]))
    m_int = bootstrap(sm, zero, groups, draws)
    out = {"episodes": len(keys), "m_error_by_k_mm": err, "m_slope_mm_per_doubling": float(sm.mean()),
           "m_slope_interval95": m_int, "m_slope_interval95_groups_only": bootstrap_groups_only(sm, zero, groups, draws),
           "differences": {}}
    for c in ("O4b", "O4", "O5"):
        if not arms[c]:
            continue
        sc = slopes(arms[c], keys)
        iv = bootstrap(sm, sc, groups, draws)
        out["differences"][c] = {"control_slope": float(sc.mean()), "m_minus_control": float(sm.mean(0).mean() - sc.mean(0).mean()),
                                 "interval95": iv, "interval95_groups_only": bootstrap_groups_only(sm, sc, groups, draws),
                                 "upper_below_zero": iv[1] < 0}
    crit = {"m_slope_upper_below_zero": m_int[1] < 0, "k33_not_above_k9": err[33] <= err[9],
            "m_minus_o4b_upper_below_zero": out["differences"].get("O4b", {}).get("upper_below_zero", False)}
    out["criteria"] = crit
    out["verdict"] = "pass" if all(crit.values()) else "no"
    return out


def p2(runs: Path) -> dict:
    b = load(runs, "Bonly", "val")
    out = {}
    for arm in ("M", "O1"):
        a = load(runs, arm, "val")
        if not a or not b:
            continue
        keys = common(a, b)
        ea, eb = matrix(a, keys, error).mean(0), matrix(b, keys, error).mean(0)
        out[arm] = {"episodes": len(keys), "seeds": sorted(a), "bonly_seeds": sorted(b), "model_mm": float(ea.mean()),
                    "bonly_mm": float(eb.mean()), "p_merged": p_wilcoxon(eb - ea)}
        out[arm]["pass"] = out[arm]["model_mm"] < out[arm]["bonly_mm"] and out[arm]["p_merged"] < P2_ALPHA
    out["gate"] = out.get("O1", {}).get("pass")  # O1 against B-only decides; M against B-only is reference
    if "O1" in out and "M" in out:  # does M's reference result point the same way as O1's (both below B-only)?
        out["m_direction_agrees"] = (out["M"]["model_mm"] < out["M"]["bonly_mm"]) == (out["O1"]["model_mm"] < out["O1"]["bonly_mm"])
    return out


def markdown(s: dict) -> str:
    a = s["H-C2a"]
    lines = ["# V5 统计表（scripts/v5_stats.py 生成，只读结果）", "",
             f"H-C2a 判定：**{a['verdict']}**；最强对照 {a['strongest_control']}；未通过：{', '.join(a['failing']) or '无'}", "",
             "判定只按预注册的检验（Holm、8%）；自助区间只报效应量，与检验不一致处标 ⚠，以检验为准。", "",
             "| 对照 | M (mm) | 对照 (mm) | 降低 | 种子 M 更好 | 合并 p | Holm p | 95% 区间（两层，对照−M） | 参照区间（仅按组） | 1 | 2 | 3 | 通过 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, v in a["comparisons"].items():
        if v.get("missing"):
            lines.append(f"| {c} | 缺失 |" + " |" * 11)
            continue
        cr = v["criteria"]
        lines.append(f"| {c} | {v['m_mm']:.4f} | {v['control_mm']:.4f} | {100 * v['reduction']:.1f}% | "
                     f"{v['seeds_m_better']}/{len(v['seeds'])} | {v['p_merged']:.3g} | {v['p_holm']:.3g} | "
                     f"[{v['interval95_control_minus_m'][0]:.4f}, {v['interval95_control_minus_m'][1]:.4f}]"
                     f"{' ⚠ 与检验不一致' if v['interval_disagrees_with_test'] else ''} | "
                     f"[{v['interval95_groups_only'][0]:.4f}, {v['interval95_groups_only'][1]:.4f}] | "
                     f"{'是' if cr['1_direction'] else '否'} | {'是' if cr['2_merged_holm'] else '否'} | "
                     f"{'是' if cr['3_effect'] else '否'} | {'是' if v['pass'] else '否'} |")
    b = s["H-C2b"]
    lines += ["", f"H-C2b 判定：**{b.get('verdict')}**"]
    if b.get("m_error_by_k_mm"):
        lines += ["", "| K | " + " | ".join(str(k) for k in KS) + " |", "|---" * (len(KS) + 1) + "|",
                  "| M 误差 (mm) | " + " | ".join(f"{b['m_error_by_k_mm'][k]:.4f}" for k in KS) + " |", "",
                  f"M 斜率 {b['m_slope_mm_per_doubling']:.4f} mm/倍，区间 [{b['m_slope_interval95'][0]:.4f}, {b['m_slope_interval95'][1]:.4f}]"
                  f"（参照，仅按组 [{b['m_slope_interval95_groups_only'][0]:.4f}, {b['m_slope_interval95_groups_only'][1]:.4f}]）"]
        for c, v in b["differences"].items():
            lines.append(f"- M − {c} 斜率差 {v['m_minus_control']:.4f}，区间 [{v['interval95'][0]:.4f}, {v['interval95'][1]:.4f}]"
                         f"（参照，仅按组 [{v['interval95_groups_only'][0]:.4f}, {v['interval95_groups_only'][1]:.4f}]）")
    p = s["P2"]
    lines += ["", f"P2 门禁：**{p.get('gate')}**"]
    for arm in ("O1", "M"):
        if arm in p:
            v = p[arm]
            lines.append(f"- {arm}{'（门禁）' if arm == 'O1' else '（参照）'} {v['model_mm']:.4f} mm 对 B-only {v['bonly_mm']:.4f} mm，合并 p {v['p_merged']:.3g}")
    if "m_direction_agrees" in p:
        lines.append(f"- M 对 B-only 的参照方向与 O1 对 B-only {'一致' if p['m_direction_agrees'] else '**不一致**（如实写明）'}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs/mainline"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=DRAWS, help="bootstrap draws (pre-registered 10000)")
    args = parser.parse_args()
    stats = {"rules": {"fraction": FRACTION, "family_alpha": FAMILY_ALPHA, "min_effect": MIN_EFFECT, "draws": args.draws,
                       "rng_seed": RNG_SEED, "ks": list(KS)},
             "H-C2a": hc2a(args.runs, args.draws), "H-C2b": hc2b(args.runs, args.draws), "P2": p2(args.runs)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "stats.json").write_text(json.dumps(stats, indent=1, default=lambda x: None if isinstance(x, float) and math.isnan(x) else x) + "\n")
    (args.output / "stats.md").write_text(markdown(stats))
    print(json.dumps({"H-C2a": stats["H-C2a"]["verdict"], "H-C2b": stats["H-C2b"].get("verdict"), "P2": stats["P2"].get("gate")}))


if __name__ == "__main__":
    main()
