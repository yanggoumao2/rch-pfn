"""External baselines against O1 on the two V5 test sets (seal append 2, baseline group, 12-14). Reads results only.

Pre-registration: 外部基线-预注册-定稿.md (5aacd2f1) sections 2 and 5. Runs only after unblinding:
<repo>/logs/mainline/v5/UNBLIND_TEST must exist and every --frozen PATH=SHA must match, checked before anything else.

  python compare_o1.py --repo P --runs P/runs/mainline --manifest P/data/system-groups-v5ae-20261213 \
      --b1 b1-test.json --b1-extract b1-extract-test.json --b2 B2-*-test_*.json --b5 B5-*-test_*.json \
      --frozen FILE=SHA ... --out DIR [--added-manifest DIR --expect-added N]

Test sets: in-range = manifest split "test-system" (O1 eval tag test-inrange), out-of-range = "test-composition"
(eval tag test-ood), plus the n* added groups when n* asked for them (--added-manifest with an explicit
--expect-added count, never inferred from the added manifest itself; O1 tags via --o1-ood-tags).
Episode key: "system group/run id" (run id = last "-" part of the manifest episode id; O1: mainline_eval's
(system_id, episode_id); B2/B5: the cache key; B1: system_id + last "-" part of its case id).
Assertion (reviewer, lead 12-14): per test set, the episodes every O1 seed was scored on, the episodes each
baseline attempted (B1: scored rows + rows missing touches + episodes the extraction could not find) and the
manifest's episodes are the same set; otherwise exit 2 without output. Baseline episodes without a result (B1
missing touches) are counted missing; comparisons use the paired episodes with both results; > 5 % missing is
flagged (section 2). Truth: B1/B2/B5 truth must equal O1's true_offset_uv_mm within TRUTH_TOL_MM.
Per episode error at the 0 % query: O1 |q1.offset_uv_mm - true| averaged over its seeds O1_SEEDS (fixed: the seeds
the mainline's main table reports for O1, s0-s4; any missing or extra seed -> exit; reviewer 补记 3); the O1 seeds
must agree on each episode's truth; B2, B5 averaged over their 3 seeds; B1 tiers one value.
Statistics (section 5): delta = baseline mean - O1 mean (mm); 95 % percentile interval of the paired mean
difference by a system-group cluster bootstrap (10000 draws, seed 20261217, groups resampled with replacement,
seed means first); two-sided paired Wilcoxon (scipy, as scripts/v5_stats.py: zero_method "wilcox", all-zero
differences -> p 1); Holm over the fixed family FAMILY = 10 tiers x 2 test sets (alpha 0.05). Verdict per
comparison: lower bound > 0 and Holm p < 0.05 -> "O1 better"; upper bound < 0 and Holm p < 0.05 -> "baseline
better"; otherwise "not distinguishable". C4: per tier out-of-range / in-range mean error, report only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

UNBLIND = Path("logs/mainline/v5/UNBLIND_TEST")
FRACTION = 0.0
B1_TIERS = ("B1b-lin", "B1b-quad", "B1b-raw", "B1b-GP", "B1-LS", "B1-Bayes", "B1p-LS", "B1p-Bayes")
SEED_TIERS = ("B2", "B5")
SEEDS = (20261212, 20261213, 20261214)
O1_SEEDS = (0, 1, 2, 3, 4)
TESTS = {"in-range": ("test-system", "test_system", ("test-inrange",)),
         "out-of-range": ("test-composition", "test_composition", ("test-ood",))}
FAMILY = tuple((t, s) for t in B1_TIERS + SEED_TIERS for s in TESTS)
DRAWS, RNG_SEED, ALPHA, MISSING_FLAG, TRUTH_TOL_MM = 10000, 20261217, 0.05, 0.05, 0.01
assert len(FAMILY) == 20


class Refused(SystemExit):
    pass


# --------------------------------------------------------------------------------------------- guards ----
def require_unblinded(repo: Path) -> None:
    if not (repo / UNBLIND).is_file():
        raise Refused(f"refused: {repo / UNBLIND} does not exist (comparison only after unblinding)")


def check_frozen(pairs: list[str]) -> None:
    if not pairs:
        raise Refused("refused: needs --frozen PATH=SHA")
    for item in pairs:
        path, _, want = item.rpartition("=")
        if not path or len(want) < 8:
            raise Refused(f"refused: bad --frozen {item!r}")
        got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if not got.startswith(want.lower()):
            raise Refused(f"refused: frozen file {path} has sha {got[:16]}, sealed {want}")


# ----------------------------------------------------------------------------------------- statistics ----
def holm(pvalues: dict) -> dict:
    """Holm step-down adjusted p values (same as scripts/v5_stats.holm)."""
    order = sorted(pvalues, key=pvalues.get)
    m, running, out = len(order), 0.0, {}
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        out[name] = running
    return out


def p_wilcoxon(diff: np.ndarray) -> float:
    from scipy.stats import wilcoxon
    if np.allclose(diff, 0):
        return 1.0
    return float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)


def cluster_bootstrap(diff: np.ndarray, groups: list, draws: int = DRAWS, seed: int = RNG_SEED) -> list[float]:
    """95 % percentile interval of the mean paired difference; system groups resampled with replacement."""
    rng = np.random.default_rng(seed)
    names = sorted(set(groups))
    members = [np.array([i for i, g in enumerate(groups) if g == n]) for n in names]
    stats = np.array([diff[np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])].mean()
                      for _ in range(draws)])
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def verdict(ci: list[float], p_holm: float) -> str:
    if ci[0] > 0 and p_holm < ALPHA:
        return "O1 better"
    if ci[1] < 0 and p_holm < ALPHA:
        return "baseline better"
    return "not distinguishable"


# ------------------------------------------------------------------------------------------------ data ----
def key_of(group: str, episode_id: str) -> str:
    return f"{group}/{episode_id.rsplit('-', 1)[-1]}"


def manifest_sets(manifest: Path, added: Path | None, expect_added: int | None) -> dict[str, set]:
    eps = json.loads((manifest / "episodes.json").read_text())["episodes"]
    out = {name: {key_of(e["system_group_id"], e["episode_id"]) for e in eps if e["split"] == split}
           for name, (split, _, _) in TESTS.items()}
    if (added is None) != (expect_added is None):
        raise Refused("refused: --added-manifest and --expect-added go together")
    if added is not None:
        extra = {key_of(e["system_group_id"], e["episode_id"])
                 for e in json.loads((added / "episodes.json").read_text())["episodes"] if e["split"] == "test-composition"}
        if len(extra) != expect_added or extra & out["out-of-range"]:
            raise Refused(f"refused: added groups give {len(extra)} new episodes, n* asked for {expect_added}")
        out["out-of-range"] |= extra
    return out


def load_o1(runs: Path, tags: dict[str, tuple]) -> dict[str, dict]:
    """test set -> {"seeds": [...], "rows": {seed: {key: (error_mm, truth)}}}."""
    out = {}
    for name, tag_list in tags.items():
        per = {}
        for run in sorted(runs.glob("V5-O1-s*")):
            suffix = run.name.rsplit("-s", 1)[-1]
            files = [run / f"eval-{t}" / "episodes.jsonl" for t in tag_list]
            if not suffix.isdigit() or not all(f.is_file() for f in files):
                continue
            rows = {}
            for f in files:
                for line in f.read_text().splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if abs(float(r["query_fraction"]) - FRACTION) > 1e-9:
                        continue
                    k = f"{r['system_id']}/{r['episode_id']}"
                    if k in rows:
                        raise Refused(f"refused: O1 s{suffix} has episode {k} twice")
                    true = np.asarray(r["true_offset_uv_mm"], float)
                    rows[k] = (float(np.linalg.norm(np.asarray(r["q1"]["offset_uv_mm"], float) - true)), true)
            per[int(suffix)] = rows
        if tuple(sorted(per)) != O1_SEEDS:
            raise Refused(f"refused: O1 {name} results for seeds {sorted(per)}, the sealed list is {list(O1_SEEDS)}")
        out[name] = {"seeds": sorted(per), "rows": per}
    return out


def load_b1(path: Path, extract: Path | None) -> dict[str, dict]:
    """tier -> test set -> {key: (error or None, truth or None)}; attempted episodes include missing ones."""
    data = json.loads(path.read_text())
    split_to = {split: name for name, (split, _, _) in TESTS.items()}
    out = {t: {n: {} for n in TESTS} for t in B1_TIERS}
    for r in data["episodes"]:
        name = split_to.get(r["split"])
        if name is None:
            raise Refused(f"refused: B1 row with split {r['split']!r}")
        k = key_of(r["system_id"], r["episode"])
        for t in B1_TIERS:
            if k in out[t][name]:
                raise Refused(f"refused: B1 has episode {k} twice")
            if "missing" in r:
                out[t][name][k] = (None, None)
            else:
                out[t][name][k] = (float(r["error_mm"][t]), np.asarray(r["truth_c_mm"], float))
    if extract is not None:
        ex = json.loads(extract.read_text())
        if ex.get("role") != "test":
            raise Refused("refused: --b1-extract is not a test-role extraction")
        for ep_id in ex.get("missing", []):  # manifest episode ids the extraction could not resolve
            for t in B1_TIERS:      # placed in their test set by resolve_b1_unresolved (from the manifest)
                out[t].setdefault("_unresolved", {})[ep_id] = (None, None)
    return out


def load_seeded(files: list[Path], kind: str) -> dict[str, dict]:
    """B2/B5 score-test outputs -> test set -> {key: (seed-mean error, truth)}; 3 seeds per test set required."""
    split_to = {cache_split: name for name, (_, cache_split, _) in TESTS.items()}
    per = {n: {} for n in TESTS}
    for f in files:
        d = json.loads(f.read_text())
        if d.get("kind") != kind:
            raise Refused(f"refused: {f} is kind {d.get('kind')}, expected {kind}")
        name = split_to[d["split"]]
        if d["seed"] in per[name]:
            raise Refused(f"refused: {kind} seed {d['seed']} twice on {name}")
        per[name][d["seed"]] = {r["episode"]: (float(r["error_mm"]), np.asarray(r["truth_c_mm"], float))
                                for r in d["rows"] if abs(float(r["query_fraction"]) - FRACTION) < 1e-9}
    out = {}
    for name, seeds in per.items():
        if tuple(sorted(seeds)) != SEEDS:
            raise Refused(f"refused: {kind} on {name} has seeds {sorted(seeds)}, expected {list(SEEDS)}")
        keys = set(seeds[SEEDS[0]])
        if any(set(seeds[s]) != keys for s in SEEDS):
            raise Refused(f"refused: {kind} seeds differ in their {name} episodes")
        out[name] = {k: (float(np.mean([seeds[s][k][0] for s in SEEDS])), seeds[SEEDS[0]][k][1]) for k in keys}
    return out


# ------------------------------------------------------------------------------------------- compare ----
def compare(expected: dict[str, set], o1: dict, baselines: dict[str, dict[str, dict]], p_func=None,
            draws: int = DRAWS) -> dict:
    """baselines: tier -> test set -> {key: (error or None, truth or None)}. Fails closed on any set mismatch."""
    p_func = p_func or p_wilcoxon
    missing_tiers = sorted({t for t, _ in FAMILY} - set(baselines))
    if missing_tiers:
        raise Refused(f"refused: family member(s) without results: {missing_tiers}")
    o1_err, o1_truth = {}, {}
    for name, want in expected.items():
        for s, rows in o1[name]["rows"].items():
            if set(rows) != want:
                raise Refused(f"refused: O1 s{s} {name} episodes differ from the manifest "
                              f"(missing {len(want - set(rows))}, extra {len(set(rows) - want)})")
        seeds = o1[name]["seeds"]
        for k in want:
            gap = max(float(np.abs(o1[name]["rows"][s][k][1] - o1[name]["rows"][seeds[0]][k][1]).max()) for s in seeds)
            if gap > 1e-9:
                raise Refused(f"refused: O1 seeds disagree on the truth of {k} by {gap:.2e} mm")
        o1_err[name] = {k: float(np.mean([o1[name]["rows"][s][k][0] for s in seeds])) for k in want}
        o1_truth[name] = {k: o1[name]["rows"][seeds[0]][k][1] for k in want}
    results, pvals = {}, {}
    for tier, name in FAMILY:
        rows, want = baselines[tier][name], expected[name]
        if set(rows) != want:
            raise Refused(f"refused: {tier} {name} episodes differ from O1/the manifest "
                          f"(missing {len(want - set(rows))}, extra {len(set(rows) - want)})")
        keys = sorted(k for k in want if rows[k][0] is not None)
        for k in keys:
            gap = float(np.abs(rows[k][1] - o1_truth[name][k]).max())
            if gap > TRUTH_TOL_MM:
                raise Refused(f"refused: {tier} truth for {k} differs from O1's by {gap:.4f} mm")
        b = np.array([rows[k][0] for k in keys])
        o = np.array([o1_err[name][k] for k in keys])
        diff = b - o
        groups = [k.rsplit("/", 1)[0] for k in keys]
        n_missing = len(want) - len(keys)
        p = p_func(diff)
        pvals[(tier, name)] = p
        results[(tier, name)] = {
            "tier": tier, "test_set": name, "episodes": len(want), "paired": len(keys), "missing": n_missing,
            "missing_flag": n_missing > MISSING_FLAG * len(want), "baseline_mm": float(b.mean()),
            "o1_mm": float(o.mean()), "delta_mm": float(diff.mean()), "ci95_mm": cluster_bootstrap(diff, groups, draws),
            "groups": len(set(groups)), "p_wilcoxon": p}
    adj = holm(pvals)
    for key, r in results.items():
        r["p_holm"] = adj[key]
        r["verdict"] = verdict(r["ci95_mm"], r["p_holm"])
    c4 = {t: results[(t, "out-of-range")]["baseline_mm"] / results[(t, "in-range")]["baseline_mm"]
          for t in B1_TIERS + SEED_TIERS}
    o1_c4 = (float(np.mean(list(o1_err["out-of-range"].values()))) / float(np.mean(list(o1_err["in-range"].values()))))
    return {"family_size": len(FAMILY), "o1_seeds": {n: o1[n]["seeds"] for n in TESTS},
            "comparisons": [results[k] for k in FAMILY], "c4_ratio_report_only": {**c4, "O1": o1_c4},
            "rules": {"draws": draws, "rng_seed": RNG_SEED, "alpha": ALPHA, "fraction": FRACTION}}


def resolve_b1_unresolved(b1: dict, manifest_eps: dict[str, str]) -> None:
    """Episodes the extraction could not find: place them as missing in their manifest test set."""
    for t in B1_TIERS:
        for ep_id in b1[t].pop("_unresolved", {}):
            if ep_id not in manifest_eps:
                raise Refused(f"refused: extraction reports unknown episode {ep_id}")
            name, k = manifest_eps[ep_id]
            b1[t][name].setdefault(k, (None, None))


def manifest_index(manifest: Path, added: Path | None) -> dict:
    split_to = {split: name for name, (split, _, _) in TESTS.items()}
    idx = {}
    for m in [manifest] + ([added] if added else []):
        for e in json.loads((m / "episodes.json").read_text())["episodes"]:
            if e["split"] in split_to:
                idx[e["episode_id"]] = (split_to[e["split"]], key_of(e["system_group_id"], e["episode_id"]))
    return idx


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--added-manifest", type=Path)
    p.add_argument("--expect-added", type=int)
    p.add_argument("--o1-ood-tags", default="test-ood", help="comma list; add the added-group tag when n* added groups")
    p.add_argument("--b1", type=Path, required=True)
    p.add_argument("--b1-extract", type=Path)
    p.add_argument("--b2", type=Path, nargs="+", required=True)
    p.add_argument("--b5", type=Path, nargs="+", required=True)
    p.add_argument("--frozen", action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    require_unblinded(a.repo)  # before anything is read
    check_frozen(a.frozen)
    if a.out.exists():
        raise Refused(f"refused: {a.out} exists (no overwrite)")
    expected = manifest_sets(a.manifest, a.added_manifest, a.expect_added)
    tags = {"in-range": TESTS["in-range"][2], "out-of-range": tuple(a.o1_ood_tags.split(","))}
    o1 = load_o1(a.runs, tags)
    b1 = load_b1(a.b1, a.b1_extract)
    resolve_b1_unresolved(b1, manifest_index(a.manifest, a.added_manifest))
    baselines = {**b1, "B2": load_seeded(a.b2, "B2"), "B5": load_seeded(a.b5, "B5")}
    res = compare(expected, o1, baselines)
    a.out.mkdir(parents=True)
    (a.out / "compare.json").write_text(json.dumps(res, indent=1) + "\n")
    lines = ["| tier | test set | n | missing | baseline mm | O1 mm | delta mm | 95% CI | p | p Holm | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["comparisons"]:
        lines.append(f"| {r['tier']} | {r['test_set']} | {r['paired']}/{r['episodes']} | {r['missing']}"
                     f"{' (>5%)' if r['missing_flag'] else ''} | {r['baseline_mm']:.3f} | {r['o1_mm']:.3f} | "
                     f"{r['delta_mm']:+.3f} | [{r['ci95_mm'][0]:+.3f}, {r['ci95_mm'][1]:+.3f}] | {r['p_wilcoxon']:.4g} | "
                     f"{r['p_holm']:.4g} | {r['verdict']} |")
    (a.out / "compare.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
