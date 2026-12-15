"""Read V5 revision 10 results after unblinding. Never run inference or write to run directories.

Run from the HP repository with .venv/bin/python scripts/v5_rev10_results.py.
With --partial, report only complete comparisons. The final report requires all 23
standard runs and the 8 supplementary runs. K sweeps are separate from the K=9 estimate.
This report targets the actual 5/5/5/5/3 seeds and 75/180 test episodes (no added groups).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from v5_stats import p2

LOG = Path("logs/mainline/v5")
RUNS = Path("runs/mainline")
GROUPS = Path("data/system-groups-v5ae-20261213")
TAGS = {"val": "val", "test-inrange": "test_system", "test-ood": "test_composition"}
# The episode id stores the -0.375 query rounded to -0.38.
FRACTIONS = (-0.5, -0.38, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
SEED = 20261213
B = 10_000


def read(path):
    return path.read_text(encoding="utf-8")


def metadata():
    groups = json.loads(read(GROUPS / "system_groups.json"))["groups"]
    static = {g["system_group_id"]: g["params"]["friction_static"] for g in groups}
    episodes = json.loads(read(GROUPS / "episodes.json"))["episodes"]
    strata = json.loads(read(Path("logs/team-20261212/design/rev10/friction-strata.json")))
    estimates = json.loads(read(Path("reports/mainline/V5/bhat/geometry-bias-prediction.json")))
    bias = {e["episode"]: e["b_hat_mm"] for e in estimates["per_episode"]}
    meta = {}
    for tag, split in TAGS.items():
        name = "validation" if tag == "val" else split.replace("_", "-")
        rows = sorted([e for e in episodes if e["split"] == name], key=lambda e: e["episode_id"])
        keys = [e["episode_id"] for e in rows]
        assert len(set(keys)) == len(rows) == (180 if tag == "test-ood" else 75), (tag, len(rows))
        systems = [e["system_group_id"] for e in rows]
        mu = np.array([static[g] * e["latent"]["friction_scale"] for g, e in zip(systems, rows)])
        unique, index = np.unique(systems, return_inverse=True)
        assert len(unique) * 15 == len(keys) and (np.bincount(index) == 15).all()
        weights = np.ones(len(keys)) / len(keys)
        if tag == "test-inrange":
            weights = np.array([strata["inrange_weights"][k] for k in keys])
            assert abs(np.average(mu, weights=weights) - strata["check_weighted_inrange_mean_friction"]) < 0.0001
        meta[tag] = dict(keys=keys, g=index, friction=mu, w=weights / weights.sum(),
                         families=np.array([e["family"][-1] for e in rows]),
                         bias=np.array([bias[k] for k in keys]) if tag != "val" else None)
    return meta


def block(arm, tag, meta, supplement=False):
    rows = []
    for seed in range(3 if arm == "O5" else 5):
        name = f"V5-{arm}-s{seed}"
        path = (LOG / "supp-rev10" / name / TAGS[tag] if supplement
                else RUNS / name / f"eval-{tag}")
        if not (path / "summary.json").exists():
            return None
        summary = json.loads(read(path / "summary.json"))
        assert summary["split"] == TAGS[tag] and Path(summary["checkpoint"]) == RUNS / name / "best.pt"
        assert summary["data"] == "data/mainline-v5-sim_force"
        if supplement:
            assert summary["limit"] is None and summary["mode"] == ("forwards" if arm == "O5" else "single")
            if arm == "O5":
                assert summary["k"] == 9 and summary["dropout_seed"] == 0
        table = {}
        for line in read(path / "episodes.jsonl").splitlines():
            r = json.loads(line)
            key = (r["system_id"] + "-" + r["episode_id"], r["query_fraction"])
            assert key not in table
            truth = np.asarray(r["true_offset_uv_mm"])
            estimate = r["mu_uv_mm"] if supplement else r["q1"]["offset_uv_mm"]
            e = np.asarray(estimate) - truth
            if supplement:
                cov = np.asarray(r["sigma_uv_mm2"])
                assert np.linalg.eigvalsh(cov).min() > 0
                assert (e @ np.linalg.solve(cov, e) <= 5.991) == r["covered"]
                table[key] = [*e, *truth, float(r["covered"]), r["det_quarter_mm"]]
            else:
                table[key] = [*e, *truth]
        assert len(table) == len(meta["keys"]) * len(FRACTIONS)
        rows.append([[table[k, q] for k in meta["keys"]] for q in FRACTIONS])
    a = np.asarray(rows)
    assert np.isfinite(a).all() and np.allclose(a[..., 2:4], a[0, 0, :, 2:4], rtol=0, atol=1e-6)
    return a


def grouped(x, m):
    return np.bincount(m["g"], weights=x) / np.bincount(m["g"])


def bootstrap(values, m, rng):
    """Resample whole groups. Each sampled copy retains its frozen episode weights."""
    num = np.bincount(m["g"], weights=values * m["w"])
    den = np.bincount(m["g"], weights=m["w"])
    idx = rng.integers(len(num), size=(B, len(num)))
    return num[idx].sum(1) / den[idx].sum(1)


def ci(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def comparison(inside, outside, meta, coverage=False):
    a, b = meta["test-inrange"], meta["test-ood"]
    x, y = inside.mean(0), outside.mean(0)
    rng = np.random.default_rng(SEED)
    bo = bootstrap(y, b, rng)
    bi = bootstrap(x, a, rng)
    means = np.r_[grouped(x, a), grouped(y, b)]
    mu = np.r_[grouped(a["friction"], a), grouped(b["friction"], b)]
    design = np.column_stack([np.ones(17), np.repeat([0, 1], [5, 12]), mu])
    coef = np.linalg.lstsq(design, means, rcond=None)[0][1]
    sign = -1 if coverage else 1
    per_seed = sign * (outside @ b["w"] - inside @ a["w"])
    delta = per_seed.mean()
    interval = ci(sign * (bo - bi))
    robust = sign * coef > 0 and sign * coef >= 0.5 * delta
    result = dict(in_raw=x.mean(), in_weighted=x @ a["w"], out=y.mean(), delta=delta,
                  ci95=interval, out_coef=coef, robust=bool(robust), per_seed=per_seed.tolist())
    if coverage:
        result["criteria_met"] = bool(interval[0] > 0 and robust and delta >= 0.1)
    else:
        result.update(ratio=y.mean() / (x @ a["w"]), ratio_ci95=ci(bo / bi))
        seed_ok = np.sum(per_seed > 0) >= (4 if len(per_seed) == 5 else len(per_seed))
        result["criteria_met"] = bool(interval[0] > 0 and robust and seed_ok)
    return result


def direction(errors, m):
    e = errors.mean(0)
    h = m["bias"]
    length = np.linalg.norm(h, axis=1)
    keep = length >= 0.02
    unit = h[keep] / length[keep, None]
    proj = (e[keep] * unit).sum(1)
    same = (proj > 0).astype(float)
    group = m["g"][keep]
    hits = np.bincount(group, weights=same, minlength=m["g"].max()+1)
    counts = np.bincount(group, minlength=len(hits))
    ids = np.random.default_rng(SEED).integers(len(hits), size=(B, len(hits)))
    den = counts[ids].sum(1)
    return dict(n=int(keep.sum()), p=same.mean(), ci95=ci(hits[ids].sum(1)[den > 0] / den[den > 0]),
                p0=(e[keep] @ h[keep].mean(0) > 0).mean(), R=np.linalg.norm(unit.mean(0)),
                projection_mm={str(f): proj[m["families"][keep] == f].mean()
                               for f in np.unique(m["families"][keep])})


def weighted_median(values, weights):
    i = np.argsort(values)
    return values[i[np.searchsorted(np.cumsum(weights[i]), weights.sum() / 2)]]


def results(partial=False):
    assert (LOG / "UNBLIND_TEST").is_file()
    meta = metadata()
    inside, outside = "test-inrange", "test-ood"
    report = {"P2": p2(RUNS), "arms": {}, "missing": []}
    for arm in ("O1", "O2", "O3", "Bonly", "O5"):
        record = report["arms"][arm] = {}
        keys = {}
        for tag in TAGS:
            m = meta[tag]
            primary = block(arm, tag, m)
            supp = block(arm, tag, m, True) if arm in ("O1", "O5") else None
            if primary is None:
                report["missing"].append(f"{arm}/{tag}")
            if arm in ("O1", "O5") and supp is None:
                report["missing"].append(f"supp/{arm}/{tag}")
            if primary is not None and supp is not None:
                assert np.allclose(primary[..., 2:4], supp[..., 2:4], atol=1e-6, rtol=0)
                if arm == "O1":
                    record["max_mu_diff_" + tag] = np.max(abs(primary[..., :2] - supp[..., :2]))
                    q = FRACTIONS.index(0.0)
                    record["max_mu_diff_at_zero_" + tag] = np.max(abs(primary[:, q, :, :2] - supp[:, q, :, :2]))
                    # Check whether CPU/CUDA roundoff changes coverage at the registered query.
                    flips = 0
                    for s, errors in enumerate(primary[:, q, :, :2]):
                        path = LOG / "supp-rev10" / f"V5-O1-s{s}" / TAGS[tag] / "episodes.jsonl"
                        rows = [json.loads(line) for line in read(path).splitlines()]
                        covs = {r["system_id"] + "-" + r["episode_id"]: r["sigma_uv_mm2"]
                                for r in rows if r["query_fraction"] == 0.0}
                        for j, e in enumerate(errors):
                            cov = covs[m["keys"][j]]
                            flips += int((e @ np.linalg.solve(cov, e) <= 5.991) != supp[s, q, j, 4])
                    record["coverage_flips_" + tag] = flips
            source = supp if arm == "O5" else primary
            if source is None:
                continue
            errors = np.linalg.norm(source[..., :2], axis=-1)
            idx = FRACTIONS.index(0.0)
            keys[tag] = (source[:, idx, :, :2], errors[:, idx], None if supp is None else supp[:, idx])
            record[tag] = dict(error_mm=errors[:, idx].mean(), seeds_mm=errors[:, idx].mean(1).tolist(),
                               by_query_mm={str(q): errors[:, i].mean() for i, q in enumerate(FRACTIONS)
                                            if arm != "Bonly" or q != -0.5})
            if supp is not None:
                record[tag]["coverage_by_query"] = {str(q): supp[:, i, :, 4].mean() for i, q in enumerate(FRACTIONS)}
        if inside in keys and outside in keys and arm != "Bonly":
            record["magnitude"] = comparison(keys[inside][1], keys[outside][1], meta)
            if arm != "O1":
                record["magnitude"].pop("criteria_met")
            record["direction_report_only"] = {tag: direction(keys[tag][0], meta[tag]) for tag in (inside, outside)}
        if len(keys) == 3 and all(keys[tag][2] is not None for tag in TAGS):
            vi, i, o = [keys[t][2] for t in ("val", inside, outside)]
            info = comparison(i[..., 4], o[..., 4], meta, True)
            val = vi[..., 4].mean()
            det_in = weighted_median(i[..., 5].ravel(), np.tile(meta[inside]["w"], len(i)))
            info.update(val=val, det_ratio=np.median(o[..., 5]) / det_in,
                        verdict=("not_decidable" if not 0.85 <= val <= 0.99 else
                                 "pass" if info["criteria_met"] else "fail"))
            record["coverage"] = info
    if report["missing"] and not partial:
        raise RuntimeError(report["missing"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    print(json.dumps(results(parser.parse_args().partial), indent=2, allow_nan=False))
