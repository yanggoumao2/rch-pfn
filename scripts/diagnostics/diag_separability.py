"""Can deployable joint data alone tell the 4 small-slip failures from the 8 successes?

Diagnostic (2026-11-09). Uses only channels the model is allowed to see: sensor robots,
sensor actions, recorder joint positions/velocities/targets/applied targets.
Null: all C(12,4)=495 ways to pick 4 of the 12 episodes as "failures"; the true labeling is
compared with them, so separation that any random split would also get counts for nothing.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SUCC = ["sweep-fric-070", "sweep-fric-080", "sweep-fric-090", "sweep-grid-0100um-f070",
        "sweep-grid-0100um-f080", "sweep-grid-0100um-f090", "sweep-grid-0300um-f090", "sweep-grid-0400um-f070"]
HARD = ["sweep-grid-0100um-f050", "sweep-grid-0200um-f090", "sweep-grid-0300um-f070", "sweep-grid-0400um-f050"]
EASY = ["sweep-fric-030", "sweep-fric-040", "sweep-grid-0200um-f060", "sweep-grid-0400um-f060"]
REC = ["joint_positions", "joint_velocities", "joint_targets", "applied_targets"]


def load(name):
    d = np.load(ROOT / "episodes" / name / "e0.npz")
    f = d["sensor__frame_valid"].astype(bool)
    s = d["recorder__sample_valid"].astype(bool)
    sig = {"robots": d["sensor__robots"][f].astype(np.float64),
           "actions": d["sensor__actions"][f].astype(np.float64)}
    for r in REC:
        sig[r] = d[f"recorder__{r}"][s].astype(np.float64)
    extra = {"n_frames": int(f.sum()), "n_samples": int(s.sum()),
             "label": float(d["target__future_success"]),
             "task": d["sensor__task"].tolist()}
    return sig, extra


def features(sig):
    out = {}
    for k, x in sig.items():
        for j in range(x.shape[1]):
            c = x[:, j]
            n = len(c)
            q = [c[: n // 4], c[n // 4: n // 2], c[n // 2: 3 * n // 4], c[3 * n // 4:]]
            vals = {"mean": c.mean(), "std": c.std(), "min": c.min(), "max": c.max(),
                    "first": c[0], "last": c[-1], "range": c.max() - c.min(),
                    **{f"q{i}mean": qi.mean() for i, qi in enumerate(q)},
                    **{f"q{i}std": qi.std() for i, qi in enumerate(q)}}
            for s, v in vals.items():
                out[f"{k}[{j}].{s}"] = float(v)
    return out


def separated(X, y):
    """Per feature: True when the two classes do not overlap at all."""
    a, b = X[y == 1], X[y == 0]
    return (a.min(0) > b.max(0)) | (b.min(0) > a.max(0))


def gap(X, y):
    a, b = X[y == 1], X[y == 0]
    g = np.maximum(a.min(0) - b.max(0), b.min(0) - a.max(0))
    return g / (X.std(0) + 1e-12)


def loo_1nn(X, y):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    D = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    return float((y[D.argmin(1)] == y).mean())


def main():
    names = SUCC + HARD
    data = {n: load(n) for n in SUCC + HARD + EASY}
    feats = {n: features(data[n][0]) for n in data}
    keys = list(feats[names[0]])
    X = np.array([[feats[n][k] for k in keys] for n in names])
    keep = X.std(0) > 1e-9
    X, keys = X[:, keep], [k for k, m in zip(keys, keep) if m]
    y = np.array([1] * 8 + [0] * 4)

    true_sep = separated(X, y)
    true_gap = gap(X, y)
    null_counts, null_best, null_nn = [], [], []
    for idx in itertools.combinations(range(12), 4):
        yy = np.ones(12, int)
        yy[list(idx)] = 0
        null_counts.append(int(separated(X, yy).sum()))
        null_best.append(float(gap(X, yy).max()))
        null_nn.append(loo_1nn(X, yy))
    null_counts, null_best, null_nn = map(np.array, (null_counts, null_best, null_nn))
    true_nn = loo_1nn(X, y)

    order = np.argsort(-true_gap)[:15]
    top = [{"feature": keys[i], "normalized_gap": float(true_gap[i]),
            "succ_range": [float(X[y == 1, i].min()), float(X[y == 1, i].max())],
            "hard_fail_range": [float(X[y == 0, i].min()), float(X[y == 0, i].max())],
            "easy_fail_values": [feats[n][keys[i]] for n in EASY]} for i in order]

    # How different are episodes at all? Spread across the 12, per signal, relative to within-episode motion.
    spread = {}
    for k in data[names[0]][0]:
        lens = [data[n][0][k].shape[0] for n in names]
        L = min(lens)
        A = np.stack([data[n][0][k][:L] for n in names])  # (12, L, C)
        across = A.std(0).mean(0)  # across-episode std at same time step
        within = A.std(1).mean(0)  # motion within an episode
        spread[k] = {"frames_min_max": [min(lens), max(lens)],
                     "across_over_within": (across / (within + 1e-12)).round(4).tolist()}
    actions_identical = bool(np.allclose(
        np.stack([data[n][0]["actions"][:min(data[m][0]["actions"].shape[0] for m in names)] for n in names]).std(0), 0))

    report = {
        "purpose": "data-level separability of 4 small-slip failures vs 8 successes, deployable joint channels only",
        "n_features": len(keys),
        "true": {"perfectly_separating_features": int(true_sep.sum()), "best_normalized_gap": float(true_gap.max()),
                 "loo_1nn_accuracy": true_nn},
        "null_495_labelings": {
            "separating_features_mean": float(null_counts.mean()),
            "frac_labelings_with_at_least_as_many_separating": float((null_counts >= true_sep.sum()).mean()),
            "frac_with_best_gap_at_least_true": float((null_best >= true_gap.max()).mean()),
            "frac_with_1nn_at_least_true": float((null_nn >= true_nn).mean()),
        },
        "top_features": top,
        "actions_identical_across_episodes": actions_identical,
        "spread": spread,
        "episode_info": {n: data[n][1] | {"group": "succ" if n in SUCC else "hard" if n in HARD else "easy"}
                         for n in data},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ["n_features", "true", "null_495_labelings",
                                               "actions_identical_across_episodes"]}, indent=2))
    for t in top[:10]:
        print(t["feature"], round(t["normalized_gap"], 3), "succ", np.round(t["succ_range"], 5),
              "hard", np.round(t["hard_fail_range"], 5), "easy", np.round(t["easy_fail_values"], 5))
    for k, v in spread.items():
        print(k, v["frames_min_max"], "across/within max", max(v["across_over_within"]))


if __name__ == "__main__":
    main()
