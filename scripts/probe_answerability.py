"""Answerability probe on the physics layer (rch-pfn, 2026-11-08).

Question: do the deployable observations (proprioception only: joint positions, velocities and
commanded targets) carry information about the hidden latent and the outcome that is absent from
the opening of the episode? If a plain linear probe gains nothing from the insertion history,
the RCH-PFN q1 re-read has nothing to exploit in this data either.

Windows (fixed controller schedule, known to the robot):
  prefix  = hold + descend, 0.0-4.5 s (what q0 could see before contact)
  history = prefix + insert 4.5-9.0 s (up to seat, before release; outcome is judged afterwards)
Targets: task success, held slip (log), offset direction sign along u, friction scale.
Probe: standardized features, L2 logistic / ridge regression, repeated stratified 5-fold CV.
Read-only on run outputs; writes a JSON and a Markdown report.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOTS = [Path("/home/yxy/data/projects/labutopia-20261021/artifacts/calibration-sweep-20261106/runs"),
         Path("/home/yxy/data/projects/labutopia-20261021/artifacts/generator-v2-20261106/runs")]
WINDOWS = {"prefix": [(0.0, 1.0), (1.0, 2.75), (2.75, 4.5)],
           "history": [(0.0, 1.0), (1.0, 2.75), (2.75, 4.5), (4.5, 5.25), (5.25, 6.0), (6.0, 6.75),
                       (6.75, 7.5), (7.5, 8.25), (8.25, 9.0)]}
# Truncated histories: how early in the insert phase the signal appears (added 2026-11-08).
for _end in (5.25, 6.0, 6.75, 7.5, 8.25):
    WINDOWS[f"to_{_end:.2f}s"] = [w for w in WINDOWS["history"] if w[1] <= _end]
NOMINAL_MU = 0.9


def load_episode(ep: Path):
    t, q, qt, dq, f, df = [], [], [], [], [], []
    with open(ep / "model-observations.jsonl") as fh:
        for line in fh:
            if '"action_start"' not in line[:40]:
                continue
            a = json.loads(line)["action_start"]
            if a["time_s"] < 0 or a["time_s"] > 9.0:
                continue
            t.append(a["time_s"])
            q.append(a["arm_joint_positions_rad"])
            qt.append(a["target_arm_joint_positions_rad"])
            dq.append(a["arm_joint_velocities_rad_s"])
            f.append(a["finger_joint_positions_m"])
            df.append(a["finger_joint_velocities_m_s"])
    return {k: np.asarray(v, dtype=float) for k, v in
            dict(t=t, q=q, qt=qt, dq=dq, f=f, df=df).items()}


def window_features(obs, windows):
    feats = []
    err = obs["q"] - obs["qt"]
    for lo, hi in windows:
        m = (obs["t"] >= lo) & (obs["t"] < hi)
        if m.sum() < 5:
            raise ValueError("empty window")
        e, v, f, fv = err[m], obs["dq"][m], obs["f"][m], obs["df"][m]
        feats += list(e.mean(0)) + list(np.abs(e).max(0)) + list(v.std(0))
        feats += [f.mean(), f.min(), f[:, 0].mean() - f[:, 1].mean(), np.abs(fv).max()]
    return np.asarray(feats)


def collect():
    rows = []
    for root in ROOTS:
        for run in sorted(root.iterdir()):
            ep = run / "episode"
            out, case = ep / "outcome.json", None
            if run.name in ("v2-fama-nominal", "v2-fama2-nominal") or not out.exists() \
                    or not (ep / "model-observations.jsonl").exists():
                continue
            o = json.loads(out.read_text())
            prepared = json.loads((ep / "prepared.json").read_text())
            case = prepared["case"]
            slip = o.get("held_relative_slip_m")
            pen = (o.get("strict_geometry") or {}).get("max_raw_excess_m")
            if slip is None:
                continue
            slip_mm = slip * 1000
            pen_mm = (pen or 0) * 1000
            if slip_mm > 100 or pen_mm > 1.0:  # protocol v2 physics-sanity gate
                continue
            try:
                obs = load_episode(ep)
                x = {k: window_features(obs, w) for k, w in WINDOWS.items()}
            except (ValueError, KeyError):
                continue
            uv = case.get("translation_uv_m", [0, 0])
            rows.append({"id": run.name, "x": x, "success": bool(o.get("task_success")), "slip_mm": slip_mm,
                         "u": uv[0], "v": uv[1], "tilt": case.get("rotation_uv_deg", [0, 0]),
                         "friction_scale": case.get("friction_static", NOMINAL_MU) / NOMINAL_MU,
                         "seeded": "initial_pose_seed" in case})
    return rows


def standardize(tr, te):
    mu, sd = tr.mean(0), tr.std(0) + 1e-9
    return (tr - mu) / sd, (te - mu) / sd


def fit_logistic(x, y, lam=1.0, iters=600, lr=0.1):
    w, b = np.zeros(x.shape[1]), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(x @ w + b)))
        g = p - y
        w -= lr * (x.T @ g / len(y) + lam * w / len(y))
        b -= lr * g.mean()
    return w, b


def fit_ridge(x, y, lam=10.0):
    xm, ym = np.c_[x, np.ones(len(x))], y
    reg = lam * np.eye(xm.shape[1]); reg[-1, -1] = 0
    return np.linalg.solve(xm.T @ xm + reg, xm.T @ ym)


def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def folds(y, k, rng, stratify):
    idx = np.arange(len(y))
    if stratify:
        parts = [rng.permutation(idx[y == c]) for c in np.unique(y)]
        assign = np.empty(len(y), int)
        for p in parts:
            assign[p] = np.arange(len(p)) % k
    else:
        assign = rng.permutation(np.arange(len(y)) % k)
    return [(idx[assign != i], idx[assign == i]) for i in range(k)]


def evaluate(X, y, kind, repeats=20, k=5, seed=0):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(repeats):
        pred = np.zeros(len(y))
        for tr, te in folds(y, k, rng, stratify=(kind == "binary")):
            xtr, xte = standardize(X[tr], X[te])
            if kind == "binary":
                w, b = fit_logistic(xtr, y[tr])
                pred[te] = xte @ w + b
            else:
                w = fit_ridge(xtr, y[tr])
                pred[te] = np.c_[xte, np.ones(len(te))] @ w
        if kind == "binary":
            scores.append({"auc": auc(y, pred), "acc": float(((pred > 0) == y).mean())})
        else:
            ss = ((y - pred) ** 2).sum(); st = ((y - y.mean()) ** 2).sum()
            scores.append({"r2": float(1 - ss / st)})
    keys = scores[0].keys()
    return {k_: {"mean": float(np.mean([s[k_] for s in scores])), "std": float(np.std([s[k_] for s in scores]))}
            for k_ in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    rows = collect()
    tasks = {
        "success": ("binary", rows, lambda r: float(r["success"])),
        "log_slip": ("regression", rows, lambda r: math.log(r["slip_mm"] + 0.1)),
        "u_sign (|u| >= 0.1 mm, no tilt)": ("binary",
            [r for r in rows if abs(r["u"]) >= 9e-5 and abs(r["v"]) < 1e-9 and not any(r["tilt"])],
            lambda r: float(r["u"] > 0)),
        "friction_scale (zero offset)": ("regression",
            [r for r in rows if r["u"] == 0 and r["v"] == 0 and not any(r["tilt"])],
            lambda r: r["friction_scale"]),
    }
    report = {"episodes": len(rows), "success_rate": float(np.mean([r["success"] for r in rows])),
              "seeded": int(sum(r["seeded"] for r in rows)), "tasks": {}}
    for name, (kind, sub, fn) in tasks.items():
        y = np.asarray([fn(r) for r in sub])
        res = {"n": len(sub)}
        if kind == "binary":
            res["base_rate"] = float(y.mean())
        for w in WINDOWS:
            X = np.stack([r["x"][w] for r in sub])
            res[w] = evaluate(X, y, kind)
        report["tasks"][name] = res
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "probe.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Answerability probe (proprioception only)", "",
             f"Episodes after the sanity gate: {report['episodes']}, success rate {report['success_rate']:.2f}, "
             f"seeded {report['seeded']}.", "",
             "| target | n | metric | " + " | ".join(WINDOWS) + " |", "|---|---:|---|" + "---|" * len(WINDOWS)]
    for name, res in report["tasks"].items():
        for metric in res["prefix"]:
            cells = " | ".join(f"{res[w][metric]['mean']:.3f} ± {res[w][metric]['std']:.3f}" for w in WINDOWS)
            lines.append(f"| {name} | {res['n']} | {metric} | {cells} |")
        if "base_rate" in res:
            lines.append(f"| {name} | {res['n']} | base rate | {res['base_rate']:.3f} | |")
    (args.output / "probe.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
