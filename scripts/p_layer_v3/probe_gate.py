"""Protocol v3 gate: can the hole be read from the touches, and does it need all of them?

  python scripts/p_layer_v3/probe_gate.py LAYER [LAYER ...] [--out gate.json]

Uses only signals the deployable robot has (joint tracking error and finger contact forces,
the recorder frames at 120 Hz) and the true hole offset of each run. Per touch k it builds
11 features: the mean joint tracking error (position minus applied target, 7 joints) and the
mean finger force change in the nominal hole frame (u, v, down) during the dwell, both relative
to the 0.2 s before the descent, plus the peak tracking-error change during the descent. Feature
sets: all touches (history), the last touch only (last contact window) and the frame at the
start of the insertion (current frame, after the retreat). Each set is scored with grouped
cross-validation (folds by system group) by ridge regression and k-nearest neighbours; the
score is the 2-D hole error in mm against the nominal-hole baseline (predict zero offset).
Gate (docs/主线实验体系.md, 数据设计 v3): history clearly beats the nominal hole, and the last
touch and the current frame alone do clearly worse than history.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

BASELINE_S = .2


def frame_axes(motion: dict) -> np.ndarray:
    down = np.asarray(motion['nominal_geometry']['down_world'], dtype=float)
    down /= np.linalg.norm(down)
    u = np.cross(down, [0., 0., 1.])
    u /= np.linalg.norm(u)
    v = np.cross(down, u)
    return np.stack([u, v / np.linalg.norm(v), down])


def run_features(run: Path) -> dict | None:
    episode = run / 'episode'
    if not ((episode / 'outcome.json').exists() and (episode / 'motion.json').exists()):
        return None
    try:
        motion = json.loads((episode / 'motion.json').read_text())
    except (json.JSONDecodeError, OSError):  # still being written
        return None
    probe = motion.get('probe')
    if probe is None:
        return None
    axes = frame_axes(motion)
    frames = motion['frames']
    times = np.asarray([f['time'] for f in frames])
    error = np.asarray([np.asarray(f['joint_positions'][:7]) - np.asarray(f['applied_targets'][:7])
                        for f in frames])
    force = np.asarray([np.add(f['grasp_contacts']['left']['force_world_n'],
                               f['grasp_contacts']['right']['force_world_n']) for f in frames]) @ axes.T

    def window(a: float, b: float) -> np.ndarray:
        return np.flatnonzero((times >= a) & (times < b))

    touches = []
    for k in range(len(probe['touches_uv_m'])):
        seg = {s['phase']: s for s in probe['schedule'] if s['touch'] == k}
        descend, dwell = seg['probe_descend'], seg['probe_dwell']
        base = window(descend['start_s'] - BASELINE_S, descend['start_s'])
        e0, f0 = error[base].mean(0), force[base].mean(0)
        d = window(dwell['start_s'], dwell['end_s'])
        s = window(descend['start_s'], descend['end_s'])
        touches.append(np.r_[error[d].mean(0) - e0, force[d].mean(0) - f0,
                             np.abs(error[s] - e0).sum(1).max()])
    start = int(np.clip(np.searchsorted(times, probe['insert_start_s']), 0, len(times) - 1))
    first = window(probe['schedule'][0]['start_s'] - BASELINE_S, probe['schedule'][0]['start_s'])
    current = np.r_[error[start] - error[first].mean(0), force[start] - force[first].mean(0)]
    hole = np.asarray(motion['case']['translation_uv_m']) * 1e3
    return {'case': run.name, 'group': re.sub(r'-e\d+.*$', '', run.name), 'hole_mm': hole,
            'history': np.concatenate(touches), 'last_touch': touches[-1], 'current': current}


def standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean, std = train.mean(0), train.std(0) + 1e-9
    return (train - mean) / std, (test - mean) / std


def ridge(train_x, train_y, test_x, alpha):
    x, t = standardize(train_x, test_x)
    x1, t1 = np.c_[x, np.ones(len(x))], np.c_[t, np.ones(len(t))]
    reg = alpha * np.eye(x1.shape[1])
    reg[-1, -1] = 0.
    w = np.linalg.solve(x1.T @ x1 + reg, x1.T @ train_y)
    return t1 @ w


def knn(train_x, train_y, test_x, k):
    x, t = standardize(train_x, test_x)
    d = ((t[:, None] - x[None]) ** 2).sum(-1)
    idx = np.argsort(d, 1)[:, :k]
    return train_y[idx].mean(1)


def grouped_cv(x, y, groups, predict, folds):
    names = sorted(set(groups))
    rng = np.random.default_rng(0)
    order = rng.permutation(len(names))
    assign = {names[i]: j % folds for j, i in enumerate(order)}
    out = np.zeros_like(y)
    for fold in range(folds):
        test = np.asarray([assign[g] == fold for g in groups])
        if test.all() or not test.any():
            continue
        out[test] = predict(x[~test], y[~test], x[test])
    return out


def score(pred, y) -> dict:
    err = np.linalg.norm(pred - y, axis=1)
    return {'mae_mm': round(float(err.mean()), 4), 'median_mm': round(float(np.median(err)), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('layers', nargs='+', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--folds', type=int, default=6)
    args = parser.parse_args()
    rows = []
    for layer in args.layers:
        for run in sorted((layer / 'runs').iterdir()):
            r = run_features(run)
            if r is not None:
                rows.append(r)
    y = np.stack([r['hole_mm'] for r in rows])
    groups = [r['group'] for r in rows]
    folds = min(args.folds, len(set(groups)))
    report = {'runs': len(rows), 'groups': len(set(groups)), 'folds': folds,
              'nominal': score(np.zeros_like(y), y), 'sets': {}}
    for name in ('history', 'last_touch', 'current'):
        x = np.stack([r[name] for r in rows])
        entry = {}
        for alpha in (1., 10., 100.):
            entry[f'ridge_{alpha:g}'] = score(grouped_cv(x, y, groups, lambda a, b, c: ridge(a, b, c, alpha), folds), y)
        for k in (3, 5, 10):
            if len(rows) > k * 2:
                entry[f'knn_{k}'] = score(grouped_cv(x, y, groups, lambda a, b, c: knn(a, b, c, k), folds), y)
        entry['best'] = min(entry.values(), key=lambda s: s['mae_mm'])
        report['sets'][name] = entry
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
