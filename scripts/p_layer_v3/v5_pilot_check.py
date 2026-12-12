"""v5 pilot check (V5-N1 large-bore liner families, wider probe): does the touch reading behave as planned?

Team 2026-12-12, diagnose role. Two steps; the first reads simulator logs (HP), the second is numpy only.

  extract  python scripts/p_layer_v3/v5_pilot_check.py extract LAYER --manifest DIR --out touches.json \
               [--splits train,validation] [--limit N] [--workers 16]
  analyze  python scripts/p_layer_v3/v5_pilot_check.py analyze touches.json \
               [--clearance a=0.245,b=0.32,c=0.395] [--output summary.json]

Per touch (hole u/v axes of the touched hole, mm): r, the lateral tip-to-axis vector over the last 30 ms
before the descent (no contact; includes the in-hand error); the physical reading d, the tip's lateral
displacement at the dwell relative to that; the liner force on the touched hole (simulator truth, not a
model input); the model-visible reading, the joint tracking residual over descend/dwell/retreat (three
parts each, relative to the pre-descent residual, 63 numbers) plus the grip force (27) and the command
(2). Per episode: held slip, insertion-phase slip, the physics gate, success.

The analysis, per liner family (family = the letter after "fam-" in the system group id):
  contact rate      touches with liner force above --force-n and with r beyond the fitted knee;
  knee              pushed = k * max(0, |r| - g) + c (pushed = d along -r/|r|), grid search on g, per
                    family (bootstrap over episodes), and one joint fit g = alpha + beta * clearance
                    over the families: beta ~ 1 means the knee moves with the clearance (the gate
                    uses beta; 4 episodes per family leave a per-family knee s.d. of ~0.2 mm); the
                    hinge should beat a straight line;
  reading noise     ridge from the visible reading to d, per touch 2-D RMSE and its radial part on
                    contact touches: cross-validated by episode groups inside the layer, and (with
                    --reference) a ridge fitted on a known layer (v4) applied unchanged
                    (r3-diagnose-gap.md: v4 about 0.21 mm);
  held slip         two clusters, <= 2 mm (normal) and >= 8 mm; on v4 every >= 8 mm one happened in the
                    insertion (insert-phase slip >= 8 mm too) and failed the task, so it shapes the
                    success labels, not the touch readings (v4: 28 % overall, a/b/c 53/17/13 %);
  in-hand creep     tube tip change in the hand from before touch 1 to before the insertion (no
                    contact), what the touches add while probing (v4 median 0.72-0.92 mm, max 2.35);
  gate failures     physics gate list non-empty or a rotor-hole penetration above 1 mm.
CRITERIA holds the pass thresholds (agreed with the design role; edit there, not in the code).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

V4_CLEARANCE_MM = {"a": 0.245, "b": 0.32, "c": 0.395}
PHASES = ("probe_descend", "probe_dwell", "probe_retreat")
# Fixed before the v5 pilot (7 families x 3 episodes = 21; team-20261212/diagnose/v5小测门禁.md,
# reviewer 审-diagnose-B.md D-1..D-7). A check without data fails.
CRITERIA = {
    "episodes_per_family": 3,          # 0: every manifest family complete
    "touches_per_episode": 8,
    "contact_agreement_min": 0.8,      # 1a: knee model vs liner force > force_n, per touch (v4 0.87)
    "contact_rate_min": 0.40,          # 1b: every family of the full plan, extrapolated; 0.35 plus the
                                       #     extrapolator's v4 bias (+0.00/+0.08/+0.05 on a/b/c)
    "contact_rate_min_out_of_range": 0.40,  # 1b, e/f/g: 0.30 only when plancheck relaxed it (R-2)
    "radial_noise_max_mm": 0.25,       # 2: v4 reading model, affine-recalibrated, contact touches, radial
    "knee_slope_range": (0.7, 1.3),    # 3a: joint fit knee = alpha + beta * clearance (v4 beta 1.10)
    "knee_beta_ci_low_min": 0.5,       # 3b
    "hinge_r2_gain_min": 0.03,         # 3c: hinge R^2 minus line R^2, mean over families (v4 0.07)
    "knee_alpha_range": (0.4, 1.1),    # 3d: mm (v4 alpha 0.70)
    "pre_insert_slip_mm": 2.0,         # 4a: in-hand change before the insertion counted as a slip ...
    "pre_insert_slip_max_count": 1,    #     ... at most this many of 21 (v4: 1 of 450 at >= 2 mm)
    "lateral_creep_median_max_mm": 0.6,  # 4c: |xy| in-hand change before the insertion (v4 median 0.38-0.46)
    "lateral_creep_max_mm": 1.6,       #     (v4 p90 0.65-0.84, max 1.27)
    "gate_fail_max_count": 1,          # 5: of 21 (v4 0 of 450)
    "slip_small_mm": 2.0,              # reported only: held and insertion-phase slip clusters
    "slip_large_mm": 8.0,
}


# ------------------------------------------------------------------------------- extract (HP) ----

def normalize_family(name: str | None) -> str:
    """Family key used everywhere here: one lower-case letter, "a".."g". The v5 manifests write
    family "fam-A" (12-12 plancheck on the real plan); group ids carry "fam-a"."""
    name = (name or "").lower()
    return name[4:] if name.startswith("fam-") else name


def family_of(system_id: str) -> str | None:
    parts = system_id.lower().split("-")
    return parts[parts.index("fam") + 1] if "fam" in parts[:-1] else None


def extract_run(task: tuple) -> dict:  # pragma: no cover - needs simulator logs
    from rotor_probe_analyze import TIP, load, pose

    from rch_pfn.data.labutopia import TUBE

    case, path, system_id, split, family, clearance = task
    run = Path(path)
    base = load(run)
    if base is None or "error" in base:
        return {"episode": case, "error": None if base is None else str(base.get("error"))}
    motion = json.loads((run / "episode" / "motion.json").read_text())
    frames, probe = motion["frames"], motion["probe"]
    holes = motion["perturbation"]["rotor"]["holes"]
    t = base["time"]
    residual = base["residual"]
    force = base["force"]
    schedule = probe["schedule"]
    touches = []
    for k, (uv, hole) in enumerate(zip(probe["touches_uv_m"], probe["touch_hole"])):
        h = holes[hole]
        U, V, mouth = (np.asarray(h[key]) for key in ("u_world", "v_world", "actual_mouth_world_m"))
        spans = {ph: [(s["start_s"], s["end_s"]) for s in schedule if s["touch"] == k and s["phase"] == ph] for ph in PHASES}
        if not all(spans.values()):
            continue
        start = spans["probe_descend"][0][0]
        free = np.flatnonzero((t >= start - 0.03) & (t < start))
        a, b = spans["probe_dwell"][0]
        dwell = np.flatnonzero((t >= a) & (t < b))
        if not len(free) or not len(dwell):
            continue

        def tip_uv(idx):
            out = []
            for i in idx:
                f = frames[i]
                tip = (pose(f["positions"][TUBE], f["orientations_wxyz"][TUBE]) @ TIP)[:3]
                out.append([(tip - mouth) @ U, (tip - mouth) @ V])
            return np.mean(out, 0) * 1000

        r = tip_uv(free)
        d = tip_uv(dwell) - r
        r0 = residual[free].mean(0)
        visible, grip = [], []
        for ph in PHASES:
            a, b = spans[ph][0]
            idx = np.flatnonzero((t >= a) & (t < b))
            n = len(idx)
            parts = [idx[: max(1, n // 3)], idx[n // 3: max(n // 3 + 1, 2 * n // 3)], idx[2 * n // 3:]]
            for p in parts:
                p = p if len(p) else idx[-1:]
                visible.extend(((residual[p].mean(0) - r0) * 1000).tolist())
                grip.extend(force[p].mean(0).tolist())
        tb = base["touches"][k]
        touches.append({"k": k, "hole": hole, "cmd_mm": (np.asarray(uv) * 1000).tolist(), "r_mm": r.tolist(),
                        "hole_offset_mm": base["mouth_offset_uv_mm"][hole],
                        "d_mm": d.tolist(), "force_n": float(tb["liner_force_max_n"].get(hole, 0.0)),
                        "entered": bool(tb["entered"]), "residual_mrad": visible, "grip_n": grip})
    gate = list(base["gate"] or [])
    return {"episode": case, "system_id": system_id, "family": normalize_family(family or family_of(system_id)),
            "radial_clearance_mm": clearance, "split": split,
            "success": base["success"], "inserted": base["inserted"], "held_slip_mm": base["held_slip_mm"],
            "insert_phase_slip_mm": base["insert_phase_slip_mm"], "in_hand_change_total_mm": base["in_hand_change_total_mm"],
            # tube tip in the hand frame (z = tube axis), segment means before touch 1 and before the insertion
            "creep_xyz_mm": base["segment_change_xyz_mm"],
            "gate": gate, "penetration_mm": base["rotor_hole_penetration_mm"], "touches": touches,
            # completion order for selfnoise --first (the outcome is written when the episode ends)
            "finished_at": (run / "episode" / "outcome.json").stat().st_mtime}


def extract(args) -> None:  # pragma: no cover - needs simulator logs
    from concurrent.futures import ProcessPoolExecutor

    from rotor_layer_summary import resolve

    episodes = json.loads((args.manifest / "episodes.json").read_text())["episodes"]
    splits = set(args.splits.split(",")) if args.splits else None
    tasks, missing = [], []
    for ep in episodes:
        if splits and ep["split"] not in splits:
            continue
        case = ep["episode_id"].lower()
        run = resolve(args.layer, case)
        (tasks.append((case, str(run), ep["system_group_id"], ep["split"], ep.get("family"), ep.get("radial_clearance_mm")))
         if run else missing.append(case))
    if args.limit:
        tasks = tasks[: args.limit]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(extract_run, tasks, chunksize=2))
    out = {"layer": str(args.layer), "manifest": str(args.manifest), "missing": missing, "episodes": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out) + "\n")
    print(f"episodes {len(rows)} missing {len(missing)} errors {sum('error' in r for r in rows)}")


# ------------------------------------------------------------------------- analysis (tested) ----

def pushed(r: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Displacement toward the hole axis, d . (-r/|r|), per row."""
    n = np.linalg.norm(r, axis=1).clip(1e-9)
    return -(d * r).sum(1) / n


def fit_hinge(dist: np.ndarray, push: np.ndarray, grid: np.ndarray | None = None) -> dict:
    """Least squares of push = k * max(0, dist - g) + c over a grid of g; also the straight line."""
    grid = np.arange(0.0, 2.5, 0.01) if grid is None else grid
    sst = float(((push - push.mean()) ** 2).sum()) or 1e-12
    best = None
    for g in grid:
        x = np.c_[np.maximum(0.0, dist - g), np.ones_like(dist)]
        w, *_ = np.linalg.lstsq(x, push, rcond=None)
        sse = float(((x @ w - push) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, float(g), w)
    line = np.c_[dist, np.ones_like(dist)]
    wl, *_ = np.linalg.lstsq(line, push, rcond=None)
    return {"knee_mm": best[1], "slope": float(best[2][0]), "offset_mm": float(best[2][1]),
            "r2_hinge": 1 - best[0] / sst, "r2_line": 1 - float(((line @ wl - push) ** 2).sum()) / sst}


def bootstrap_knee(groups: list[tuple[np.ndarray, np.ndarray]], draws: int, rng) -> np.ndarray:
    """Knee estimates over episode-resampled touch sets; groups = per-episode (dist, push)."""
    grid = np.arange(0.0, 2.5, 0.02)
    out = []
    for _ in range(draws):
        pick = rng.integers(0, len(groups), len(groups))
        dist = np.concatenate([groups[i][0] for i in pick])
        push = np.concatenate([groups[i][1] for i in pick])
        out.append(fit_hinge(dist, push, grid)["knee_mm"])
    return np.asarray(out)


def ridge_cv(x: np.ndarray, y: np.ndarray, groups: np.ndarray, lam: float, folds: int, seed: int = 0) -> np.ndarray:
    """Out-of-fold predictions of a standardized ridge regression, folds by group."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    rng.shuffle(ug)
    fold = {g: i % folds for i, g in enumerate(ug)}
    f = np.array([fold[g] for g in groups])
    pred = np.zeros_like(y, dtype=float)
    for i in range(folds):
        tr, te = f != i, f == i
        if not te.any() or not tr.any():
            continue
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-9
        xt = np.c_[(x[tr] - mu) / sd, np.ones(tr.sum())]
        xe = np.c_[(x[te] - mu) / sd, np.ones(te.sum())]
        w = np.linalg.solve(xt.T @ xt + lam * np.eye(xt.shape[1]), xt.T @ y[tr])
        pred[te] = xe @ w
    return pred


def features(t: dict, compact: bool) -> np.ndarray:
    """Visible reading of a touch: all 63 residuals + 27 grip forces + command, or (compact, for small
    pilots) the dwell's 21 residuals + command; descend/dwell/retreat are stored in that order."""
    if compact:
        return np.r_[t["residual_mrad"][21:42], t["cmd_mm"]]
    return np.r_[t["residual_mrad"], t["grip_n"], t["cmd_mm"]]


def _errors(p: np.ndarray, y: np.ndarray, r: np.ndarray, contact_mm: float, free_mm: float) -> dict:
    dist = np.linalg.norm(r, axis=1)
    err = p - y
    radial = -(err * r).sum(1) / dist.clip(1e-9)
    contact, free = dist > contact_mm, dist < free_mm
    return {
        "touches": len(y), "contact_touches": int(contact.sum()),
        "r2": 1 - float((err ** 2).sum()) / float(((y - y.mean(0)) ** 2).sum()),
        "rmse_mm": float(np.sqrt((err ** 2).sum(1).mean())),
        "rmse_contact_mm": float(np.sqrt((err[contact] ** 2).sum(1).mean())) if contact.any() else None,
        "rmse_free_mm": float(np.sqrt((err[free] ** 2).sum(1).mean())) if free.any() else None,
        "radial_contact_mm": float(np.sqrt((radial[contact] ** 2).mean())) if contact.any() else None,
    }


def _ridge_fit(x: np.ndarray, y: np.ndarray, lam: float):
    mu, sd = x.mean(0), x.std(0) + 1e-9
    xt = np.c_[(x - mu) / sd, np.ones(len(x))]
    w = np.linalg.solve(xt.T @ xt + lam * np.eye(xt.shape[1]), xt.T @ y)
    return lambda z: np.c_[(z - mu) / sd, np.ones(len(z))] @ w


_REFERENCE_MODELS: dict = {}


def reading_noise(touches: list[dict], reference: list[dict] | None = None, folds: int = 5,
                  lams=(0.1, 1.0, 10.0, 100.0), contact_mm: float = 1.0, free_mm: float = 0.8,
                  compact_below: int = 30) -> dict:
    """Per hole, the error of reading d from the visible reading.

    within    cross-validated by episode groups inside these touches (full features from
              compact_below episodes up, the compact set below: 92 features on ~50 touches overfit);
    transfer  a ridge fitted on the reference touches (e.g. the v4 layer), applied unchanged here: the
              reading model the network already knows, so it isolates what the new layer changes.
    lambda is chosen by the cross-validated error (slightly optimistic)."""
    out = {}
    for hole in sorted({t["hole"] for t in touches}):
        rows = [t for t in touches if t["hole"] == hole and t["residual_mrad"]]
        groups = np.array([t["episode"] for t in rows])
        compact = len(np.unique(groups)) < compact_below
        y = np.array([t["d_mm"] for t in rows], float)
        r = np.array([t["r_mm"] for t in rows], float)
        entry = {}
        folds_here = min(folds, len(np.unique(groups)))
        if folds_here >= 2:
            x = np.array([features(t, compact) for t in rows], float)
            best = None
            for lam in lams:
                p = ridge_cv(x, y, groups, lam, folds_here)
                sse = float(((p - y) ** 2).sum())
                if best is None or sse < best[0]:
                    best = (sse, lam, p)
            entry["within"] = {"features": "compact" if compact else "full", "lambda": best[1],
                               **_errors(best[2], y, r, contact_mm, free_mm)}
        ref = [t for t in (reference or []) if t["hole"] == hole and t["residual_mrad"]]
        if ref:
            key = (id(reference), len(reference), hole)
            if key not in _REFERENCE_MODELS:  # the reference is fixed; simulations reuse its model
                xr = np.array([features(t, False) for t in ref], float)
                yr = np.array([t["d_mm"] for t in ref], float)
                gr = np.array([t["episode"] for t in ref])
                lam = min(lams, key=lambda v: float(((ridge_cv(xr, yr, gr, v, folds) - yr) ** 2).sum()))
                _REFERENCE_MODELS[key] = (lam, _ridge_fit(xr, yr, lam))
            lam, model = _REFERENCE_MODELS[key]
            pred = model(np.array([features(t, False) for t in rows], float))
            recal = _errors(affine_recalibrated(pred, y), y, r, contact_mm, free_mm)
            entry["transfer"] = {"lambda": lam, "reference_touches": len(ref), **_errors(pred, y, r, contact_mm, free_mm),
                                 "recalibrated_radial_contact_mm": recal["radial_contact_mm"],
                                 "recalibrated_rmse_contact_mm": recal["rmse_contact_mm"]}
        out[hole] = entry
    return out


def joint_knee(dist: np.ndarray, push: np.ndarray, clearance: np.ndarray, alphas=None, betas=None) -> dict:
    """push = k * max(0, dist - (alpha + beta * clearance)) + c, one fit over all families (grid on
    alpha, beta; k and c in closed form). beta ~ 1 means the knee moves with the clearance."""
    alphas = np.arange(0.0, 1.5, 0.02) if alphas is None else alphas
    betas = np.arange(0.0, 2.51, 0.05) if betas is None else betas
    a, b = np.meshgrid(alphas, betas, indexing="ij")
    knee = a.ravel()[:, None] + b.ravel()[:, None] * clearance[None]          # [G, N]
    x = np.maximum(0.0, dist[None] - knee)
    xm, ym = x.mean(1, keepdims=True), push.mean()
    sxx = ((x - xm) ** 2).sum(1)
    sxy = ((x - xm) * (push - ym)[None]).sum(1)
    syy = float(((push - ym) ** 2).sum()) or 1e-12
    sse = syy - np.where(sxx > 0, sxy ** 2 / np.where(sxx > 0, sxx, 1), 0.0)
    i = int(np.argmin(sse))
    k = float(sxy[i] / sxx[i]) if sxx[i] > 0 else 0.0
    return {"alpha_mm": float(a.ravel()[i]), "beta": float(b.ravel()[i]), "slope": k, "r2": 1 - float(sse[i]) / syy}


def bootstrap_joint(groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]], draws: int, rng) -> np.ndarray:
    """beta over episode-resampled sets (coarser grid)."""
    alphas, betas = np.arange(0.0, 1.5, 0.05), np.arange(0.0, 2.51, 0.1)
    out = []
    for _ in range(draws):
        pick = rng.integers(0, len(groups), len(groups))
        out.append(joint_knee(*(np.concatenate([groups[i][j] for i in pick]) for j in range(3)), alphas, betas)["beta"])
    return np.asarray(out)


def slip_clusters(values: list[float | None], small: float, large: float) -> dict:
    v = np.array([x for x in values if x is not None], float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "small": int((v <= small).sum()), "middle": int(((v > small) & (v < large)).sum()),
            "large": int((v >= large).sum()), "median_mm": float(np.median(v)), "max_mm": float(v.max()),
            "small_median_mm": float(np.median(v[v <= small])) if (v <= small).any() else None,
            "large_median_mm": float(np.median(v[v >= large])) if (v >= large).any() else None}


def gate_failed(ep: dict) -> bool:
    return bool(ep.get("gate")) or any(v > 1.0 for v in (ep.get("penetration_mm") or {}).values())


def hand_errors(touches: list[dict]) -> dict[str, list[np.ndarray]]:
    """Per-episode in-hand/pose error of every touch, e = r - command + hole offset (mm, hole u/v):
    the part of the tip-to-axis distance that is not planned. Keyed by episode, in touch order."""
    out: dict = defaultdict(list)
    for t in touches:
        if t.get("hole_offset_mm") is not None:
            out[t["episode"]].append(np.subtract(t["r_mm"], t["cmd_mm"]) + np.asarray(t["hole_offset_mm"]))
    return {k: v for k, v in out.items() if len(v) == 8}


def extrapolate_contact(plan: list[dict], knee: dict, errors: dict[str, list[np.ndarray]], draws: int, rng) -> dict:
    """Predicted contact rate per family of a full plan: r = command - hole offset + e, e taken as one
    episode's eight touch errors from `errors`, contact when |r| > alpha + beta * clearance."""
    keys = list(errors)
    rates: dict = defaultdict(list)
    for ep in plan:
        g = knee["alpha_mm"] + knee["beta"] * ep["radial_clearance_mm"]
        cmds = ep.get("touch_uv_mm") or 1.2
        if np.isscalar(cmds):  # the v5 manifest stores the probe offset (mm): +-u, +-v
            cmds = [[cmds, 0], [-cmds, 0], [0, cmds], [0, -cmds]]
        planned = [np.asarray(c, float) - np.asarray(ep["hole_offset_uv_mm"][h]) for h in "AB" for c in cmds]
        for _ in range(draws):
            e = errors[keys[rng.integers(len(keys))]]
            rates[ep["family"]].append(np.mean([np.linalg.norm(p + x) > g for p, x in zip(planned, e)]))
    return {f: float(np.mean(v)) for f, v in rates.items()}


def affine_recalibrated(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per axis, y ~ a + b * pred fitted on these touches (2 numbers per axis): removes a scale or offset
    mismatch of a transferred reading model, keeps its noise."""
    out = np.empty_like(y)
    for j in range(y.shape[1]):
        x = np.c_[pred[:, j], np.ones(len(y))]
        w, *_ = np.linalg.lstsq(x, y[:, j], rcond=None)
        out[:, j] = x @ w
    return out


def analyze(data: dict, clearance: dict[str, float], force_n: float = 0.5, draws: int = 200, seed: int = 0,
            reference: list[dict] | None = None, expected: dict[str, str] | None = None,
            plan: list[dict] | None = None) -> dict:
    """reference: touches of a known layer (v4: reading model, hand errors); expected: episode id -> family
    of the pilot manifest; plan: the full layer's episodes (family, radial_clearance_mm, hole_offset_uv_mm
    {A, B}, touch_uv_mm) for the extrapolated contact rate."""
    rng = np.random.default_rng(seed)
    episodes = [e for e in data["episodes"] if "error" not in e]
    errors = [e["episode"] for e in data["episodes"] if "error" in e]
    touches = [dict(t, episode=e["episode"], family=e["family"]) for e in episodes for t in e["touches"]]
    out: dict = {"episodes": len(episodes), "errors": errors, "touches": len(touches), "families": {}}
    if expected is not None:
        have = {e["episode"]: e for e in episodes}
        missing = sorted(k for k in expected if k not in have)
        short = sorted(k for k in expected if k in have and len(have[k]["touches"]) != CRITERIA["touches_per_episode"])
        wrong = sorted(k for k in expected if k in have and have[k]["family"] != expected[k])
        out["coverage"] = {"expected": len(expected), "missing": missing, "short": short, "wrong_family": wrong,
                           "per_family": {f: sum(v == f for v in expected.values()) for f in sorted(set(expected.values()))}}
    knees = {}
    for fam in sorted({e["family"] for e in episodes}, key=str):
        fe = [e for e in episodes if e["family"] == fam]
        ft = [t for t in touches if t["family"] == fam]
        r = np.array([t["r_mm"] for t in ft], float).reshape(-1, 2)
        d = np.array([t["d_mm"] for t in ft], float).reshape(-1, 2)
        dist = np.linalg.norm(r, axis=1)
        push = pushed(r, d) if len(ft) else np.zeros(0)
        s = {"episodes": len(fe), "touches": len(ft), "clearance_mm": clearance.get(fam)}
        if len(ft):
            s["contact_rate_force"] = float(np.mean([t["force_n"] > force_n for t in ft]))
            s["entered_rate"] = float(np.mean([t["entered"] for t in ft]))
            s["r_median_mm"] = float(np.median(dist))
        if len(ft) >= 8:
            fit = fit_hinge(dist, push)
            groups = [(np.linalg.norm(np.array([t["r_mm"] for t in e["touches"]]).reshape(-1, 2), axis=1),
                       pushed(np.array([t["r_mm"] for t in e["touches"]]).reshape(-1, 2),
                              np.array([t["d_mm"] for t in e["touches"]]).reshape(-1, 2)))
                      for e in fe if e["touches"]]
            boot = bootstrap_knee(groups, draws, rng) if len(groups) >= 2 else np.array([fit["knee_mm"]])
            fit.update({"knee_ci_mm": np.percentile(boot, [2.5, 97.5]).tolist(),
                        "contact_rate_knee": float((dist > fit["knee_mm"]).mean()),
                        "knee_minus_clearance_mm": None if clearance.get(fam) is None else fit["knee_mm"] - clearance[fam]})
            s["hinge"] = fit
            knees[fam] = (fit["knee_mm"], boot)
        s["held_slip"] = slip_clusters([e["held_slip_mm"] for e in fe], CRITERIA["slip_small_mm"], CRITERIA["slip_large_mm"])
        s["insert_phase_slip"] = slip_clusters([e["insert_phase_slip_mm"] for e in fe], CRITERIA["slip_small_mm"], CRITERIA["slip_large_mm"])
        s["pre_insert_change_mm"] = [e.get("in_hand_change_total_mm") for e in fe]
        s["lateral_creep_mm"] = [lateral_creep(e) for e in fe]
        s["gate_failures"] = int(sum(gate_failed(e) for e in fe))
        s["success"] = int(sum(bool(e["success"]) for e in fe))
        out["families"][fam] = s
    # knee shift with clearance: one joint fit over the families (per-family knees are too noisy on a
    # small pilot: v4 subsets of 4 episodes per family give a knee s.d. of ~0.2 mm)
    known = [e for e in episodes if clearance.get(e["family"]) is not None and e["touches"]]
    if len({e["family"] for e in known}) >= 2:
        def arrays(e):
            r = np.array([t["r_mm"] for t in e["touches"]], float).reshape(-1, 2)
            d = np.array([t["d_mm"] for t in e["touches"]], float).reshape(-1, 2)
            return np.linalg.norm(r, axis=1), pushed(r, d), np.full(len(r), clearance[e["family"]])
        groups = [arrays(e) for e in known]
        fit = joint_knee(*(np.concatenate([g[j] for g in groups]) for j in range(3)))
        fit["beta_ci"] = np.percentile(bootstrap_joint(groups, draws, rng), [2.5, 97.5]).tolist()
        order = sorted({e["family"] for e in known}, key=lambda f: clearance[f])
        fit["per_family_knee_mm"] = {f: knees[f][0] for f in order if f in knees}
        if "c" in knees and "d" in knees:  # reviewer: the step from the largest v4 bore to the first new one
            fit["knee_step_d_minus_c_mm"] = knees["d"][0] - knees["c"][0]
            fit["knee_step_d_minus_c_ci_mm"] = np.percentile(knees["d"][1][:draws] - knees["c"][1][:draws], [2.5, 97.5]).tolist()
        out["knee_vs_clearance"] = fit
        # 1a: does the knee model say which touches pressed the liner?
        pred = np.concatenate([g[0] > fit["alpha_mm"] + fit["beta"] * g[2] for g in groups])
        actual = np.array([t["force_n"] > force_n for e in known for t in e["touches"]])
        out["contact_agreement"] = float((pred == actual).mean())
        if plan is not None and reference:
            errs = hand_errors(reference)
            if errs:
                out["extrapolated_contact"] = extrapolate_contact(plan, fit, errs, 4, rng)
                out["plan_episodes"] = len(plan)
    pooled = [out["families"][f]["hinge"] for f in out["families"] if "hinge" in out["families"][f]]
    if pooled:
        out["hinge_r2_gain"] = float(np.mean([h["r2_hinge"] - h["r2_line"] for h in pooled]))
    out["reading_noise"] = reading_noise(touches, reference)
    out["held_slip_all"] = slip_clusters([e["held_slip_mm"] for e in episodes], CRITERIA["slip_small_mm"], CRITERIA["slip_large_mm"])
    out["insert_phase_slip_all"] = slip_clusters([e["insert_phase_slip_mm"] for e in episodes], CRITERIA["slip_small_mm"], CRITERIA["slip_large_mm"])
    pre = [e.get("in_hand_change_total_mm") for e in episodes]
    out["pre_insert_slips"] = None if None in pre or not pre else int(sum(x >= CRITERIA["pre_insert_slip_mm"] for x in pre))
    lat = [lateral_creep(e) for e in episodes]
    out["lateral_creep"] = None if None in lat or not lat else {"median": float(np.median(lat)), "max": float(max(lat))}
    out["gate_failures"] = int(sum(gate_failed(e) for e in episodes))
    out["criteria"] = verdict(out, expected is not None)
    return out


def lateral_creep(ep: dict) -> float | None:
    """|xy| of the tube tip change in the hand frame (z = tube axis) from before touch 1 to before the insertion."""
    xyz = ep.get("creep_xyz_mm")
    return None if xyz is None else float(np.hypot(xyz[0], xyz[1]))


CHECKS = ("0 coverage", "1a contact agreement", "1b extrapolated contact", "2 reading noise", "3a beta", "3b beta CI",
          "3c hinge gain", "3d alpha", "4a pre-insertion slip", "4c lateral creep", "5 physics gate")


def verdict(out: dict, expected_given: bool = True) -> dict:
    """Every check is registered; a check without data is None and counts as a failure (reviewer D-1)."""
    c = CRITERIA
    checks: dict = dict.fromkeys(CHECKS)
    cov = out.get("coverage")
    if cov is not None:
        checks["0 coverage"] = (not cov["missing"] and not cov["short"] and not cov["wrong_family"]
                                and all(n == c["episodes_per_family"] for n in cov["per_family"].values()))
    if out.get("contact_agreement") is not None:
        checks["1a contact agreement"] = out["contact_agreement"] >= c["contact_agreement_min"]
    ext = out.get("extrapolated_contact")
    if ext:
        checks["1b extrapolated contact"] = all(
            v >= (c["contact_rate_min_out_of_range"] if f in OUT_OF_RANGE_FAMILIES else c["contact_rate_min"])
            for f, v in ext.items())
    noise = out.get("reading_noise", {})
    radial = [v.get("transfer", {}).get("recalibrated_radial_contact_mm") for v in noise.values()]
    if radial and None not in radial:  # transfer only (reviewer D-2), after the affine recalibration (D-7)
        checks["2 reading noise"] = max(radial) <= c["radial_noise_max_mm"]
    kv = out.get("knee_vs_clearance")
    if kv is not None:
        lo, hi = c["knee_slope_range"]
        checks["3a beta"] = lo <= kv["beta"] <= hi
        checks["3b beta CI"] = kv["beta_ci"][0] >= c["knee_beta_ci_low_min"]
        lo, hi = c["knee_alpha_range"]
        checks["3d alpha"] = lo <= kv["alpha_mm"] <= hi
    if out.get("hinge_r2_gain") is not None:
        checks["3c hinge gain"] = out["hinge_r2_gain"] >= c["hinge_r2_gain_min"]
    if out.get("pre_insert_slips") is not None:
        checks["4a pre-insertion slip"] = out["pre_insert_slips"] <= c["pre_insert_slip_max_count"]
    lat = out.get("lateral_creep")
    if lat is not None:
        checks["4c lateral creep"] = lat["median"] <= c["lateral_creep_median_max_mm"] and lat["max"] <= c["lateral_creep_max_mm"]
    if out["episodes"]:
        checks["5 physics gate"] = out["gate_failures"] <= c["gate_fail_max_count"]
    if not expected_given:
        checks["0 coverage"] = None
    return {"checks": {k: (None if v is None else bool(v)) for k, v in checks.items()},
            "passed": all(v is True for v in checks.values()),
            "failed": [k for k, v in checks.items() if v is False],
            "untested": [k for k, v in checks.items() if v is None]}


# ------------------------------------------------------------------ gate simulation (reviewer §3) ----

PILOT_CLEARANCE_MM = {"a": 0.245, "b": 0.32, "c": 0.395, "d": 0.445, "e": 0.57, "f": 0.695, "g": 0.82}
FAULTS = ("none", "beta0", "noise35", "contact20", "creep2x")


def _disk(rng, rmin: float, rmax: float) -> np.ndarray:
    radius = np.sqrt(rng.uniform(rmin ** 2, rmax ** 2))
    phi = rng.uniform(0, 2 * np.pi)
    return radius * np.array([np.cos(phi), np.sin(phi)])


def v4_offset(ep: dict, hole: str) -> list:
    return next(t["hole_offset_mm"] for t in ep["touches"] if t["hole"] == hole)


def synthetic_layer(rng, families: dict[str, float], episodes: list[tuple[str, str]], probe_mm: float, mix: np.ndarray,
                    v4: list[dict], errors: dict, noise_mm: float, knee: dict[str, float], creep_scale: float = 1.0,
                    gate_p: float = 0.0, contact_noise_mm: float = 0.35) -> dict:
    """Episodes (episode id, role) with the dead-zone/hinge reading: knee per family, push noise 0.05 mm,
    visible reading = (d + Gaussian reading noise per axis) mixed into 63 numbers; liner contact when
    |r| + N(0, contact_noise_mm) > knee (0.35 reproduces the v4 knee-vs-force agreement 0.87). Touch errors e, held,
    insertion and pre-insertion slips and in-hand creep come from a random v4 episode."""
    keys = list(errors)
    cmds = [[probe_mm, 0], [-probe_mm, 0], [0, probe_mm], [0, -probe_mm]]
    out = []
    for eid, role in episodes:
        fam = family_of(eid)
        src = v4[rng.integers(len(v4))]
        e = errors[keys[rng.integers(len(keys))]]
        offsets = {h: (_disk(rng, 0, 0.4) if role == "small" else _disk(rng, 1.0, 1.5) if role == "large"
                       else np.asarray(v4_offset(src, h))) for h in "AB"}  # "plan": a real v4 rotor draw
        ts = []
        for k in range(8):
            hole = "AB"[k // 4]
            r = np.asarray(cmds[k % 4], float) - offsets[hole] + e[k]
            dist = np.linalg.norm(r)
            push = max(0.0, dist - knee[fam]) + rng.normal(0, 0.05)
            d = -push * r / max(dist, 1e-9)
            visible = (d + rng.normal(0, noise_mm, 2)) @ mix
            ts.append({"k": k, "hole": hole, "cmd_mm": list(cmds[k % 4]), "r_mm": r.tolist(), "d_mm": d.tolist(),
                       "hole_offset_mm": offsets[hole].tolist(),
                       "force_n": 2.0 if dist + rng.normal(0, contact_noise_mm) > knee[fam] else 0.0,
                       "entered": False, "residual_mrad": visible.tolist(), "grip_n": [0.0] * 27})
        xyz = list(src["creep_xyz_mm"])
        xyz[0], xyz[1] = xyz[0] * creep_scale, xyz[1] * creep_scale
        out.append({"episode": eid, "system_id": eid.rsplit("-", 1)[0], "family": fam, "split": "pilot",
                    "radial_clearance_mm": families[fam], "success": src["success"], "inserted": src["inserted"],
                    "held_slip_mm": src["held_slip_mm"], "insert_phase_slip_mm": src["insert_phase_slip_mm"],
                    "in_hand_change_total_mm": src["in_hand_change_total_mm"], "creep_xyz_mm": xyz,
                    "gate": ["simulated"] if rng.random() < gate_p else [], "penetration_mm": {}, "touches": ts})
    return {"episodes": out}


def simulate(v4_data: dict, runs: int, seed: int = 0, noise_mm: float = 0.18, draws: int = 60,
             faults=FAULTS) -> dict:
    """Pass rates of the pilot gate on synthetic pilots built like the real one (7 families x 3: one small
    offset, two large), with a synthetic v4-like reference (same reading mix, 0.8 mm probe) and a 7 x 30
    full plan; v4 supplies the touch errors, slips and creep. Faults are injected one at a time."""
    v4 = [e for e in v4_data["episodes"] if "error" not in e and e.get("creep_xyz_mm") is not None
          and e.get("in_hand_change_total_mm") is not None]
    errors = hand_errors([dict(t, episode=e["episode"]) for e in v4 for t in e["touches"]])
    rng = np.random.default_rng(seed)
    alpha = 0.73
    result = {}
    for fault in faults:
        counts: dict = defaultdict(int)
        extra = defaultdict(list)
        for i in range(runs):
            mix = rng.normal(size=(2, 63))
            ref_eps = [(f"v4-fam-{f}-g{j:02d}-e01", "plan") for f in V4_CLEARANCE_MM for j in range(30)]
            reference_layer = synthetic_layer(rng, V4_CLEARANCE_MM, ref_eps, 0.8, mix, v4, errors, noise_mm,
                                              {f: c + alpha for f, c in V4_CLEARANCE_MM.items()})
            reference = [dict(t, episode=e["episode"]) for e in reference_layer["episodes"] for t in e["touches"]]
            knee = {f: c + alpha for f, c in PILOT_CLEARANCE_MM.items()}
            if fault == "beta0":
                knee = dict.fromkeys(PILOT_CLEARANCE_MM, 0.32 + alpha)
            if fault == "contact20":
                knee = {f: k + (0.9 if PILOT_CLEARANCE_MM[f] >= 0.57 else 0.0) for f, k in knee.items()}
            pilot_eps = [(f"v5-fam-{f}-g{j:02d}-s01", role) for f in PILOT_CLEARANCE_MM
                         for j, role in enumerate(("small", "large", "large"))]
            pilot = synthetic_layer(rng, PILOT_CLEARANCE_MM, pilot_eps, 1.2, mix, v4, errors,
                                    0.35 if fault == "noise35" else noise_mm, knee, 2.0 if fault == "creep2x" else 1.0)
            plan = []
            for f, c in PILOT_CLEARANCE_MM.items():
                for _ in range(30):
                    src = v4[rng.integers(len(v4))]
                    plan.append({"family": f, "radial_clearance_mm": c, "touch_uv_mm": None,
                                 "hole_offset_uv_mm": {h: v4_offset(src, h) for h in "AB"}})
            expected = {e: family_of(e) for e, _ in pilot_eps}
            out = analyze(pilot, PILOT_CLEARANCE_MM, draws=draws, seed=i, reference=reference, expected=expected, plan=plan)
            _REFERENCE_MODELS.clear()
            counts["passed"] += out["criteria"]["passed"]
            for k, v in out["criteria"]["checks"].items():
                counts[k] += bool(v)
            if out.get("extrapolated_contact"):
                extra["min_extrapolated_contact"].append(min(out["extrapolated_contact"].values()))
                for f, v in out["extrapolated_contact"].items():  # reviewer R-1: per family, E/F/G above all
                    extra[f"extrapolated_contact_{f}"].append(v)
            if out.get("contact_agreement") is not None:
                extra["contact_agreement"].append(out["contact_agreement"])
            if out.get("lateral_creep"):
                extra["lateral_creep_median"].append(out["lateral_creep"]["median"])
                extra["lateral_creep_max"].append(out["lateral_creep"]["max"])
            extra["beta"].append(out["knee_vs_clearance"]["beta"])
            noise = [v["transfer"]["recalibrated_radial_contact_mm"] for v in out["reading_noise"].values()]
            extra["noise_max"].append(max(noise))
        result[fault] = {"runs": runs, "pass_rate": counts["passed"] / runs,
                         "check_pass_rate": {k: counts[k] / runs for k in CHECKS},
                         **{k: [float(np.percentile(v, q)) for q in (5, 50, 95)] for k, v in extra.items()}}
    return result


def parse_clearance(text: str, episodes: list[dict] | None = None) -> dict[str, float]:
    """--clearance, else the manifest's radial_clearance_mm per family (v5), else the v4 families."""
    if not text:
        from_manifest = {e["family"]: e["radial_clearance_mm"] for e in episodes or [] if e.get("radial_clearance_mm") is not None}
        return from_manifest or dict(V4_CLEARANCE_MM)
    return {k.strip().lower(): float(v) for k, v in (item.split("=") for item in text.split(","))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("layer", type=Path)
    e.add_argument("--manifest", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--splits", default="")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--workers", type=int, default=16)
    a = sub.add_parser("analyze")
    a.add_argument("touches", type=Path, nargs="+")
    a.add_argument("--clearance", default="", help="family=radial clearance mm, comma list (default: v4 a/b/c)")
    a.add_argument("--force-n", type=float, default=0.5)
    a.add_argument("--draws", type=int, default=200)
    a.add_argument("--reference", type=Path, help="touches.json of a known layer (v4) for the transfer reading error")
    a.add_argument("--manifest", type=Path, help="pilot manifest directory: the episodes and families that must be present")
    a.add_argument("--plan", nargs="+", default=[], metavar="DIR[:SPLIT,...]",
                   help="manifest directories of the plan the contact rate is extrapolated to, each optionally "
                        "restricted to splits, e.g. data/system-groups-v5-20261213:train,validation "
                        "data/system-groups-v5dev-20261213 (no test-composition episodes)")
    a.add_argument("--plancheck", type=Path, help="plancheck output; relaxes 1b for e/f/g to 0.30 if it says so (R-2)")
    a.add_argument("--output", type=Path)
    q = sub.add_parser("plancheck", help="reviewer R-2: the plan's extrapolated contact rate under the DESIGN knee, "
                                         "before any pilot data (manifests and v4 touch errors only)")
    q.add_argument("v4_touches", type=Path, help="touches-v4b.json: v4 per-touch hand errors")
    q.add_argument("--plan", nargs="+", required=True, metavar="DIR[:SPLIT,...]")
    q.add_argument("--alpha-mm", type=float, default=0.73)
    q.add_argument("--beta", type=float, default=1.0)
    q.add_argument("--draws", type=int, default=20)
    q.add_argument("--output", type=Path)
    n = sub.add_parser("selfnoise", help="gate 2 on a v5 reading model fitted on v5 data (reviewer N-1..N-4)")
    n.add_argument("--pilot", type=Path, nargs="*", default=[], help="pilot touches (all 21 episodes, all families)")
    n.add_argument("--full", type=Path, nargs="*", default=[], help="touches of the full layer's completed episodes")
    n.add_argument("--families", default=",".join(SELFNOISE["training_families"]),
                   help="families taken from --full (the training families of the layout)")
    n.add_argument("--first", type=int, default=48, help="the first N completed --full episodes of those families")
    n.add_argument("--forbid", nargs="+", required=True, metavar="DIR[:SPLIT,...]",
                   help="manifests whose systems may never calibrate (N-5), e.g. "
                        "data/system-groups-v5-20261213:test-composition,test-system data/system-groups-v5dev-20261213")
    n.add_argument("--output", type=Path)
    m = sub.add_parser("simulate")
    m.add_argument("v4_touches", type=Path, help="touches.json of the v4 layer (touch errors, slips, creep)")
    m.add_argument("--runs", type=int, default=200)
    m.add_argument("--noise-mm", type=float, default=0.18)
    m.add_argument("--faults", default=",".join(FAULTS))
    m.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cmd == "extract":
        extract(args)
        return
    if args.cmd == "selfnoise":
        load = lambda paths: [e for p in paths for e in json.loads(p.read_text())["episodes"] if "error" not in e]  # noqa: E731
        pilot = load(args.pilot)
        forbid = forbidden_systems(args.forbid)
        if not forbid:
            raise SystemExit(f"--forbid {args.forbid}: no systems; refusing to run without the N-5 check")
        calib = select_calibration(load(args.full), set(args.families.split(",")), args.first, forbid)
        shared = check_system_names(pilot, calib)
        out = selfnoise(pilot + calib)
        out["systems_shared_by_pilot_and_calibration"] = shared
        out["pilot_episodes"], out["calibration_episodes"] = len(pilot), [e["episode"] for e in calib]
        out["forbidden_systems"] = len(forbid)
        out["features"] = SELFNOISE_FEATURES
        _emit(out, args.output)
        return
    if args.cmd == "plancheck":
        _emit(plan_check(args), args.output)
        return
    if args.cmd == "simulate":
        out = simulate(json.loads(args.v4_touches.read_text()), args.runs, noise_mm=args.noise_mm, faults=args.faults.split(","))
        out["criteria_thresholds"] = CRITERIA
        _emit(out, args.output)
        return
    data = {"episodes": [ep for p in args.touches for ep in json.loads(p.read_text())["episodes"]]}
    reference = None
    if args.reference:
        reference = [dict(t, episode=e["episode"]) for e in json.loads(args.reference.read_text())["episodes"]
                     if "error" not in e for t in e["touches"]]
    clearance = parse_clearance(args.clearance, data["episodes"])
    expected = plan = None
    if args.manifest:
        expected = {ep["episode_id"].lower(): manifest_family(ep) for ep in json.loads((args.manifest / "episodes.json").read_text())["episodes"]}
    if args.plan:
        plan = load_plan(args.plan, clearance)
    if args.plancheck and json.loads(args.plancheck.read_text())["relax_out_of_range_to_0.30"]:
        CRITERIA["contact_rate_min_out_of_range"] = 0.30
    out = analyze(data, clearance, args.force_n, args.draws, reference=reference, expected=expected, plan=plan)
    out["criteria_thresholds"] = CRITERIA
    _emit(out, args.output)


def load_plan(specs: list[str], clearance: dict[str, float]) -> list[dict]:
    plan = []
    for spec in specs:
        path, _, splits = spec.partition(":")
        keep = set(splits.split(",")) if splits else None
        eps = json.loads((Path(path) / "episodes.json").read_text())["episodes"]
        plan += [plan_entry(ep, clearance) for ep in eps if keep is None or ep.get("split") in keep]
    if not plan:
        raise SystemExit(f"--plan {specs}: no episodes")
    return plan


# Reviewer R-2 (written down 12-12 before any pilot data): out-of-range families relax to 0.30 if the
# design-knee extrapolation on the real plan puts any of them below this (simulated p5 sits ~0.04 under
# the median, so a median of 0.45 keeps p5 near 0.40).
PLAN_CHECK_RELAX_BELOW = 0.45
OUT_OF_RANGE_FAMILIES = ("e", "f", "g")


def plan_check(args) -> dict:
    reference = [dict(t, episode=e["episode"]) for e in json.loads(args.v4_touches.read_text())["episodes"]
                 if "error" not in e for t in e["touches"]]
    plan = load_plan(args.plan, PILOT_CLEARANCE_MM)
    rates = extrapolate_contact(plan, {"alpha_mm": args.alpha_mm, "beta": args.beta}, hand_errors(reference),
                                args.draws, np.random.default_rng(20261212))
    ood = [rates[f] for f in OUT_OF_RANGE_FAMILIES if f in rates]
    relax = bool(ood) and min(ood) < PLAN_CHECK_RELAX_BELOW
    off = np.array([np.linalg.norm(p["hole_offset_uv_mm"][h]) for p in plan for h in "AB"])
    return {"plan_episodes": len(plan), "episodes_per_family": dict(Counter(p["family"] for p in plan)),
            "hole_offset_norm_mm_p10_p50_p90": np.percentile(off, [10, 50, 90]).tolist(),
            "extrapolated_contact": rates, "relax_out_of_range_to_0.30": relax,
            "rule": f"out-of-range (e/f/g) min < {PLAN_CHECK_RELAX_BELOW} -> out-of-range >= 0.30, training >= 0.40"}


# ---------------------------------------------------------------- selfnoise (reviewer N-1..N-4) ----
# Gate 2 on a v5 reading model fitted on v5 data (审-diagnose-读数噪声自拟合.md), written down
# 12-12 before any calibration data was seen.
#   N-1 lambda by nested cross-validation: inside each outer fold, an inner 5-fold (by system) picks
#       lambda from SELFNOISE["lambdas"]; only outer-fold errors are reported. Chosen over a lambda
#       fixed on v4 because the v4 reading model is exactly what failed to carry over to v5.
#   N-2 folds by system_id (one liner instance and geometry): a system never sits in a training
#       and a validation fold at once. In the pilot every system is one family's 3 episodes.
#   N-3 features (full set, 92 numbers; see SELFNOISE_FEATURES): none is a function of the true
#       hole offset except through the contact physics being read.
#   N-4 the out-of-range families (layout train-A-E, Kunyu 12-12: F and G) reported per family
#       (out-of-fold, no threshold); the noise for design's c5 is the larger of the pooled value and
#       the largest out-of-range family value.
#   N-5 calibration episodes: split == train only, never a system of the test or development groups
#       (--forbid, required), the first --first completed ones, judged as soon as they exist.
# Out-of-range families of the self-fit noise (layout train-A-E, the lead's ruling 12-12): reported per
# family and in the c5 maximum. E trains and is pooled (and still listed per family).
SELFNOISE_OUT_OF_RANGE = ("f", "g")
SELFNOISE = {"lambdas": (0.1, 1.0, 10.0, 100.0), "outer_folds": 5, "inner_folds": 5, "threshold_mm": 0.25,
             "contact_mm": 1.0, "min_episodes": 45, "min_systems": 10,
             # Layout train-A-E (修订3): a-e train, F and G out of range. Not the pilot gate's
             # OUT_OF_RANGE_FAMILIES (e/f/g), which was fixed with the pilot and stays as it was.
             "training_families": ("a", "b", "c", "d", "e"), "out_of_range": SELFNOISE_OUT_OF_RANGE}
SELFNOISE_FEATURES = """
residual_mrad[0:63]  joint tracking residual q - q_target of the 7 arm joints (mrad), mean over each third
                     of the probe's descend, dwell and retreat phases (3 x 3 x 7), minus its mean in the
                     30 ms before the descend. Proprioception; q_target is the controller's plan to the
                     NOMINAL touch point, so the residual carries the offset only through contact forces.
grip_n[0:27]         sum of both fingers' grasp contact force on the tube (N, world x/y/z), same 9 windows.
                     The sim_force recorder channel the network itself reads; a contact force, not a pose.
cmd_mm[0:2]          commanded touch offset relative to the NOMINAL hole: only (+-1.2, 0) and (0, +-1.2) in
                     v5 (+-0.8 in v4); identical for every episode, so it cannot carry the true offset
                     (checked 12-12: r - cmd follows -offset, corr u 0.95 / v 0.28 in the pilot).
target d_mm          tube-tip displacement in the dwell relative to the free position (hole u/v, mm):
                     the label, never a feature.
Not used: r_mm, hole_offset_mm, force_n (liner force), entered, family, clearance, system_id."""


def _nested_ridge(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, list]:
    """Out-of-fold predictions with lambda chosen inside every outer fold by an inner group k-fold."""
    c = SELFNOISE
    rng = np.random.default_rng(0)
    ug = np.unique(groups)
    rng.shuffle(ug)
    fold = {g: i % c["outer_folds"] for i, g in enumerate(ug)}
    f = np.array([fold[g] for g in groups])
    pred, chosen = np.zeros_like(y, dtype=float), []
    for i in range(c["outer_folds"]):
        tr, te = f != i, f == i
        if not te.any() or not tr.any():
            continue
        inner = min(c["inner_folds"], len(np.unique(groups[tr])))
        errs = [np.sqrt(((ridge_cv(x[tr], y[tr], groups[tr], lam, inner) - y[tr]) ** 2).sum(1).mean()) for lam in c["lambdas"]]
        lam = c["lambdas"][int(np.argmin(errs))]
        chosen.append(lam)
        pred[te] = _ridge_fit(x[tr], y[tr], lam)(x[te])
    return pred, chosen


def selfnoise(episodes: list[dict]) -> dict:
    c = SELFNOISE
    systems = {e["system_id"].lower() for e in episodes}
    out = {"episodes": len(episodes), "systems": len(systems), "criteria": dict(c), "holes": {}}
    if len(episodes) < c["min_episodes"] or len(systems) < c["min_systems"]:
        out["passed"] = None  # untested = not passed
        out["reason"] = f"needs >= {c['min_episodes']} episodes and >= {c['min_systems']} systems"
        return out
    ood_max = []
    for hole in "AB":
        rows = [(e, t) for e in episodes for t in e["touches"] if t["hole"] == hole and t["residual_mrad"]]
        x = np.array([features(t, False) for _, t in rows], float)
        y = np.array([t["d_mm"] for _, t in rows], float)
        r = np.array([t["r_mm"] for _, t in rows], float)
        fam = np.array([e["family"] for e, _ in rows])
        pred, lams = _nested_ridge(x, y, np.array([e["system_id"].lower() for e, _ in rows]))
        entry = _errors(pred, y, r, c["contact_mm"], 0.8)
        entry["lambdas_chosen"] = lams
        entry["per_family_radial_contact_mm"] = {}
        for f in sorted(set(fam)):
            m = fam == f
            e = _errors(pred[m], y[m], r[m], c["contact_mm"], 0.8)
            entry["per_family_radial_contact_mm"][f] = {"value": e["radial_contact_mm"], "contact_touches": e["contact_touches"]}
            if f in c["out_of_range"] and e["radial_contact_mm"] is not None:
                ood_max.append(e["radial_contact_mm"])
        out["holes"][hole] = entry
    pooled = [out["holes"][h]["radial_contact_mm"] for h in "AB"]
    out["pooled_max_mm"] = max(pooled)
    out["out_of_range_max_mm"] = max(ood_max) if ood_max else None
    out["c5_noise_mm"] = max(pooled + ood_max)  # N-4
    out["passed"] = bool(all(v <= c["threshold_mm"] for v in pooled))
    return out


def select_calibration(episodes: list[dict], families: set[str], first: int, forbidden_systems: set[str] = frozenset()) -> list[dict]:
    """The first `first` completed episodes (outcome time) of the given families from the train split
    only, errors dropped (reviewer N-5: never a test or development system)."""
    done = [e for e in episodes if "error" not in e and e.get("touches") and e["family"] in families
            and e.get("split") == "train"]
    done.sort(key=lambda e: (e.get("finished_at") is None, e.get("finished_at") or 0, e["episode"]))
    chosen = done[:first] if first else done
    leaked = sorted({e["system_id"] for e in chosen} & set(forbidden_systems))
    if leaked:
        raise ValueError(f"calibration episodes from test/development systems: {leaked}")
    return chosen


SYSTEM_ID_PATTERN = r"v5-fam-[a-g]-[gd]\d\d"


def check_system_names(pilot: list[dict], calibration: list[dict]) -> list[str]:
    """Reviewer (核对 N-1..N-5, item 1): the pilot and the full layer must name systems the same way, so
    one physical system is one fold group. Both use the generator's group ids (v5-fam-X-gNN train,
    -dNN development); any other form stops the run. Returns the ids shared by the two."""
    import re

    bad = sorted({e["system_id"] for e in pilot + calibration if not re.fullmatch(SYSTEM_ID_PATTERN, e["system_id"].lower())})
    if bad:
        raise ValueError(f"system ids outside the generator's naming {SYSTEM_ID_PATTERN}: {bad}")
    return sorted({e["system_id"].lower() for e in pilot} & {e["system_id"].lower() for e in calibration})


def forbidden_systems(specs: list[str]) -> set[str]:
    """system_group_ids of manifest DIR[:SPLIT,...] entries (the test and development groups)."""
    out = set()
    for spec in specs:
        path, _, splits = spec.partition(":")
        keep = set(splits.split(",")) if splits else None
        out |= {ep["system_group_id"] for ep in json.loads((Path(path) / "episodes.json").read_text())["episodes"]
                if keep is None or ep.get("split") in keep}
    return out


def manifest_family(ep: dict) -> str:
    return normalize_family(ep.get("family") or family_of(ep["system_group_id"]))


def plan_entry(ep: dict, clearance: dict[str, float]) -> dict:
    fam = manifest_family(ep)
    return {"family": fam, "radial_clearance_mm": ep.get("radial_clearance_mm", clearance.get(fam)),
            "hole_offset_uv_mm": ep["latent"]["hole_offset_uv_mm"], "touch_uv_mm": ep.get("touch_uv_mm")}


def _emit(out: dict, path: Path | None) -> None:
    text = json.dumps(out, indent=1, ensure_ascii=False)
    print(text)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")


if __name__ == "__main__":
    main()
