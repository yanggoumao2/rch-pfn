"""Mechanism gate of hypothesis-conditioned rereading (team 2026-12-12, diagnose role).

Does the second pass actually use the first pass's hypotheses, and are those hypotheses as wide as
the evidence allows? Read-only, CPU, hooks only (no repository state changes). Two steps:

  run        python scripts/p_layer_v3/hyp_mech_gate.py run --checkpoint RUN/best.pt \
                 --data data/mainline-v4comb-sim_force --split val --out OUT/records.jsonl \
                 [--fractions -0.5,0.0] [--limit N] [--shard i/n] [--candidates 1,3,5,9,17,33]
  summarize  python scripts/p_layer_v3/hyp_mech_gate.py summarize OUT/records*.jsonl \
                 [--touch-noise-mm 0.21] [--control O4/records*.jsonl] [--output OUT/summary.json]

Per query record, "run" stores (base xy in metres, hole C u/v offsets in mm):
  base     q0 (first pass) and q1 (final) mixture means, first-pass hypotheses, weights and the
           first-pass mixture covariance of hole C (between plus within components), and the
           second-pass candidates when the model draws them (model.hypothesis_source=draws);
  swap  ①  the conditioner receives the hypothesis (and explicit state, when the conditioner reads
           one) of another record with the same query fraction and a different system;
  perturb② the explicit hole pose is shifted by +-delta along base x and y on both paths: the input
           of hypothesis_state and the conditioner's explicit state (read by a forward model);
  K     ④  q1 at each test-time candidate count: forward(candidates=K) when the model supports it
           (hypothesis_source=draws); otherwise, for a two-pass "modes" model, the first K learned
           modes (K <= trained modes; a prefix of the old structure, not a new sampler).
"summarize" computes
  ① follow coefficient   beta = (dq1 . dh) / |dh|^2, dh = donor q0 - own q0 (1 = q1 follows the
                         hypothesis, 0 = q1 ignores it), and the q1 error change under the swap;
  ② contraction          (dq1 . delta) / |delta|^2 and |dq1| / |delta| of the perturbation;
  ③ spread vs posterior  first-pass hypothesis spread (weighted RMS radius of the hypothesis means;
                         and total mixture std) against the known-rotor posterior std of C. The
                         posterior: v4 prior over rotor (shift, turn) as in rotor_reference.py,
                         importance-weighted by the holes touched by the query time. A touch reads
                         its hole's offset along its own probe direction only (+-u or +-v) with
                         Gaussian noise --touch-noise-mm (default 0.21, the r3 radial noise of a
                         contacting touch), so n touches of a hole give sigma / sqrt(n / 2) per
                         axis; centred on the true offset (expected posterior; the readings'
                         sampling noise is not drawn). Touches by fraction (pre-registration v4): -0.5 A x4,
                         -0.375 A4 B1, -0.25 A4 B2, >= 0 A4 B4. Approximation: the real touch is a
                         dead-zone/hinge reading, not a linear Gaussian one, and every touch is
                         taken to read: the posterior is too narrow, the ratio an UPPER bound.
                         Gated on the major axis of the posterior: candidate s.d. along it / its
                         s.d., and |cos| between the two major axes (direction, not only size);
  ④ error vs K           mean q1 error of hole C per candidate count, the best-candidate error
                         (ceiling of any scoring), and the gain minus O4's gain (same candidates,
                         scored without reread) with a paired episode bootstrap;
and a gate verdict (thresholds in GATE; the v4 old checkpoints are the "no use" baseline).
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]  # p_layer_v3, scripts

DIRECTIONS = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}
TOUCHES = {-0.5: {"A": 4}, -0.375: {"A": 4, "B": 1}, -0.25: {"A": 4, "B": 2}}  # >= 0: A4 B4
QUERY_A, QUERY_C0 = -0.5, 0.0
# Gate for a model that claims hypothesis-conditioned rereading (r2-method-diag.md, 组会纪要 四.2).
GATE = {
    "spread_ratio_min": 0.5,      # ③ candidate (or hypothesis) s.d. along the posterior's major axis /
    "spread_ratio_max": 2.5,      #   the posterior's major-axis s.d., after A, in [min, max] (reviewer A-6, A-7)
    "axis_cos_min": 0.7,          # ③ |cos| between the candidates' and the posterior's major axes (A-6)
    "follow_min": 0.1,            # ① beta after A clearly above 0 ...
    "follow_max": 1.0,            # ... and not a copy of the hypothesis
    "follow_drop_min": 0.0,       # ① beta(after A) - beta(C 0%) > 0: less following with more touches
    "swap_harm_min_mm": 0.02,     # ① a wrong hypothesis must hurt q1 after A
    "k_gain_min": 0.05,           # ④ relative error drop from the smallest to the largest K, beyond the
                                  #   control's: more mixture components also average errors away (the
                                  #   old v4 two-pass model's learned-mode prefix gains up to 5-7 % at 0-25 %).
                                  #   Paired episode bootstrap: point >= k_gain_min and 95 % lower end > 0 (A-8);
                                  #   the control is O4 (second_pass: score), nothing else counts (A-3)
    "k_monotone_se": 2.0,         # ④ no K step may raise the error by more than this many bootstrap s.e. (A-9)
    "bootstrap": 1000,
}
CONTROL_SECOND_PASS = "score"  # O4: the same candidates scored by fit, no reread (method, 审-method-阶段1 Q-4)


# ---------------------------------------------------------------- pure analysis (tested) ----

V5_DEV_GROUP = re.compile(r"^v5-fam-[a-z]-d\d+$", re.IGNORECASE)  # out-of-range dev groups (v5dev, v5aedev)
V5_DEV_ROOT = re.compile(r"v5[a-z]*dev", re.IGNORECASE)               # e.g. data/mainline-v5dev-sim_force


def nstar_guard(data: Path, split: str, v5_log: Path) -> str | None:
    """Reviewer ruling 2026-12-13 (裁定-V5门禁1判定集.md, rule 2): gate 1 on the V5 out-of-range dev set
    may only run after n* is fixed, i.e. once <v5_log>/sample-size.json exists. The dev set is
    recognised by the data root's name (v5...dev) or by any record of the requested split that belongs
    to a dev group (v5-fam-X-dNN). Returns the refusal message, or None when the run may go ahead."""
    data = Path(data)
    reason = None
    if any(V5_DEV_ROOT.search(name) for name in {data.name, data.resolve().name}):
        reason = f"data root {data.name} is a V5 dev root"
    manifest = data / "manifest.json"
    if reason is None and manifest.exists():
        for e in json.loads(manifest.read_text()).get("episodes", []):
            if e.get("split") == split and V5_DEV_GROUP.match(str(e.get("system_id", ""))):
                reason = f"split {split} holds V5 dev group {e['system_id']}"
                break
    if reason is None or (Path(v5_log) / "sample-size.json").is_file():
        return None
    return f"refusing gate 1 on the V5 dev set before n*: {reason}, and {Path(v5_log) / 'sample-size.json'} does not exist"


def follow_coefficient(dq1: np.ndarray, dh: np.ndarray, min_norm: float = 0.05) -> np.ndarray:
    """beta per row of [N,2] q1 moves and hypothesis differences (mm); rows with |dh| < min_norm dropped."""
    dq1, dh = np.atleast_2d(dq1), np.atleast_2d(dh)
    norm2 = (dh * dh).sum(1)
    keep = norm2 > min_norm ** 2
    return (dq1[keep] * dh[keep]).sum(1) / norm2[keep]


def contraction(dq1: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """(dq1 . delta) / |delta|^2 per row."""
    dq1, delta = np.atleast_2d(dq1), np.atleast_2d(delta)
    return (dq1 * delta).sum(1) / (delta * delta).sum(1)


def hypothesis_spread(weights: np.ndarray, points: np.ndarray) -> float:
    """Weighted RMS radius of [K,2] hypothesis points about their weighted mean."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    p = np.asarray(points, float)
    mu = (w[:, None] * p).sum(0)
    return float(np.sqrt((w * ((p - mu) ** 2).sum(1)).sum()))


def touches_at(fraction: float) -> dict[str, int]:
    for f, t in TOUCHES.items():
        if abs(fraction - f) < 0.006:  # the importer rounds -0.375 to -0.38 in episode ids
            return t
    if fraction >= -1e-9:
        return {"A": 4, "B": 4}
    raise ValueError(f"no touch schedule for query fraction {fraction}")


class RotorPosterior:
    """Known-rotor posterior of hole C (u/v mm) given holes' readings, by importance sampling."""

    def __init__(self, samples: int = 200_000, seed: int = 20261212, geo: dict | None = None):
        from rotor_reference import offsets_uv, prior_samples  # noqa: PLC0415  (p_layer_v3)
        if geo is None:
            from rotor_probe import rotor_geometry  # noqa: PLC0415
            geo = rotor_geometry()
        shift, turn = prior_samples(geo, np.random.default_rng(seed), samples)
        self.offsets = {h: offsets_uv(geo, h, shift, turn) for h in ("A", "B", "C")}

    def __call__(self, observed: dict[str, np.ndarray], touches: dict[str, int], noise_mm: float,
                 floor_mm: float = 0.02) -> tuple[np.ndarray, float, float]:
        """Posterior mean [2], RMS std (sqrt trace) and effective sample size."""
        mean, cov, ess = self.moments(observed, touches, noise_mm, floor_mm)
        return mean, float(np.sqrt(np.trace(cov))), ess

    def moments(self, observed: dict[str, np.ndarray], touches: dict[str, int], noise_mm: float,
                floor_mm: float = 0.02) -> tuple[np.ndarray, np.ndarray, float]:
        """Posterior mean [2], covariance [2,2] and effective sample size."""
        loglik = np.zeros(len(self.offsets["C"]))
        for hole, n in touches.items():
            sigma = max(noise_mm / math.sqrt(n / 2), floor_mm)  # each touch reads one axis
            loglik -= ((self.offsets[hole] - np.asarray(observed[hole])) ** 2).sum(1) / (2 * sigma ** 2)
        w = np.exp(loglik - loglik.max())
        w /= w.sum()
        c = self.offsets["C"]
        mean = (w[:, None] * c).sum(0)
        dc = c - mean
        return mean, (w[:, None, None] * dc[:, :, None] * dc[:, None, :]).sum(0), float(1.0 / (w * w).sum())


def axis_metrics(weights, points, cov: np.ndarray) -> tuple[float, float]:
    """(s.d. of the points along the posterior's major axis / the posterior's s.d. there,
    |cos| between the points' own major axis and the posterior's). Reviewer A-6: a spread in the
    wrong direction must not pass."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    p = np.asarray(points, float)
    lam, vec = np.linalg.eigh(cov)
    u1, l1 = vec[:, -1], max(lam[-1], 1e-12)
    dp = p - (w[:, None] * p).sum(0)
    ratio = float(np.sqrt((w * (dp @ u1) ** 2).sum()) / np.sqrt(l1))
    own = (w[:, None, None] * dp[:, :, None] * dp[:, None, :]).sum(0)
    if np.trace(own) < 1e-12:
        return ratio, 0.0
    v1 = np.linalg.eigh(own)[1][:, -1]
    return ratio, float(abs(v1 @ u1))


def k_error(row: dict, k) -> float:
    """q1 error (mm) of hole C at candidate count k: the mean over candidate seeds when the record has
    them (k_err_mm), else from the stored q1 (k_q1_uv)."""
    if "k_err_mm" in row:
        return float(row["k_err_mm"][str(k)])
    return float(np.linalg.norm(np.subtract(row["k_q1_uv"][str(k)], row["true_uv"])))


def paired_k_gain(model_rows: list[dict], control_rows: list[dict] | None, draws: int, seed: int = 0) -> dict:
    """K-curve gain (relative error drop from the smallest to the largest common K) of the model, of the
    control, and their difference, with a paired bootstrap over records matched by (system, episode,
    fraction) (A-8); and the model's per-step rises against their bootstrap s.e. (A-9)."""
    def key(r):
        return (r["system_id"], r["episode_id"], round(r["query_fraction"], 3))

    def errors(rows, ks):
        return np.array([[k_error(r, k) for k in ks] for r in rows])

    rng = np.random.default_rng(seed)
    ks = sorted({int(k) for r in model_rows for k in r["k_q1_uv"]})
    if control_rows:
        cmap = {key(r): r for r in control_rows if r.get("k_q1_uv")}
        pairs = [(r, cmap[key(r)]) for r in model_rows if key(r) in cmap]
        ks = sorted(set(ks) & {int(k) for _, c in pairs for k in c["k_q1_uv"]})
        model_rows = [m for m, _ in pairs]
    ks = [k for k in ks if all(str(k) in r["k_q1_uv"] for r in model_rows)]
    if len(ks) < 2 or not model_rows:
        return {"ks": ks, "pairs": 0}
    em = errors(model_rows, ks)
    ec = errors([c for _, c in pairs], ks) if control_rows else None

    def gain(e):
        m = e.mean(0)
        return (m[0] - m[-1]) / m[0]

    idx = rng.integers(0, len(em), (draws, len(em)))
    out = {"ks": ks, "pairs": len(em), "model_errors_mm": em.mean(0).tolist(), "model_gain": float(gain(em))}
    steps = np.diff(em, axis=1)  # [N, len(ks)-1]
    boot_steps = np.stack([steps[i].mean(0) for i in idx])
    se = boot_steps.std(0)
    out["step_rise_mm"] = steps.mean(0).tolist()
    out["step_se_mm"] = se.tolist()
    out["monotone"] = bool(np.all(steps.mean(0) <= GATE["k_monotone_se"] * se + 1e-12))
    if ec is not None:
        boot = np.array([gain(em[i]) - gain(ec[i]) for i in idx])
        out.update({"control_errors_mm": ec.mean(0).tolist(), "control_gain": float(gain(ec)),
                    "gain_difference": float(gain(em) - gain(ec)), "gain_difference_ci": np.percentile(boot, [2.5, 97.5]).tolist()})
    return out


def k_curve_verdict(errors: dict[int, float]) -> dict:
    ks = sorted(errors)
    if len(ks) < 2:
        return {"ks": ks, "gain": None, "monotone": None}
    e = [errors[k] for k in ks]
    rises = [b - a for a, b in zip(e, e[1:])]
    return {"ks": ks, "errors_mm": e, "gain": (e[0] - e[-1]) / e[0] if e[0] > 0 else None,
            "max_rise_mm": max(rises)}


def _xy_mm(v) -> np.ndarray:
    return np.asarray(v[:2], float) * 1000


def summarize_rows(rows: list[dict], posterior: RotorPosterior | None, noise_mm: float,
                   control: list[dict] | None = None) -> dict:
    """control: records of the matched control for the ④ K-curve gain; only O4 (second_pass=score)
    counts for the gate, other controls are reported (mixture-averaging reference)."""
    groups: dict = defaultdict(list)
    for r in rows:
        groups[round(r["query_fraction"], 3)].append(r)
        groups["all"].append(r)
    out = {}
    for key, g in groups.items():
        err = lambda uv, r: float(np.linalg.norm(np.subtract(uv, r["true_uv"])))  # noqa: E731
        s = {"n": len(g), "q0_err_mm": float(np.mean([err(r["q0_uv"], r) for r in g])),
             "q1_err_mm": float(np.mean([err(r["q1_uv"], r) for r in g]))}
        sw = [r for r in g if "swap_q1_base_m" in r]
        if sw:
            dq1 = np.array([_xy_mm(r["swap_q1_base_m"]) - _xy_mm(r["q1_base_m"]) for r in sw])
            dh = np.array([_xy_mm(r["donor_q0_base_m"]) - _xy_mm(r["q0_base_m"]) for r in sw])
            beta = follow_coefficient(dq1, dh)
            s.update({
                "swap_q1_err_mm": float(np.mean([err(r["swap_q1_uv"], r) for r in sw])),
                "swap_move_mm": float(np.linalg.norm(dq1, axis=1).mean()),
                "swap_hyp_distance_mm": float(np.linalg.norm(dh, axis=1).mean()),
                "follow_mean": float(beta.mean()) if len(beta) else None,
                "follow_median": float(np.median(beta)) if len(beta) else None,
                "swap_q0_drift_mm": float(max(np.linalg.norm(_xy_mm(r["swap_q0_base_m"]) - _xy_mm(r["q0_base_m"])) for r in sw)),
            })
            s["swap_harm_mm"] = s["swap_q1_err_mm"] - float(np.mean([err(r["q1_uv"], r) for r in sw]))
        pr = [r for r in g if "pert+x_q1_base_m" in r]
        if pr:
            delta_mm = pr[0]["delta_mm"]
            moves, cc, drift = [], [], []
            for r in pr:
                for name, d in DIRECTIONS.items():
                    dd = np.asarray(d) * delta_mm
                    d1 = _xy_mm(r[f"pert{name}_q1_base_m"]) - _xy_mm(r["q1_base_m"])
                    moves.append(np.linalg.norm(d1) / delta_mm)
                    cc.append(float(contraction(d1, dd)[0]))
                    drift.append(np.linalg.norm(_xy_mm(r[f"pert{name}_q0_base_m"]) - _xy_mm(r["q0_base_m"])))
            acc = np.sort(np.abs(cc))
            s.update({"pert_move_per_delta": float(np.mean(moves)), "contraction_mean": float(np.mean(cc)),
                      "contraction_p95_abs": float(acc[int(0.95 * len(acc)) - 1]), "pert_q0_drift_mm": float(max(drift))})
        s["spread_hyp_mm"] = float(np.mean([hypothesis_spread(r["q0_weights"], r["q0_hyp_uv"]) for r in g]))
        s["neff_hyp"] = float(np.mean([1.0 / np.square(np.asarray(r["q0_weights"]) / np.sum(r["q0_weights"])).sum() for r in g]))
        if all("q0_total_std_mm" in r for r in g):
            s["first_total_std_mm"] = float(np.mean([r["q0_total_std_mm"] for r in g]))
        cand = [r for r in g if r.get("candidates_uv")]
        if cand:
            s["spread_candidates_mm"] = float(np.mean([hypothesis_spread(np.ones(len(r["candidates_uv"])), r["candidates_uv"]) for r in cand]))
        q0_rms = float(np.sqrt(np.mean([err(r["q0_uv"], r) ** 2 for r in g])))
        s["q0_rms_err_mm"] = q0_rms  # method's 交付-阶段1 4.2 normalizer: spread / first-pass actual error
        s["spread_over_q0_rms"] = s["spread_hyp_mm"] / q0_rms if q0_rms > 0 else None
        if "spread_candidates_mm" in s and q0_rms > 0:
            s["candidate_spread_over_q0_rms"] = s["spread_candidates_mm"] / q0_rms
        if posterior is not None and key != "all" and all(r.get("true_holes_uv_mm") for r in g):
            touches = touches_at(float(key))
            stds, errs, exact, axis_ratio, axis_cos = [], [], [], [], []
            for r in g:
                obs = {h: np.asarray(v) for h, v in r["true_holes_uv_mm"].items()}
                mean, cov, _ = posterior.moments(obs, touches, noise_mm)
                stds.append(float(np.sqrt(np.trace(cov))))
                errs.append(np.linalg.norm(mean - np.asarray(r["true_uv"])))
                exact.append(posterior(obs, touches, 0.0)[1])
                pts, w = (r["candidates_uv"], np.ones(len(r["candidates_uv"]))) if r.get("candidates_uv") else (r["q0_hyp_uv"], r["q0_weights"])
                ratio, cos = axis_metrics(w, pts, cov)
                axis_ratio.append(ratio)
                axis_cos.append(cos)
            s["axis_ratio"] = float(np.mean(axis_ratio))
            s["axis_cos"] = float(np.mean(axis_cos))
            s.update({"posterior_std_mm": float(np.mean(stds)), "posterior_std_exact_mm": float(np.mean(exact)),
                      "posterior_mean_err_mm": float(np.mean(errs)), "touches": touches})
            s["spread_ratio"] = s["spread_hyp_mm"] / s["posterior_std_mm"]
            if "spread_candidates_mm" in s:
                s["candidate_spread_ratio"] = s["spread_candidates_mm"] / s["posterior_std_mm"]
        cl = [r for r in g if any(k.startswith("clr_") for k in r)]
        if cl:  # S-3: response of q1 and of the final clearance to the hypothesis clearance
            cases = sorted({k[4:-10] for r in cl for k in r if k.startswith("clr_") and k.endswith("_q1_base_m")})
            s["clearance_response"] = {}
            for c in cases:
                rs = [r for r in cl if f"clr_{c}_q1_base_m" in r]
                move = [float(np.linalg.norm(_xy_mm(r[f"clr_{c}_q1_base_m"]) - _xy_mm(r["q1_base_m"]))) for r in rs]
                d_err = [err(r[f"clr_{c}_q1_uv"], r) - err(r["q1_uv"], r) for r in rs]
                entry = {"q1_move_mm": float(np.mean(move)), "q1_err_change_mm": float(np.mean(d_err))}
                fin = [(r[f"clr_{c}_final_clearance_mm"], r["clearance_final_mm"]) for r in rs
                       if r.get(f"clr_{c}_final_clearance_mm") is not None and r.get("clearance_final_mm") is not None]
                if fin:
                    change = np.array([a - b for a, b in fin])
                    entry["final_clearance_change_mm"] = float(change.mean())
                    if c.startswith("shift"):
                        entry["clearance_follow"] = float(change.mean() / float(c[5:]))  # 1 = copies, 0 = rereads
                s["clearance_response"][c] = entry
        kc = [r for r in g if r.get("k_q1_uv")]
        if kc:
            ks = sorted({int(k) for r in kc for k in r["k_q1_uv"]})
            s["k_curve"] = k_curve_verdict({k: float(np.mean([k_error(r, k) for r in kc if str(k) in r["k_q1_uv"]]))
                                            for k in ks})
            s["k_mode"] = kc[0].get("k_mode")
            best = [r for r in kc if r.get("k_best_err_mm")]
            if best:  # A-7: the error of the candidate nearest the truth, the ceiling of any scoring
                s["k_best_candidate_err_mm"] = {k: float(np.mean([r["k_best_err_mm"][str(k)] for r in best if str(k) in r["k_best_err_mm"]]))
                                                for k in ks}
        out[str(key)] = s
    c0_rows = [r for r in rows if abs(r["query_fraction"] - QUERY_C0) < 1e-6 and r.get("k_q1_uv")]
    if c0_rows:
        out["k_gain_c0"] = paired_k_gain(c0_rows, [r for r in control or [] if abs(r["query_fraction"] - QUERY_C0) < 1e-6],
                                         GATE["bootstrap"])
        out["k_gain_c0"]["control_second_pass"] = sorted({r.get("second_pass") for r in control or []}, key=str)
    out["gate"] = gate(out)
    return out


def gate(summary: dict) -> dict:
    a, c0 = summary.get(str(QUERY_A), {}), summary.get(str(QUERY_C0), {})
    checks = {}
    ratio, cos = a.get("axis_ratio"), a.get("axis_cos")
    checks["③ major-axis spread/posterior after A in [%.1f, %.1f], |cos| >= %.1f" % (
        GATE["spread_ratio_min"], GATE["spread_ratio_max"], GATE["axis_cos_min"])] = (
        None if ratio is None else bool(GATE["spread_ratio_min"] <= ratio <= GATE["spread_ratio_max"] and cos >= GATE["axis_cos_min"]))
    beta = a.get("follow_mean")
    checks["① follow beta after A in [%.2f, %.2f]" % (GATE["follow_min"], GATE["follow_max"])] = (
        None if beta is None else bool(GATE["follow_min"] <= beta <= GATE["follow_max"]))
    checks["① follow drops from A to C 0%"] = (
        None if beta is None or c0.get("follow_mean") is None else bool(beta - c0["follow_mean"] > GATE["follow_drop_min"]))
    harm = a.get("swap_harm_mm")
    checks["① swap harms q1 after A >= %.3f mm" % GATE["swap_harm_min_mm"]] = None if harm is None else bool(harm >= GATE["swap_harm_min_mm"])
    kg = summary.get("k_gain_c0") or {}
    o4 = kg.get("control_second_pass") == [CONTROL_SECOND_PASS]
    # Untested unless the control is O4 (A-3): a gain alone may be mixture averaging, not rereading.
    checks["④ K gain at C 0%% minus O4's >= %.2f, 95%% lower end > 0, monotone" % GATE["k_gain_min"]] = (
        None if not o4 or kg.get("gain_difference") is None
        else bool(kg["gain_difference"] >= GATE["k_gain_min"] and kg["gain_difference_ci"][0] > 0 and kg["monotone"]))
    decided = [v for v in checks.values() if v is not None]
    return {"checks": checks, "passed": bool(decided) and all(decided) and len(decided) == len(checks),
            "untested": [k for k, v in checks.items() if v is None]}


def print_table(summary: dict) -> None:
    cols = [("n", "n", "{:d}"), ("q0", "q0_err_mm", "{:.3f}"), ("q1", "q1_err_mm", "{:.3f}"),
            ("q1swap", "swap_q1_err_mm", "{:.3f}"), ("move", "swap_move_mm", "{:.3f}"),
            ("beta", "follow_mean", "{:+.3f}"), ("beta_med", "follow_median", "{:+.3f}"), ("|dh|", "swap_hyp_distance_mm", "{:.2f}"),
            ("pert/d", "pert_move_per_delta", "{:.4f}"), ("contr", "contraction_mean", "{:+.4f}"),
            ("spread", "spread_hyp_mm", "{:.3f}"), ("cand", "spread_candidates_mm", "{:.3f}"),
            ("mixstd", "first_total_std_mm", "{:.3f}"), ("post", "posterior_std_mm", "{:.3f}"),
            ("post0", "posterior_std_exact_mm", "{:.3f}"), ("ratio", "spread_ratio", "{:.3f}"),
            ("axratio", "axis_ratio", "{:.3f}"), ("axcos", "axis_cos", "{:.3f}")]
    print("frac " + " ".join(f"{c:>8s}" for c, _, _ in cols))
    keys = sorted((k for k in summary if k not in ("gate", "all", "meta", "k_gain_c0")), key=float) + ["all"]
    for k in keys:
        s = summary.get(k, {})
        print(f"{k:>5s} " + " ".join(f"{fmt.format(s[f]):>8s}" if s.get(f) is not None else f"{'-':>8s}" for _, f, fmt in cols))
    for k in keys:
        if summary.get(k, {}).get("k_curve"):
            kc = summary[k]["k_curve"]
            print(f"K curve @{k} ({summary[k].get('k_mode')}): " + ", ".join(f"K={a}:{b:.3f}" for a, b in zip(kc["ks"], kc["errors_mm"]))
                  + f" gain {kc['gain']:.3f} max rise {kc['max_rise_mm']:+.4f}")
            if summary[k].get("k_best_candidate_err_mm"):
                print("   best candidate: " + ", ".join(f"K={a}:{b:.3f}" for a, b in summary[k]["k_best_candidate_err_mm"].items()))
    for k in keys:
        if summary.get(k, {}).get("clearance_response"):
            print(f"clearance @{k}: " + json.dumps(summary[k]["clearance_response"]))
    if summary.get("k_gain_c0"):
        print("K gain at C 0%:", json.dumps(summary["k_gain_c0"]))
    print("gate:", json.dumps(summary["gate"], ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- model side (HP, torch) ----

def shift_hole(x, edge, d_mm, hole_scale: float):
    """Explicit state [B,K,E,X] with the hole's (node 1) position moved by d_mm (base x, y) in both
    pose blocks of every edge touching it (0:2 when it is the edge's first node, 6:8 when second)."""
    import torch

    x = x.clone()
    d = torch.tensor(d_mm, dtype=x.dtype) / (hole_scale * 1000)  # mm -> chart units
    x[:, :, edge[0] == 1, 0:2] += d
    x[:, :, edge[1] == 1, 6:8] += d
    return x


def install_clearance_hook(model) -> dict:
    """S-3: the clearance (mm) each hypothesis carries into the explicit state is shifted by
    clr["shift"] or replaced by clr["value"]. Wraps the model's own _explicit_state, so the column
    position and the chart normalization come from model.py, not from here; both paths that read the
    explicit state (hypothesis_state and the conditioner's forward model) see the change. No-op for
    models without model.clearance_state."""
    clr: dict = {}
    inner = model._explicit_state

    def wrapped(poses, change, clearance, weights):
        if clearance is not None and clr:
            clearance = clearance.clone() + clr["shift"] if "shift" in clr else clearance.clone().fill_(clr["value"])
        return inner(poses, change, clearance, weights)

    model._explicit_state = wrapped
    return clr


def clearance_estimate(belief) -> float | None:
    """Weighted mean clearance (mm) of a belief, None without a clearance head."""
    if getattr(belief, "clearance_mean", None) is None:
        return None
    w = belief.weights[0]
    return float((w * belief.clearance_mean[0]).sum())


def install_hooks(model, edge, hole_scale: float) -> tuple[dict, dict, dict]:
    """Pre-hooks on the second pass's hypothesis entries; returns (captured, swap_in, shift) dicts.

    swap: the conditioner's hypothesis (arg 0) and explicit state (arg 5, read by a forward model) are
    replaced by swap_in["args"]; perturb: shift["d"] (mm) moves the hole in the explicit state on BOTH
    paths, hypothesis_state's input and the conditioner's arg 5 (reviewer A-1: a forward model reads arg 5)."""
    import torch

    captured, swap_in, shift = {}, {}, {}

    def cond_hook(module, hargs):
        # Only the hypothesis (0) and explicit state (5) are kept: the context tokens are large.
        captured["args"] = {n: hargs[n].detach().clone() for n in (0, 5) if len(hargs) > n and torch.is_tensor(hargs[n])}
        new = list(hargs)
        changed = False
        if "args" in swap_in:
            for n, value in swap_in["args"].items():
                new[n] = value
            changed = True
        if "d" in shift and len(hargs) > 5 and torch.is_tensor(hargs[5]):
            new[5] = shift_hole(new[5], edge, shift["d"], hole_scale)
            changed = True
        return tuple(new) if changed else None

    def state_hook(module, hargs):
        if "d" not in shift:
            return None
        return (shift_hole(hargs[0], edge, shift["d"], hole_scale),)

    model.conditioner.register_forward_pre_hook(cond_hook)
    model.hypothesis_state.register_forward_pre_hook(state_hook)
    return captured, swap_in, shift


def run(args) -> None:  # pragma: no cover - needs a checkpoint and data
    refusal = nstar_guard(Path(args.data), args.split, Path(args.v5_log))
    if refusal:
        raise SystemExit(refusal)
    import dataclasses

    import torch
    from mainline_eval import _offset_mm, _true_offset_mm

    from rch_pfn.config import config_from_dict
    from rch_pfn.data import EpisodeDataset, collate_episodes
    from rch_pfn.data.labutopia import split_query_episode_id
    from rch_pfn.losses import scales
    from rch_pfn.runner import build_model, evaluation_sample, load_checkpoint

    torch.set_num_threads(args.threads)
    state = load_checkpoint(Path(args.checkpoint))
    cfg = config_from_dict(state["config"])
    model, _ = build_model(cfg, state, torch.device("cpu"))
    model.eval()
    mcfg = model.cfg
    two_pass = mcfg.rounds == 2
    source = getattr(mcfg, "hypothesis_source", "modes")
    second = getattr(mcfg, "second_pass", "hypothesis")
    params = inspect.signature(model.forward).parameters
    has_candidates = "candidates" in params  # every model since method aa0e311; older code: draws only
    ds = EpisodeDataset(Path(args.data), args.split, cfg)
    edge = model.edge_index
    scale = scales(mcfg, "cpu")
    hole_scale = float(scale[1, 0])
    keep = None if not args.fractions else {round(float(x), 3) for x in args.fractions.split(",")}
    items = []
    for i in range(len(ds)):
        rec = ds.records[i]
        run_id, frac = split_query_episode_id(rec["episode_id"])
        frac = frac if frac is not None else mcfg.recorder_query_fractions[0]
        if keep is None or round(frac, 3) in keep:
            items.append((i, rec["system_id"], run_id, frac))
    if args.limit:
        items = items[: args.limit]
    shard, shards = (int(x) for x in args.shard.split("/"))
    ks = [int(k) for k in args.candidates.split(",")] if args.candidates else []
    if ks and not has_candidates:
        if two_pass and source == "modes" and second == "hypothesis":
            ks = [k for k in ks if k <= mcfg.modes]
            k_mode = "modes-prefix"
        else:
            ks, k_mode = [], None
    else:
        k_mode = ("candidates" if source == "draws" else "kept-modes") if ks else None
    # Non-draws models keep their first K learned modes, K <= modes; larger K are reported flat at
    # K = modes (method 交付-阶段2: the curve of a model without candidates cannot go further).
    k_cap = None if k_mode == "candidates" else mcfg.modes
    seeds = [int(x) for x in args.candidate_seeds.split(",")] if k_mode == "candidates" and "candidate_seed" in params else [0]


    captured, swap_in, shift = install_hooks(model, edge, hole_scale) if two_pass else ({}, {}, {})
    clearance_on = bool(getattr(mcfg, "clearance_state", False)) and two_pass
    clr = install_clearance_hook(model) if clearance_on else {}
    clr_cases = {}
    if clearance_on:
        clr_cases = {f"shift{d:+.2f}": {"shift": d} for d in (float(x) for x in args.clearance_shifts.split(",") if x)}
        clr_cases.update({f"value{v:.3f}": {"value": v} for v in (float(x) for x in args.clearance_values.split(",") if x)})

    def mixture(belief):
        w = belief.weights[0]
        means = belief.mean[0][:, 1, :3] * scale[1, :3]  # [K,3] m
        return w, means, (w[:, None] * means).sum(0)

    def forward(index, k=None, seed=0):
        ev, tg = collate_episodes([evaluation_sample(ds, index, cfg)])
        with torch.no_grad():
            if k is None:
                return model(ev, tg.future_actions)
            if k_mode == "candidates":
                return model(ev, tg.future_actions, candidates=k, **({"candidate_seed": seed} if seed else {}))
            if k_mode == "kept-modes":
                return model(ev, tg.future_actions, candidates=min(k, k_cap))
            saved = model.cfg
            model.cfg = dataclasses.replace(saved, modes=k)
            try:
                return model(ev, tg.future_actions)
            finally:
                model.cfg = saved

    def first_total_std_mm(belief, ref) -> float:
        w, means, mu = mixture(belief)
        idx = slice(6, 9)  # slot 1 translation in the flattened [S*6] chart
        sc = scale[1, :3]
        factor = belief.factor[0][:, idx]
        cov = torch.diag_embed(belief.diagonal[0][:, idx]) + factor @ factor.transpose(-1, -2)
        cov = cov * sc[None, :, None] * sc[None, None, :]
        dm = means - mu
        total = (w[:, None, None] * (cov + dm[:, :, None] * dm[:, None, :])).sum(0).numpy()
        axes = np.asarray([ref["station_axes_base"]["u"], ref["station_axes_base"]["v"]], float)
        return float(np.sqrt(np.trace(axes @ total @ axes.T)) * 1000)

    def describe(index, out) -> dict:
        ref = json.loads(str(ds.arrays(index, archives=True).archives["diagnosis_reference_json"]))
        w, means, _ = mixture(out.first)
        rotor = ref.get("rotor_hole_offsets_uv_m") or {}
        extra = {"true_uv": _true_offset_mm(ref),
                 "true_holes_uv_mm": {h: [x * 1000 for x in v] for h, v in rotor.items() if v is not None},
                 "q0_weights": w.tolist(), "q0_hyp_uv": [_offset_mm(m, ref) for m in means.numpy()],
                 "q0_total_std_mm": first_total_std_mm(out.first, ref)}
        hyp = getattr(out, "hypotheses", None)
        if hyp is not None and source == "draws":
            extra["candidates_uv"] = [_offset_mm(h, ref) for h in (hyp[0][:, 1, :3] * scale[1, :3]).numpy()]
        return ref, extra

    t0 = time.time()
    base, base_clr = {}, {}
    mine_ids = {it[0] for n, it in enumerate(items) if n % shards == shard}
    for i, *_ in items:  # every record: donors may come from other shards
        out = forward(i)
        if clr_cases and i in mine_ids:
            base_clr[i] = (clearance_estimate(out.first), clearance_estimate(out.final))
        base[i] = (mixture(out.first)[2].numpy(), mixture(out.final)[2].numpy(), captured.pop("args", None),
                   describe(i, out) if i in mine_ids else None)
    print(f"base {len(items)} in {time.time() - t0:.0f}s", flush=True)
    by_frac = defaultdict(list)
    for it in items:
        by_frac[round(it[3], 3)].append(it)
    donor = {}
    for lst in by_frac.values():
        for j, it in enumerate(lst):
            for step in range(1, len(lst)):
                c = lst[(j + step) % len(lst)]
                if c[1] != it[1]:
                    donor[it[0]] = c[0]
                    break
    mine = [it for n, it in enumerate(items) if n % shards == shard]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        for n, (i, sid, rid, f) in enumerate(mine):
            q0, q1, _, (ref, extra) = base[i]
            row = {"system_id": sid, "episode_id": rid, "query_fraction": f,
                   "q0_base_m": q0.tolist(), "q1_base_m": q1.tolist(),
                   "q0_uv": _offset_mm(q0, ref), "q1_uv": _offset_mm(q1, ref), **extra,
                   "checkpoint": str(args.checkpoint), "two_pass": two_pass, "source": source, "second_pass": second}
            if two_pass and i in donor and base[donor[i]][2]:
                j = donor[i]
                swap_in["args"] = base[j][2]
                o = forward(i)
                swap_in.clear()
                s0, s1 = mixture(o.first)[2].numpy(), mixture(o.final)[2].numpy()
                row.update({"donor_q0_base_m": base[j][0].tolist(), "swap_q0_base_m": s0.tolist(),
                            "swap_q1_base_m": s1.tolist(), "swap_q1_uv": _offset_mm(s1, ref)})
            if two_pass and not args.no_perturb:
                row["delta_mm"] = args.delta_mm
                for name, d in DIRECTIONS.items():
                    shift["d"] = (d[0] * args.delta_mm, d[1] * args.delta_mm)
                    o = forward(i)
                    shift.clear()
                    row[f"pert{name}_q0_base_m"] = mixture(o.first)[2].tolist()
                    row[f"pert{name}_q1_base_m"] = mixture(o.final)[2].tolist()
            if clr_cases:  # S-3: does the second pass read the hypothesis clearance?
                row["clearance_first_mm"], row["clearance_final_mm"] = base_clr.get(i, (None, None))
                for name, case in clr_cases.items():
                    clr.update(case)
                    o = forward(i)
                    clr.clear()
                    row[f"clr_{name}_q1_base_m"] = mixture(o.final)[2].tolist()
                    row[f"clr_{name}_q1_uv"] = _offset_mm(mixture(o.final)[2].numpy(), ref)
                    row[f"clr_{name}_final_clearance_mm"] = clearance_estimate(o.final)
            if ks:
                row["k_mode"], row["k_seeds"], row["k_cap"] = k_mode, seeds, k_cap
                row["k_q1_uv"], row["k_err_mm"], row["k_best_err_mm"] = {}, {}, {}
                true = np.asarray(row["true_uv"])
                for k in ks:
                    q1s, best = [], []
                    for seed in seeds:  # method: average the mechanism curves over candidate seeds 0..4
                        o = forward(i, k, seed)
                        q1s.append(_offset_mm(mixture(o.final)[2].numpy(), ref))
                        hyp = getattr(o, "hypotheses", None)
                        cand = ((hyp[0][:, 1, :3] * scale[1, :3]).numpy() if hyp is not None and k_mode == "candidates"
                                else mixture(o.final)[1].numpy())
                        best.append(min(np.linalg.norm(np.subtract(_offset_mm(c, ref), true)) for c in cand))
                    row["k_q1_uv"][str(k)] = q1s[0]
                    row["k_err_mm"][str(k)] = float(np.mean([np.linalg.norm(np.subtract(q, true)) for q in q1s]))
                    row["k_best_err_mm"][str(k)] = float(np.mean(best))
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if n % 25 == 0:
                print(f"{n}/{len(mine)} {time.time() - t0:.0f}s", flush=True)
    print(f"done {len(mine)} in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--split", default="val")
    r.add_argument("--v5-log", default="logs/mainline/v5", help="V5 log dir; the dev set needs its sample-size.json (n*)")
    r.add_argument("--out", required=True)
    r.add_argument("--fractions", default="")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--shard", default="0/1", help="i/n: this process writes every n-th record from i")
    r.add_argument("--delta-mm", type=float, default=0.3)
    r.add_argument("--no-perturb", action="store_true")
    r.add_argument("--candidates", default="", help="comma list of test-time candidate counts (④); odd, e.g. 1,3,5,9,17,33 (A-2)")
    r.add_argument("--clearance-shifts", default="0.1,-0.1", help="S-3: shift every hypothesis clearance by these mm")
    r.add_argument("--clearance-values", default="0.245,0.82",
                   help="S-3: replace every hypothesis clearance by another family's (mm; v5 a and g)")
    r.add_argument("--candidate-seeds", default="0,1,2,3,4", help="candidate_seed values averaged in the K curve (draws)")
    r.add_argument("--threads", type=int, default=4)
    s = sub.add_parser("summarize")
    s.add_argument("records", nargs="+", type=Path)
    s.add_argument("--touch-noise-mm", type=float, default=0.21, help="reading noise of one touch along its direction")
    s.add_argument("--posterior-samples", type=int, default=200_000)
    s.add_argument("--no-posterior", action="store_true")
    s.add_argument("--output", type=Path)
    s.add_argument("--control", type=Path, nargs="+", help="records of the matched control (O4) for the ④ K-curve gain")
    args = parser.parse_args()
    if args.cmd == "run":
        sys.path.insert(0, str(HERE.parents[1] / "src"))
        run(args)
        return
    rows, bad = [], 0
    for p in args.records:
        for line in p.read_text(errors="replace").splitlines():
            try:
                rows.append(json.loads(line)) if line.strip() else None
            except json.JSONDecodeError:  # a run cut short (crash, reboot) leaves a broken line
                bad += 1
    if bad:
        print(f"skipped {bad} unreadable lines", file=sys.stderr)
    posterior = None if args.no_posterior else RotorPosterior(args.posterior_samples)
    control = None
    if args.control:
        control = [json.loads(line) for p in args.control for line in p.read_text(errors="replace").splitlines() if line.strip()]
    summary = summarize_rows(rows, posterior, args.touch_noise_mm, control)
    summary["meta"] = {"records": [str(p) for p in args.records], "rows": len(rows), "touch_noise_mm": args.touch_noise_mm,
                       "posterior_samples": None if args.no_posterior else args.posterior_samples, "gate_thresholds": GATE}
    print_table(summary)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
