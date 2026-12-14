"""External baselines B1 / B1b for V5 (baseline role, team-20261213). numpy only; no network training.

B1  classical geometry. Known rotor geometry (scripts/p_layer_v3/rotor_probe.rotor_geometry, read-only import),
    unknown rotor (shift x, shift y, turn) and unknown radial clearance g (label mm). Per touch k at hole h
    with command c_k (hole u/v, mm) the tip sits at r_k = c_k - o_h(shift, turn) + b_h (b_h: mean in-hand
    bias per hole, calibrated on train) and the liner pushes it toward the axis by
        push_k = slope * max(0, |r_k| - (alpha + beta * g)) + c0,    d_k = -push_k * r_k / |r_k|
    (the hinge of v5_pilot_check, fitted on train touches with the true r and d). The observation is d_hat_k,
    a per-hole ridge from the model-visible reading (63 tracking residuals + 27 grip forces + command) to d,
    fitted on train. Hole C's offset follows from the rotor fit: o_C(shift, turn).
      B1-LS     bounded multi-start Gauss-Newton on sum_k |(d_hat_k - d_k(theta)) / sigma_h|^2.
      B1-Bayes  posterior over prior samples (generator prior: shift disk 1 mm, turn +-1 deg, every hole
                offset <= 1.5 mm; g uniform on M's prior [0.17, 0.95], label units),
                Gaussian likelihood with sigma_h^2 = reading error^2 + hinge misfit^2 (both from train).
                Reports the posterior mean and covariance of hole C (coverage m2 = e' S^-1 e <= 5.991 and
                det(S)^(1/4), as supp_eval v2b for the O arms) and the clearance posterior (mixture-CDF value at the
                truth; covered if in [0.025, 0.975], lead ruling 裁定-间隙覆盖口径.md; mean +- 1.96 sd report only).
      B1'-LS / B1'-Bayes (B1p-*): B1 with the in-hand bias as an unknown per episode and hole (2-D for A, 2-D for B)
                under a Gaussian prior (per-hole mean and covariance of the per-episode bias on train). Added after
                looking at validation (B1 did not improve with the true push or the true clearance; the in-hand bias
                varies by ~0.6 mm per episode and drifts between A and B): reviewer 审-B1开发结果val与dev.md, lead
                12-13, one change only. Train's r (simulator truth) only sets the prior; inference reads the
                sanitized touches (VISIBLE_KEYS), asserted in d_hat().
      diagnostics (not baselines; use simulator truth): B1-LS with the true d ("truepush"), B1-LS with the
                true clearance ("knownclear").
B1b readout regression, no geometry. Episode features = the 8 touches in schedule order, each
    [command (2), d_hat (2)] -> 32; ridge to hole C's offset: linear (32) and quadratic (32 + 528 products).
    B1b-raw: ridge on the 8 raw touch readings (8 x 92 = 736). Lambda by 5-fold group cross-validation inside
    train (groups = system groups); validation and the out-of-range dev set only report.
    B1b-GP: Gaussian-process regression on the same 32 features (standardized on train), isotropic RBF kernel plus
    noise, one GP per output axis; length scale and noise ratio on a fixed grid by the train marginal likelihood
    (signal variance profiled out). 32 rather than 736 inputs: ~375 train episodes, and the same input as lin/quad
    (reviewer 审-外部基线清单第2版.md). Predictive mean and diagonal covariance -> the same coverage as B1-Bayes.

Units: clearance in label mm = the manifest's radial_clearance_mm as is (tube OD 21.91), the unit of M's prior and
of every V5 number (reviewer must-fix 1, lead 12-13). Physical = label + 0.145 (approximate, not geometry-verified)
is only a note in reports; it is never added here.

Rules: fit() only accepts rows with split == "train"; evaluate() never refits. Truth = the recorded hole C
offset (mouth_offset_uv_mm["C"] in the simulator log, the quantity mainline_eval scores).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/c/Users/49459/Documents/Codex/2026-10-25/pfn-astra-orchestrator-github")


def _add_repo(repo: Path) -> None:
    for p in (repo / "scripts" / "p_layer_v3", repo / "scripts"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


_add_repo(Path(__import__("os").environ.get("RCH_PFN_REPO", str(REPO))))
from rotor_probe import rotor_geometry  # noqa: E402
from rotor_reference import offsets_uv, prior_samples  # noqa: E402

G_PRIOR = (0.17, 0.95)  # M's clearance prior, label units (V5 pre-registration section 5)
CHI2_2_95 = 5.991
GP_LENGTHS = (0.5, 1.0, 2.0, 4.0, 8.0)   # x sqrt(feature count), standardized inputs
GP_NOISE = (1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0)
SHIFT_MAX, TURN_MAX = 1.0, 1.0
LAMBDAS = (1e-3, 3e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)  # 1e-3, 3e-3 added after validation (reviewer)
VISIBLE_KEYS = frozenset({"k", "hole", "cmd_mm", "residual_mrad", "grip_n"})
FORBIDDEN_KEYS = frozenset({"r_mm", "d_mm", "hole_offset_mm", "force_n", "entered", "_d_hat_oof"})
BW_FLOOR = np.array([0.01, 0.01, 0.005, 0.005, 0.02, 0.02, 0.02, 0.02])
HOLES_TOUCHED = ("A", "B")
TOUCHES = 8
ESS_MIN = 100.0  # below this the prior-sample posterior is refined (B1.refine), at most REFINE_ROUNDS times
REFINE_ROUNDS = 8  # 8-D B1' needs several re-centred rounds (synthetic: ESS 2-39 after 3, 54-147 after <=8)


# ------------------------------------------------------------------------------------- helpers ----

def sanitize(e: dict) -> dict:
    """The inference view of an episode: touches reduced to the model-visible keys (no simulator truth)."""
    return {"_sanitized": True, "touches": [{k: v for k, v in t.items() if k in VISIBLE_KEYS} for t in e["touches"]]}


def touch_reading(t: dict) -> np.ndarray:
    """Model-visible reading of a touch: 63 residuals + 27 grip forces + command (= v5_pilot_check full features)."""
    return np.r_[t["residual_mrad"], t["grip_n"], t["cmd_mm"]].astype(float)


def group_folds(groups: np.ndarray, folds: int, seed: int = 0) -> np.ndarray:
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(ug)
    fold = {g: i % folds for i, g in enumerate(ug)}
    return np.array([fold[g] for g in groups])


def ridge_fit(x: np.ndarray, y: np.ndarray, lam: float):
    mu, sd = x.mean(0), x.std(0) + 1e-9
    xt = np.c_[(x - mu) / sd, np.ones(len(x))]
    reg = lam * np.eye(xt.shape[1])
    reg[-1, -1] = 0.0  # intercept not shrunk
    w = np.linalg.solve(xt.T @ xt + reg, xt.T @ y)
    return lambda z: np.c_[(np.atleast_2d(z) - mu) / sd, np.ones(len(np.atleast_2d(z)))] @ w


def ridge_select(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int = 5, lams=LAMBDAS):
    """Lambda by group CV (mean squared error); returns (lambda, out-of-fold predictions, full-data model)."""
    f = group_folds(groups, min(folds, len(np.unique(groups))))
    best = None
    for lam in lams:
        oof = np.zeros_like(y, dtype=float)
        for i in np.unique(f):
            tr, te = f != i, f == i
            oof[te] = ridge_fit(x[tr], y[tr], lam)(x[te])
        mse = float(((oof - y) ** 2).mean())
        if best is None or mse < best[0]:
            best = (mse, lam, oof)
    return best[1], best[2], ridge_fit(x, y, best[1])


def quadratic(f: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(f.shape[1])
    return np.c_[f, f[:, i] * f[:, j]]


def hinge_push(dist, knee, slope, c0):
    return slope * np.maximum(0.0, dist - knee) + c0


def fit_hinge_joint(dist, push, g, alphas=None, betas=None) -> dict:
    """push = slope * max(0, dist - (alpha + beta * g)) + c0 over all train touches (grid alpha, beta)."""
    alphas = np.arange(-0.5, 1.5, 0.01) if alphas is None else alphas
    betas = np.arange(0.0, 2.51, 0.05) if betas is None else betas
    best = None
    for b in betas:
        knee = alphas[:, None] + b * g[None]
        x = np.maximum(0.0, dist[None] - knee)
        xm, ym = x.mean(1, keepdims=True), push.mean()
        sxx = ((x - xm) ** 2).sum(1)
        sxy = ((x - xm) * (push - ym)[None]).sum(1)
        slope = np.where(sxx > 0, sxy / np.where(sxx > 0, sxx, 1), 0.0)
        c0 = ym - slope * xm[:, 0]
        sse = (((slope[:, None] * x + c0[:, None]) - push[None]) ** 2).sum(1)
        i = int(np.argmin(sse))
        if best is None or sse[i] < best[0]:
            best = (float(sse[i]), float(alphas[i]), float(b), float(slope[i]), float(c0[i]))
    syy = float(((push - push.mean()) ** 2).sum()) or 1e-12
    return {"alpha_mm": best[1], "beta": best[2], "slope": best[3], "c0_mm": best[4], "r2": 1 - best[0] / syy}


# --------------------------------------------------------------------------------- the model ----

class B1:
    def __init__(self, geo: dict | None = None):
        self.geo = geo or rotor_geometry()

    # forward model: theta [N, 4] = shift x, shift y (mm), turn (deg), g (label mm) -> d [N, K, 2]
    def predict_d(self, theta: np.ndarray, cmd: np.ndarray, holes: list[str]) -> np.ndarray:
        theta = np.atleast_2d(theta)
        out = np.zeros((len(theta), len(holes), 2))
        hz = self.hinge
        for h in set(holes):
            idx = [k for k, x in enumerate(holes) if x == h]
            o = offsets_uv(self.geo, h, theta[:, :2], theta[:, 2])                      # [N, 2]
            if theta.shape[1] == 8:   # B1': per-sample in-hand bias, A in cols 4:6, B in 6:8
                bias = theta[:, 4:6] if h == "A" else theta[:, 6:8]
                r = cmd[idx][None] - o[:, None] + bias[:, None]                           # [N, k, 2]
            else:
                r = cmd[idx][None] - o[:, None] + self.bias[h][None, None]                # [N, k, 2]
            n = np.linalg.norm(r, axis=2).clip(1e-9)
            push = hinge_push(n, hz["alpha_mm"] + hz["beta"] * theta[:, 3:4], hz["slope"], hz["c0_mm"])
            out[:, idx] = -push[..., None] * r / n[..., None]
        return out

    def c_offset(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        return offsets_uv(self.geo, "C", theta[:, :2], theta[:, 2])

    # ------------------------------------------------------------------------------------ fit ----
    def fit(self, episodes: list[dict], folds: int = 5) -> dict:
        bad = sorted({e.get("split") for e in episodes} - {"train"})
        if bad:
            raise ValueError(f"fit() takes train episodes only, got splits {bad}")
        eps = [e for e in episodes if usable(e)]
        rows = [(e, t) for e in eps for t in e["touches"]]
        # in-hand bias per hole: r - (cmd - offset); sign convention checked on train
        self.bias, self.check, self.bias_prior = {}, {}, {}
        for h in HOLES_TOUCHED:
            sel = [(e, t) for e, t in rows if t["hole"] == h]
            r = np.array([t["r_mm"] for _, t in sel])
            pred = np.array([np.subtract(t["cmd_mm"], t["hole_offset_mm"]) for _, t in sel])
            alt = np.array([np.add(t["cmd_mm"], t["hole_offset_mm"]) for _, t in sel])
            res, res_alt = r - pred, r - alt
            self.check[h] = {"rms_cmd_minus_offset_mm": float(np.sqrt((res ** 2).sum(1).mean())),
                             "rms_cmd_plus_offset_mm": float(np.sqrt((res_alt ** 2).sum(1).mean())),
                             "bias_mm": res.mean(0).tolist(), "sd_mm": res.std(0).tolist()}
            if self.check[h]["rms_cmd_minus_offset_mm"] > self.check[h]["rms_cmd_plus_offset_mm"]:
                raise ValueError(f"hole {h}: r is closer to cmd + offset; the sign convention is wrong: {self.check[h]}")
            self.bias[h] = res.mean(0)
            # B1' prior: per-episode mean bias of this hole (simulator truth on train only)
            per_ep = {}
            for (e, _), v in zip(sel, res):
                per_ep.setdefault(e["episode"], []).append(v)
            m = np.array([np.mean(v, 0) for v in per_ep.values()])
            self.bias_prior[h] = (m.mean(0), np.cov(m.T) + 1e-6 * np.eye(2))
            self.check[h]["per_episode_bias_mean_mm"] = m.mean(0).tolist()
            self.check[h]["per_episode_bias_cov_mm2"] = np.cov(m.T).tolist()
        # hinge on true r, d (label clearance)
        r = np.array([t["r_mm"] for _, t in rows])
        d = np.array([t["d_mm"] for _, t in rows])
        g = np.array([e["clearance_mm"] for e, _ in rows])
        n = np.linalg.norm(r, axis=1).clip(1e-9)
        push = -(d * r).sum(1) / n
        self.hinge = fit_hinge_joint(n, push, g)
        hinge_d = -hinge_push(n, self.hinge["alpha_mm"] + self.hinge["beta"] * g, self.hinge["slope"],
                              self.hinge["c0_mm"])[:, None] * r / n[:, None]
        # per-hole reading model d_hat = ridge(reading)
        self.reader, self.sigma, self.reader_info = {}, {}, {}
        for h in HOLES_TOUCHED:
            idx = [i for i, (_, t) in enumerate(rows) if t["hole"] == h]
            x = np.array([touch_reading(rows[i][1]) for i in idx])
            y = d[idx]
            grp = np.array([rows[i][0]["system_id"] for i in idx])
            lam, oof, model = ridge_select(x, y, grp, folds)
            self.reader[h] = model
            for j, i in enumerate(idx):
                rows[i][1]["_d_hat_oof"] = oof[j]
            read_sd = np.sqrt(((oof - y) ** 2).mean(0))
            hinge_sd = np.sqrt(((hinge_d[idx] - y) ** 2).mean(0))
            self.sigma[h] = np.sqrt(read_sd ** 2 + hinge_sd ** 2)
            self.reader_info[h] = {"lambda": lam, "lambda_at_grid_edge": lam == min(LAMBDAS),
                                   "touches": len(idx), "read_rmse_mm": read_sd.tolist(),
                                   "hinge_misfit_rmse_mm": hinge_sd.tolist(), "sigma_mm": self.sigma[h].tolist()}
        # B1b on out-of-fold d_hat (as noisy as at test time)
        grp = np.array([e["system_id"] for e in eps])
        y = np.array([e["c_offset_mm"] for e in eps])
        f32 = np.array([episode_features(e, None) for e in eps])
        raw = np.array([np.concatenate([touch_reading(t) for t in sorted(e["touches"], key=lambda t: t["k"])]) for e in eps])
        self.b1b, self.b1b_info = {}, {}
        for name, x in (("B1b-lin", f32), ("B1b-quad", quadratic(f32)), ("B1b-raw", raw)):
            lam, oof, model = ridge_select(x, y, grp, folds)
            self.b1b[name] = model
            self.b1b_info[name] = {"lambda": lam, "lambda_at_grid_edge": lam in (min(LAMBDAS), max(LAMBDAS)),
                                   "features": int(x.shape[1]),
                                   "train_oof_error_mm": float(np.linalg.norm(oof - y, axis=1).mean())}
        self.gp = GP().fit(f32, y)
        self.b1b_info["B1b-GP"] = self.gp.info
        self.prior_c_mean = y.mean(0)
        return {"episodes": len(eps), "skipped": len(episodes) - len(eps), "touch_check": self.check,
                "hinge": self.hinge, "reader": self.reader_info, "b1b": self.b1b_info,
                "train_c_mean_mm": self.prior_c_mean.tolist()}

    # ----------------------------------------------------------------------------------- read ----
    def d_hat(self, e: dict) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
        if not e.get("_sanitized") or any(FORBIDDEN_KEYS & set(t) for t in e["touches"]):
            raise ValueError("inference must read sanitize(episode): simulator truth is not an input")
        ts = sorted(e["touches"], key=lambda t: t["k"])
        cmd = np.array([t["cmd_mm"] for t in ts], float)
        holes = [t["hole"] for t in ts]
        dh = np.array([self.reader[t["hole"]](touch_reading(t)[None])[0] for t in ts])
        sig = np.array([self.sigma[h] for h in holes])
        return cmd, dh, holes, sig

    def least_squares(self, cmd, obs, holes, sig, g_fixed: float | None = None, iters: int = 30,
                      hand: bool = False) -> np.ndarray:
        lo = [-SHIFT_MAX, -SHIFT_MAX, -TURN_MAX, G_PRIOR[0]]
        hi = [SHIFT_MAX, SHIFT_MAX, TURN_MAX, G_PRIOR[1]]
        free = [0, 1, 2] if g_fixed is not None else [0, 1, 2, 3]
        gs = [g_fixed] if g_fixed is not None else list(np.linspace(*G_PRIOR, 5))
        starts = [[sx, sy, tu, g] for g in gs for tu in (-0.6, 0.0, 0.6)
                  for sx, sy in ((0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5))]
        if hand:  # B1': bias of A then B, started at the prior mean, bounded to +-5 s.d.
            mA, cA = self.bias_prior["A"]
            mB, cB = self.bias_prior["B"]
            sdA, sdB = np.sqrt(np.diag(cA)), np.sqrt(np.diag(cB))
            lo += list(mA - 5 * sdA) + list(mB - 5 * sdB)
            hi += list(mA + 5 * sdA) + list(mB + 5 * sdB)
            free += [4, 5, 6, 7]
            starts = [x + list(mA) + list(mB) for x in starts]
            whA, whB = np.linalg.inv(np.linalg.cholesky(cA)), np.linalg.inv(np.linalg.cholesky(cB))
        lo, hi, starts = np.array(lo), np.array(hi), np.array(starts, float)
        dim = starts.shape[1]

        def resid(th):
            r = ((obs[None] - self.predict_d(th, cmd, holes)) / sig[None]).reshape(len(th), -1)
            if hand:
                r = np.c_[r, (th[:, 4:6] - mA) @ whA.T, (th[:, 6:8] - mB) @ whB.T]
            return r

        x = starts.copy()
        mu = np.full(len(x), 1e-2)
        cost = (resid(x) ** 2).sum(1)
        for _ in range(iters):
            r0 = resid(x)
            jac = np.stack([(resid(x + 1e-4 * np.eye(dim)[j]) - r0) / 1e-4 for j in free], 2)
            jt = jac.transpose(0, 2, 1)
            a = jt @ jac + mu[:, None, None] * np.eye(len(free))[None]
            step = -np.linalg.solve(a, jt @ r0[..., None])[..., 0]
            new = x.copy()
            new[:, free] += step
            new = np.clip(new, lo, hi)
            sh = np.linalg.norm(new[:, :2], axis=1)
            new[:, :2] *= np.minimum(1.0, SHIFT_MAX / sh.clip(1e-12))[:, None]
            c_new = (resid(new) ** 2).sum(1)
            ok = c_new < cost
            x[ok], cost[ok] = new[ok], c_new[ok]
            mu = np.where(ok, mu / 3, mu * 4)
        return x[int(np.argmin(cost))]

    def bayes(self, cmd, obs, holes, sig, samples: np.ndarray, c_samples: np.ndarray, chunk: int = 50000) -> dict:
        ll = np.empty(len(samples))
        for i in range(0, len(samples), chunk):
            pd = self.predict_d(samples[i:i + chunk], cmd, holes)
            ll[i:i + chunk] = -0.5 * (((obs[None] - pd) / sig[None]) ** 2).sum((1, 2))
        w = np.exp(ll - ll.max())
        w /= w.sum()
        refined = 0
        while 1 / (w ** 2).sum() < ESS_MIN and refined < REFINE_ROUNDS:  # B1' (8-D) may need more than one round
            samples, c_samples, w = self.refine(cmd, obs, holes, sig, samples, w, seed=7 + refined)
            refined += 1
        mean = (w[:, None] * c_samples).sum(0)
        dev = c_samples - mean
        cov = (w[:, None, None] * dev[:, :, None] * dev[:, None, :]).sum(0)
        g_mean = float((w * samples[:, 3]).sum())
        return {"c": mean, "c_cov": cov, "g": g_mean, "g_samples": samples[:, 3], "w": w, "refined": refined,
                "g_sd": float(np.sqrt((w * (samples[:, 3] - g_mean) ** 2).sum())), "ess": float(1 / (w ** 2).sum())}

    def in_prior(self, s: np.ndarray) -> np.ndarray:
        ok = (np.linalg.norm(s[:, :2], axis=1) <= SHIFT_MAX) & (np.abs(s[:, 2]) <= TURN_MAX)
        ok &= (s[:, 3] >= G_PRIOR[0]) & (s[:, 3] <= G_PRIOR[1])
        for h in ("A", "B", "C"):
            ok &= np.linalg.norm(offsets_uv(self.geo, h, s[:, :2], s[:, 2]), axis=1) <= 1.5
        return ok

    def refine(self, cmd, obs, holes, sig, samples, w, n: int = 100000, top: int = 200, seed: int = 7):
        """Low effective sample size: one importance step with a Gaussian-mixture proposal around the top
        prior samples (bandwidth = 0.25 x the weighted spread, floored); weights = prior x likelihood / q.
        The prior is uniform on its support, so it enters as an indicator."""
        rng = np.random.default_rng(seed)
        dim = samples.shape[1]
        idx = np.argsort(w)[-top:]
        cen, cw = samples[idx], w[idx] / w[idx].sum()
        spread = np.sqrt((cw[:, None] * (cen - (cw[:, None] * cen).sum(0)) ** 2).sum(0))
        bw = np.maximum(0.25 * spread, BW_FLOOR[:dim])
        pick = rng.choice(top, n, p=cw)
        new = cen[pick] + rng.normal(size=(n, dim)) * bw
        ok = self.in_prior(new)
        new = new[ok]
        live = cw > 0
        cen, cw = cen[live], cw[live]
        # log q up to a constant (the Gaussian normaliser is the same for every component): log-sum-exp
        # over components via the squared-distance expansion |x - c|^2 = |x|^2 - 2 x.c + |c|^2 (scaled by bw)
        # computed in row blocks of 8192 to keep memory small (100000 x 200 float64 blocks swapped on a 6 GB box)
        xs, cs = new / bw, cen / bw
        logq = np.empty(len(xs))
        lcw, c2 = np.log(cw)[None], (cs ** 2).sum(1)[None]
        for i in range(0, len(xs), 8192):
            xb = xs[i:i + 8192]
            comp = lcw - 0.5 * ((xb ** 2).sum(1)[:, None] - 2 * xb @ cs.T + c2)
            m = comp.max(1)
            logq[i:i + 8192] = m + np.log(np.exp(comp - m[:, None]).sum(1))
        pd = self.predict_d(new, cmd, holes)
        ll = -0.5 * (((obs[None] - pd) / sig[None]) ** 2).sum((1, 2))
        lw = ll + self.log_bias_prior(new) - logq
        w2 = np.exp(lw - lw.max())
        return new, self.c_offset(new), w2 / w2.sum()

    def log_bias_prior(self, s: np.ndarray) -> np.ndarray:
        """Gaussian log density (up to a constant) of B1''s bias columns; 0 for 4-column (B1) samples."""
        if s.shape[1] < 8:
            return np.zeros(len(s))
        out = np.zeros(len(s))
        for h, cols in (("A", slice(4, 6)), ("B", slice(6, 8))):
            m, c = self.bias_prior[h]
            d = s[:, cols] - m
            out -= 0.5 * (d * np.linalg.solve(c, d.T).T).sum(1)
        return out

    def prior_draws(self, n: int, seed: int, hand: bool = False) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        shift, turn = prior_samples(self.geo, rng, int(n * 1.6))
        shift, turn = shift[:n], turn[:n]
        g = rng.uniform(*G_PRIOR, len(turn))
        s = np.c_[shift, turn, g]
        if hand:  # B1': bias drawn from its train prior, own stream
            rb = np.random.default_rng(seed + 1)
            s = np.c_[s, rb.multivariate_normal(*self.bias_prior["A"], len(s)),
                      rb.multivariate_normal(*self.bias_prior["B"], len(s))]
        return s, self.c_offset(s)

    # ------------------------------------------------------------------------------- evaluate ----
    def evaluate(self, episodes: list[dict], samples: int = 200000, seed: int = 20261213, diagnostics: bool = True,
                 hand: bool = True) -> list[dict]:
        """hand=False skips B1' (unit tests of the other estimators only; every real run uses the default True)."""
        smp, csmp = self.prior_draws(samples, seed)
        smp8, csmp8 = self.prior_draws(samples, seed, hand=True) if hand else (None, None)
        out = []
        for e in episodes:
            row = {"episode": e["episode"], "split": e["split"], "family": e["family"], "system_id": e["system_id"],
                   "clearance_mm": e["clearance_mm"]}
            if not usable(e):
                row["missing"] = "touches"
                out.append(row)
                continue
            truth = np.asarray(e["c_offset_mm"], float)
            row["truth_c_mm"] = truth.tolist()
            cmd, dh, holes, sig = self.d_hat(sanitize(e))
            preds = {"nominal": np.zeros(2), "train-mean": self.prior_c_mean}
            th = self.least_squares(cmd, dh, holes, sig)
            preds["B1-LS"] = self.c_offset(th)[0]
            row["B1-LS_g_mm"] = float(th[3])
            b = self.bayes(cmd, dh, holes, sig, smp, csmp)
            preds["B1-Bayes"] = b["c"]
            g_true = float(e["clearance_mm"])
            pit = float(b["w"][b["g_samples"] <= g_true].sum())
            row.update({"B1-Bayes_g_mm": b["g"], "B1-Bayes_g_sd_mm": b["g_sd"], "B1-Bayes_ess": b["ess"],
                        "B1-Bayes_refined": b["refined"], **coverage("B1-Bayes", b["c"], b["c_cov"], truth),
                        "B1-Bayes_g_pit": pit, "B1-Bayes_g_covered": bool(0.025 <= pit <= 0.975),
                        "B1-Bayes_g_covered_1p96": bool(abs(g_true - b["g"]) <= 1.96 * b["g_sd"])})
            for tag, hand_smp, hand_c in ((("B1p", smp8, csmp8),) if hand else ()):
                thp = self.least_squares(cmd, dh, holes, sig, hand=True)
                preds[f"{tag}-LS"] = self.c_offset(thp)[0]
                row[f"{tag}-LS_g_mm"] = float(thp[3])
                bp = self.bayes(cmd, dh, holes, sig, hand_smp, hand_c)
                preds[f"{tag}-Bayes"] = bp["c"]
                pit = float(bp["w"][bp["g_samples"] <= g_true].sum())
                row.update({f"{tag}-Bayes_g_mm": bp["g"], f"{tag}-Bayes_g_sd_mm": bp["g_sd"], f"{tag}-Bayes_ess": bp["ess"],
                            f"{tag}-Bayes_refined": bp["refined"], **coverage(f"{tag}-Bayes", bp["c"], bp["c_cov"], truth),
                            f"{tag}-Bayes_g_pit": pit, f"{tag}-Bayes_g_covered": bool(0.025 <= pit <= 0.975),
                            f"{tag}-Bayes_g_covered_1p96": bool(abs(g_true - bp["g"]) <= 1.96 * bp["g_sd"])})
            f32 = episode_features(sanitize(e), self)[None]
            preds["B1b-lin"] = self.b1b["B1b-lin"](f32)[0]
            preds["B1b-quad"] = self.b1b["B1b-quad"](quadratic(f32))[0]
            gm, gv = self.gp.predict(f32)
            preds["B1b-GP"] = gm[0]
            row.update(coverage("B1b-GP", gm[0], np.diag(gv[0]), truth))
            raw = np.concatenate([touch_reading(t) for t in sorted(sanitize(e)["touches"], key=lambda t: t["k"])])[None]
            preds["B1b-raw"] = self.b1b["B1b-raw"](raw)[0]
            if diagnostics:
                ts = sorted(e["touches"], key=lambda t: t["k"])
                dtrue = np.array([t["d_mm"] for t in ts], float)
                preds["diag-truepush-LS"] = self.c_offset(self.least_squares(cmd, dtrue, holes, sig))[0]
                preds["diag-knownclear-LS"] = self.c_offset(
                    self.least_squares(cmd, dh, holes, sig, g_fixed=float(np.clip(e["clearance_mm"], *G_PRIOR))))[0]
            row["pred_c_mm"] = {k: np.asarray(v).tolist() for k, v in preds.items()}
            row["error_mm"] = {k: float(np.linalg.norm(np.asarray(v) - truth)) for k, v in preds.items()}
            out.append(row)
        return out


def coverage(name: str, mu: np.ndarray, cov: np.ndarray, truth: np.ndarray) -> dict:
    """Hole C coverage as supp_eval v2b: m2 = e' S^-1 e <= 5.991 (2-D 95 %), and det(S)^(1/4) in mm."""
    e = np.asarray(mu, float) - truth
    cov = np.asarray(cov, float) + 1e-12 * np.eye(2)
    m2 = float(e @ np.linalg.solve(cov, e))
    return {f"{name}_mahalanobis2": m2, f"{name}_covered": bool(m2 <= CHI2_2_95),
            f"{name}_det_quarter_mm": float(max(np.linalg.det(cov), 0.0) ** 0.25)}


class GP:
    """Isotropic RBF + noise per output axis; (length, noise ratio) by the train marginal likelihood on a grid,
    signal variance profiled out (sf2 = y' K^-1 y / n for the unit-variance kernel K)."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> "GP":
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        xs = (x - self.mu) / self.sd
        self.x, self.ym = xs, y.mean(0)
        d2 = ((xs[:, None] - xs[None]) ** 2).sum(2)
        self.models, self.info = [], {"features": int(x.shape[1]), "axes": []}
        n = len(xs)
        for j in range(y.shape[1]):
            t = y[:, j] - self.ym[j]
            best = None
            for ls in GP_LENGTHS:
                k0 = np.exp(-0.5 * d2 / (ls ** 2 * x.shape[1]))
                for nz in GP_NOISE:
                    L = np.linalg.cholesky(k0 + nz * np.eye(n))
                    a = np.linalg.solve(L.T, np.linalg.solve(L, t))
                    sf2 = float(t @ a) / n
                    nll = 0.5 * n * np.log(sf2) + np.log(np.diag(L)).sum()
                    if best is None or nll < best[0]:
                        best = (nll, ls, nz, sf2, L, a)
            _, ls, nz, sf2, L, a = best
            self.models.append((ls, nz, sf2, L, a))
            self.info["axes"].append({"length": ls, "noise_ratio": nz, "signal_var": sf2})
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xs = (np.atleast_2d(x) - self.mu) / self.sd
        d2 = ((xs[:, None] - self.x[None]) ** 2).sum(2)
        mean, var = [], []
        for j, (ls, nz, sf2, L, a) in enumerate(self.models):
            ks = np.exp(-0.5 * d2 / (ls ** 2 * xs.shape[1]))
            mean.append(ks @ a + self.ym[j])
            v = np.linalg.solve(L, ks.T)
            var.append(sf2 * (1.0 + nz - (v ** 2).sum(0)))  # predictive variance of a new noisy observation
        return np.stack(mean, 1), np.stack(var, 1)


def usable(e: dict) -> bool:
    ts = e.get("touches") or []
    return (not e.get("error") and len(ts) == TOUCHES and e.get("c_offset_mm") is not None
            and all(t.get("residual_mrad") and t["hole"] in HOLES_TOUCHED for t in ts))


def episode_features(e: dict, model: B1 | None) -> np.ndarray:
    """[cmd, d_hat] per touch in schedule order; model None = the train out-of-fold d_hat stored by fit()."""
    ts = sorted(e["touches"], key=lambda t: t["k"])
    parts = []
    for t in ts:
        dh = t["_d_hat_oof"] if model is None else model.reader[t["hole"]](touch_reading(t)[None])[0]
        parts += [t["cmd_mm"], dh]
    return np.concatenate(parts).astype(float)


def summarize(rows: list[dict]) -> dict:
    out = {}
    for split in sorted({r["split"] for r in rows}):
        rs = [r for r in rows if r["split"] == split and "error_mm" in r]
        s = {"episodes": len(rs), "missing": sum(1 for r in rows if r["split"] == split and "missing" in r)}
        if rs:
            for k in rs[0]["error_mm"]:
                v = np.array([r["error_mm"][k] for r in rs])
                s[k] = {"mean_mm": float(v.mean()), "median_mm": float(np.median(v))}
            for m in [m for m in ("B1-Bayes", "B1p-Bayes", "B1b-GP") if m + "_covered" in rs[0]]:
                s[m + "_coverage95"] = float(np.mean([r[m + "_covered"] for r in rs]))
                s[m + "_det_quarter_mm_median"] = float(np.median([r[m + "_det_quarter_mm"] for r in rs]))
            for m in [m for m in ("B1-Bayes", "B1p-Bayes") if m + "_covered" in rs[0]]:
                s[m + "_g_coverage95"] = float(np.mean([r[m + "_g_covered"] for r in rs]))
                s[m + "_g_coverage_1p96"] = float(np.mean([r[m + "_g_covered_1p96"] for r in rs]))
                s[m + "_refined"] = int(sum(r[m + "_refined"] > 0 for r in rs))
                s[m + "_ess_median"] = float(np.median([r[m + "_ess"] for r in rs]))
            g = np.array([r["clearance_mm"] for r in rs])
            for k in [k for k in ("B1-LS_g_mm", "B1-Bayes_g_mm", "B1p-LS_g_mm", "B1p-Bayes_g_mm") if k in rs[0]]:
                gh = np.array([r[k] for r in rs])
                s[k + "_error"] = {"mean_abs_mm": float(np.abs(gh - g).mean()),
                                   "corr": float(np.corrcoef(gh, g)[0, 1]) if g.std() > 0 and gh.std() > 0 else None}
            fams = {}
            for f in sorted({r["family"] for r in rs}):
                fr = [r for r in rs if r["family"] == f]
                fams[f] = {k: float(np.mean([r["error_mm"][k] for r in fr])) for k in fr[0]["error_mm"]}
                fams[f]["episodes"] = len(fr)
            s["by_family_mean_mm"] = fams
        out[split] = s
    return out


def train_oof(train: list[dict], folds: int = 5, samples: int = 200000, seed: int = 20261213) -> list[dict]:
    """Selection evidence for B1 vs B1' (reviewer / lead 12-13): 5-fold group cross-validation inside train (groups =
    system groups, fold seed 0); each fold fits on the other folds and scores its own episodes (error, coverage).
    Rows are labelled split "train-oof". Validation is not touched."""
    eps = [e for e in train if e.get("split") == "train"]
    f = group_folds(np.array([e["system_id"] for e in eps]), folds)
    rows = []
    for i in range(folds):
        model = B1()
        model.fit([e for e, fi in zip(eps, f) if fi != i])
        held = [dict(e, split="train-oof") for e, fi in zip(eps, f) if fi == i]
        rows += model.evaluate(held, samples, seed, diagnostics=False)
    return rows


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--train", type=Path, required=True, help="b1_extract output of the main layer (train rows used)")
    p.add_argument("--eval", type=Path, nargs="+", required=True, help="b1_extract outputs; validation / dev rows scored")
    p.add_argument("--samples", type=int, default=200000)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-oof", action="store_true", help="also write the train cross-validation selection evidence")
    p.add_argument("--test", action="store_true",
                   help="score b1_extract role-test outputs (only after unblinding; append 2 of the seal, 12-14)")
    p.add_argument("--repo", type=Path, default=Path("/home/yxy/data/projects/rch-pfn"))
    p.add_argument("--frozen", action="append", default=[], help="PATH=SHA, --test only (repeatable)")
    a = p.parse_args()
    from b1_extract import ALLOWED_TEST, check_frozen, require_unblinded
    if a.test:  # before any file is read
        require_unblinded(a.repo)
        check_frozen(a.frozen)
        sealed = {Path(x.rpartition("=")[0]).resolve() for x in a.frozen}
        need = [a.train, *a.eval]
        if any(f.resolve() not in sealed for f in need):
            raise SystemExit("refused: --train and every --eval file must be among the --frozen files")
        if a.train_oof:
            raise SystemExit("refused: --train-oof is not run with --test")
        if a.out.exists():
            raise SystemExit(f"refused: {a.out} exists (the test set is scored once)")
    train = [e for e in json.loads(a.train.read_text())["episodes"] if e.get("split") == "train"]
    model = B1()
    info = model.fit(train)
    rows = []
    for f in a.eval:
        data = json.loads(f.read_text())
        role = data.get("role")
        if (role == "test") != a.test:
            raise SystemExit(f"refused: {f} has role {role!r}; test-role files are scored with --test only, and "
                             "--test scores test-role files only")
        for e in data["episodes"]:
            if role == "main" and e.get("split") != "validation":
                continue  # train is fitted on; nothing else may be in a main extract
            if (e.get("split") in ALLOWED_TEST) != a.test:
                raise SystemExit(f"refused: split {e.get('split')!r} in {f} (test splits only with --test)")
            rows.append(e)
    res = model.evaluate(rows, a.samples, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"fit": info, "summary": summarize(res), "episodes": res}
    if a.train_oof:
        oof = train_oof(train, samples=a.samples, seed=a.seed)
        payload["train_oof_summary"] = summarize(oof)
        payload["train_oof_episodes"] = oof
    a.out.write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps(summarize(res), indent=1)[:4000])


if __name__ == "__main__":
    main()
