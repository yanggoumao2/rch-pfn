"""Unit tests of supp_eval.py numerics and the test-split guard (no data, no checkpoint, CPU only).

  python -m pytest test_supp_eval.py -q
"""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("supp_eval", HERE / "supp_eval.py")
se = importlib.util.module_from_spec(spec)
spec.loader.exec_module(se)


def _spd(rng, d=2):
    a = rng.normal(size=(d, d))
    return a @ a.T + 0.1 * np.eye(d)


def test_total_variance_hand_case():
    # two forwards at u = -1 and +1, unit variance each: mean 0, var_u = 1 (within) + 1 (between) = 2
    mu, cov = se.ensemble_moments(np.array([[-1.0, 0.0], [1.0, 0.0]]), np.stack([np.eye(2), np.eye(2)]))
    assert np.allclose(mu, [0, 0]) and np.allclose(cov, [[2, 0], [0, 1]])


def test_total_variance_matches_monte_carlo():
    rng = np.random.default_rng(0)
    k = 9
    means = rng.normal(scale=0.3, size=(k, 2))
    covs = np.stack([_spd(rng) * 0.05 for _ in range(k)])
    mu, cov = se.ensemble_moments(means, covs)
    n = 400_000
    pick = rng.integers(k, size=n)
    chol = np.linalg.cholesky(covs)
    x = means[pick] + np.einsum("nij,nj->ni", chol[pick], rng.normal(size=(n, 2)))
    assert np.allclose(mu, x.mean(0), atol=3e-3)
    assert np.allclose(cov, np.cov(x.T), atol=3e-3)
    # the formula literally: mean of covariances + spread of the means
    spread = sum(np.outer(m - mu, m - mu) for m in means) / k
    assert np.allclose(cov, covs.mean(0) + spread, atol=1e-12)


def test_weighted_mixture_and_single_component():
    rng = np.random.default_rng(1)
    c = _spd(rng)
    mu, cov = se.mixture_moments(np.array([1.0]), np.array([[0.2, -0.1]]), c[None])
    assert np.allclose(mu, [0.2, -0.1]) and np.allclose(cov, c)
    # unnormalized weights are normalized; a zero-weight mode does not count
    mu, cov = se.mixture_moments(np.array([2.0, 0.0]), np.array([[1.0, 1.0], [9.0, 9.0]]), np.stack([c, 100 * c]))
    assert np.allclose(mu, [1, 1]) and np.allclose(cov, c)


def test_coverage_threshold_and_det():
    cov = np.diag([4.0, 1.0])
    inside = se.coverage_stats([2 * np.sqrt(5.99), 0.0], cov, [0.0, 0.0])   # m2 = 5.99
    outside = se.coverage_stats([0.0, np.sqrt(5.992)], cov, [0.0, 0.0])     # m2 = 5.992
    assert inside["covered"] and not outside["covered"]
    assert inside["det_quarter_mm"] == pytest.approx(np.sqrt(2.0))  # det = 4, 4^(1/4) = sqrt 2
    assert np.allclose(se.coverage_stats([1.0, 2.0], cov, [0.5, 0.5])["error_uv_mm"], [0.5, 1.5])


def test_hole_uv_moments_against_explicit_covariance():
    rng = np.random.default_rng(2)
    m, s, r = 3, 4, 2
    mean = torch.tensor(rng.normal(size=(1, m, s, 6)))
    diag = torch.tensor(rng.uniform(0.1, 1.0, size=(1, m, s * 6)))
    factor = torch.tensor(rng.normal(size=(1, m, s * 6, r)))
    logits = torch.tensor(rng.normal(size=(1, m)))
    belief = SimpleNamespace(mean=mean, diagonal=diag, factor=factor, logits=logits, weights=logits.softmax(-1))
    scale = torch.tensor([0.01, 0.02, 0.005], dtype=torch.float64)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    axes = q[:2]                       # orthonormal u, v rows
    nominal = rng.normal(size=3) * 0.01
    w, mu, cov = se.hole_uv_moments(belief, scale, axes, nominal)
    for j in range(m):
        full = np.diag(diag[0, j].numpy()) + factor[0, j].numpy() @ factor[0, j].numpy().T
        block = full[6:9, 6:9] * np.outer(scale.numpy(), scale.numpy())       # slot 1 xyz, metres^2
        a = axes * 1000
        assert np.allclose(cov[j], a @ block @ a.T)
        assert np.allclose(mu[j], a @ (mean[0, j, 1, :3].numpy() * scale.numpy() - nominal))
    assert np.allclose(w, belief.weights[0].numpy())
    # independence from other slots: changing slot 0 or 2 entries leaves hole moments unchanged
    diag2 = diag.clone(); diag2[..., 0:6] *= 7; diag2[..., 12:18] *= 3
    _, _, cov2 = se.hole_uv_moments(SimpleNamespace(mean=mean, diagonal=diag2, factor=factor, logits=logits,
                                                    weights=logits.softmax(-1)), scale, axes, nominal)
    assert np.allclose(cov, cov2)


def _fake_root(tmp_path, with_check: bool, source: Path | None = None) -> Path:
    root = tmp_path / "repo"
    (root / "scripts" / "p_layer_v3").mkdir(parents=True)
    if with_check:
        shutil.copy(source, root / "scripts" / "p_layer_v3" / "v5_unblind_check.py")
    return root


def test_guard_val_needs_nothing_test_fails_closed(tmp_path):
    root = _fake_root(tmp_path, with_check=False)
    se.guard_split(Path("runs/v5smoke/x/best.pt"), "val", root)  # val: no check, no error
    for split in ("test_system", "test_composition", "test-system", "test-composition"):
        with pytest.raises(SystemExit, match="missing"):
            se.guard_split(Path("runs/mainline/V5-O1-s0/best.pt"), split, root)


CHECK = Path(__file__).resolve().parent / "hp-copy" / "v5_unblind_check.py"  # copy of main d428094


@pytest.mark.skipif(not CHECK.is_file(), reason="copy of v5_unblind_check.py (main d428094) not present")
def test_guard_uses_require_whitelisted(tmp_path):
    root = _fake_root(tmp_path, with_check=True, source=CHECK)
    check = se._load("v5_unblind_check_t", root / "scripts" / "p_layer_v3" / "v5_unblind_check.py")
    wl = root / check.WHITELIST_FILE
    wl.parent.mkdir(parents=True)
    wl.write_text(check.whitelist_text(), encoding="utf-8")
    for run in ("V5-O1-s0", "V5-M-s0"):
        (root / "runs" / "mainline" / run).mkdir(parents=True)
        (root / "runs" / "mainline" / run / "best.pt").write_bytes(b"x")
    se.guard_split(root / "runs/mainline/V5-O1-s0/best.pt", "test_system", root)       # whitelisted: passes
    with pytest.raises(SystemExit, match="whitelist"):
        se.guard_split(root / "runs/mainline/V5-M-s0/best.pt", "test_system", root)     # not whitelisted
    wl.write_text("V5-M-s0\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="differs"):
        se.guard_split(root / "runs/mainline/V5-O1-s0/best.pt", "test_composition", root)  # tampered list


# ---------- v2 (method team-20261213): clearance as the trained mode mixture ----------

def test_clearance_mixture_moments_vs_monte_carlo_and_old_average():
    rng = np.random.default_rng(3)
    w = rng.dirichlet(np.ones(8)); m = rng.uniform(0.2, 0.6, 8); s = rng.uniform(0.01, 0.08, 8)
    out = se.clearance_mixture(w, m, s)
    n = 400_000
    pick = rng.choice(8, size=n, p=w)
    x = m[pick] + s[pick] * rng.normal(size=n)
    assert out["clearance_mean_mm"] == pytest.approx(x.mean(), abs=1e-3)
    assert out["clearance_std_mm"] == pytest.approx(x.std(), abs=1e-3)
    assert out["clearance_std_avg_mm"] == pytest.approx((w * s).sum())
    assert out["clearance_std_mm"] > out["clearance_std_avg_mm"]  # between-mode spread is added
    # one mode, or all modes at the same mean: the two stds agree only when the stds are equal
    one = se.clearance_mixture([1.0], [0.4], [0.05])
    assert one["clearance_std_mm"] == pytest.approx(0.05) == one["clearance_std_avg_mm"]


def test_clearance_pit_and_central_95_interval():
    # one normal, mean 0.4, std 0.05: truth at +1.96 std is the 0.975 quantile
    lo = se.clearance_mixture([1.0], [0.4], [0.05], true=0.4 + 1.95 * 0.05)
    hi = se.clearance_mixture([1.0], [0.4], [0.05], true=0.4 + 1.97 * 0.05)
    mid = se.clearance_mixture([1.0], [0.4], [0.05], true=0.4)
    assert mid["clearance_pit"] == pytest.approx(0.5) and mid["clearance_covered"]
    assert lo["clearance_covered"] and not hi["clearance_covered"]
    # pit of a mixture matches Monte Carlo
    rng = np.random.default_rng(4)
    w = np.array([0.7, 0.3]); m = np.array([0.3, 0.5]); s = np.array([0.02, 0.04]); t = 0.45
    pick = rng.choice(2, size=400_000, p=w)
    x = m[pick] + s[pick] * rng.normal(size=pick.size)
    assert se.clearance_mixture(w, m, s, true=t)["clearance_pit"] == pytest.approx((x <= t).mean(), abs=2e-3)
    # no truth: no coverage keys
    assert "clearance_covered" not in se.clearance_mixture(w, m, s)


def test_clearance_o5_pooled_mixture_equals_total_variance_of_forwards():
    # O5 pools all K forwards' modes with weight w_km / K; its moments equal the law of total variance over forwards
    rng = np.random.default_rng(5)
    k, mo = 9, 8
    W = rng.dirichlet(np.ones(mo), size=k); M = rng.uniform(0.2, 0.6, (k, mo)); S = rng.uniform(0.01, 0.08, (k, mo))
    pooled = se.clearance_mixture((W / k).ravel(), M.ravel(), S.ravel())
    per = [se.clearance_mixture(W[i], M[i], S[i]) for i in range(k)]
    mus = np.array([p["clearance_mean_mm"] for p in per]); sds = np.array([p["clearance_std_mm"] for p in per])
    assert pooled["clearance_mean_mm"] == pytest.approx(mus.mean())
    assert pooled["clearance_std_mm"] ** 2 == pytest.approx((sds ** 2).mean() + ((mus - mus.mean()) ** 2).mean())


def test_summary_clearance_only_on_labelled_rows():
    base = {"covered": True, "det_quarter_mm": 0.2, "error_uv_mm": [0.1, 0.0], "family": "A", "query_fraction": 0.5}
    cl = {"clearance_covered_total_1p96": True, "clearance_covered_avg_1p96": False}
    rows = [dict(base, clearance_covered=True, clearance_std_mm=0.05, **cl), dict(base, clearance_covered=False, clearance_std_mm=0.07, **cl),
            dict(base)]
    out = se.summarize(rows)["all"]
    assert out["clearance_rows"] == 2 and out["clearance_coverage"] == 0.5
    assert out["clearance_coverage_total_1p96"] == 1.0 and out["clearance_coverage_avg_1p96"] == 0.0
    assert "clearance_rows" not in se.summarize([dict(base)])["all"]


def test_clearance_report_only_normal_intervals():
    # two modes far apart: truth between them is inside the total-std interval but outside the old average-std one;
    # the main measure (mixture central 95%) is computed separately
    out = se.clearance_mixture([0.5, 0.5], [0.3, 0.5], [0.01, 0.01], true=0.45)
    assert out["clearance_std_mm"] == pytest.approx(np.sqrt(0.01 ** 2 + 0.1 ** 2))
    assert out["clearance_covered_total_1p96"] and not out["clearance_covered_avg_1p96"]
    assert out["clearance_covered"]  # pit = 0.5 * Phi(15) + 0.5 * Phi(-5) ~ 0.5
    # a truth at the far tail: neither main nor report-only intervals cover it
    far = se.clearance_mixture([1.0], [0.4], [0.05], true=0.4 + 3 * 0.05)
    assert not far["clearance_covered"] and not far["clearance_covered_total_1p96"] and not far["clearance_covered_avg_1p96"]
