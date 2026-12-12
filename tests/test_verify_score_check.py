"""Revision 8 test (b): verification score vs error (scripts/p_layer_v3/verify_score_check.py), synthetic data."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PLV3 = REPO_ROOT / "scripts" / "p_layer_v3"


@pytest.fixture(scope="module")
def vs():
    sys.path[:0] = [str(PLV3), str(PLV3.parent)]
    spec = importlib.util.spec_from_file_location("verify_score_check", PLV3 / "verify_score_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(seeds, families, n, make, frac=0.0, systems=6):
    """Synthetic JSONL rows. make(rng, family_index, n) -> (score, error, base); episodes spread over
    `systems` groups per family; the same episode set for every seed."""
    rows = []
    for s in range(seeds):
        rng = np.random.default_rng(100 + s)
        for fi, fam in enumerate(families):
            score, error, base = make(rng, fi, n)
            for e in range(n):
                rows.append({"seed_tag": f"M-s{s}", "system_id": f"v5-fam-{fam}-g{e % systems:02d}", "family": fam,
                             "episode_id": f"e{e:03d}", "query_fraction": frac, "error": float(error[e]),
                             "s_min": float(score[e]), "s_w": float(score[e]), "s_base": float(base[e])})
    return rows


def _judge(vs, rows, **kw):
    return vs.verdict(vs.build_table(rows, 0.0), "judge", "system", draws=300, **kw)


def predictive(rng, fi, n):
    err = rng.gamma(2.0, 0.1, n)
    return err + rng.normal(0, 0.05, n), err, rng.random(n)  # score tracks the error, baseline does not


def test_fit_score_matches_the_model_formula(vs):
    # model.py: count = valid steps * edges; scale = sum(|token|^2 / D over valid) / count; r_k = sum err_k / count / scale
    rng = np.random.default_rng(0)
    rec, ctx = rng.random((9, 3, 6)), rng.normal(size=(3, 6, 4))
    valid = np.array([1, 1, 1, 1, 0, 0], bool)
    rec[:, :, ~valid] = 0.0  # the model masks invalid steps to 0
    count = 4 * 3
    scale = (np.square(ctx).mean(-1)[:, valid]).sum() / count
    expect = rec.sum((-1, -2)) / count / scale
    assert np.allclose(vs.verification_scores(rec, ctx, valid), expect)
    s_w, s_min = vs.record_scores(np.array([1.0, 3.0]), np.array([3.0, 1.0]))  # weights renormalised
    assert s_w == pytest.approx(1.5) and s_min == 1.0


def test_spearman_auroc_and_ties(vs):
    assert vs.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert vs.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert list(vs.rank([5, 1, 5, 3])) == [2.5, 0.0, 2.5, 1.0]
    assert vs.auroc([0.1, 0.2, 0.9, 0.8], [False, False, True, True]) == 1.0
    assert vs.auroc([1, 1, 1, 1], [False, True, False, True]) == 0.5
    assert vs.top_errors([5, 1, 4, 2, 3]).sum() == 1  # ceil(0.2 * 5)


def test_n_min(vs):
    # ((1.645 + 0.842) / atanh 0.3)^2 + 3 = 67.0 -> 68
    assert vs.n_min(0.3) == math.ceil(((1.6449 + 0.8416) / math.atanh(0.3)) ** 2 + 3)
    assert 60 < vs.n_min() < 75


def test_first_pass_std(vs):
    # one mode, isotropic 1e-6 m^2 per axis: u/v trace 2e-6 -> sqrt = 1.414e-3 m = 1.414 mm
    axes = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    cov = np.eye(3)[None] * 1e-6
    assert vs.mixture_uv_std_mm([1.0], [[0, 0, 0]], cov, axes) == pytest.approx(math.sqrt(2) * 1.0)
    # two zero-width modes 2 mm apart along u: std 1 mm along u (law of total variance)
    two = vs.mixture_uv_std_mm([1, 1], [[-1e-3, 0, 0], [1e-3, 0, 0]], np.zeros((2, 3, 3)), axes)
    assert two == pytest.approx(1.0)
    # spread along the axis that is not u or v does not count
    assert vs.mixture_uv_std_mm([1, 1], [[0, 0, -1e-3], [0, 0, 1e-3]], np.zeros((2, 3, 3)), axes) == 0.0


def test_predictive_score_passes(vs):
    v = _judge(vs, _rows(5, ["f", "g"], 60, predictive))
    assert v["verdict"] == "PASS" and v["rho"] > 0.6 and v["rho_lower_one_sided_95"] > 0 and v["rho_minus_base"] > 0
    assert v["episodes"] == 120 and v["seeds"] == 5 and v["resample_unit"] == "system"


def test_unrelated_score_fails(vs):
    v = _judge(vs, _rows(5, ["f", "g"], 60, lambda rng, fi, n: (rng.random(n), rng.gamma(2.0, 0.1, n), rng.random(n))))
    assert v["verdict"] == "FAIL" and abs(v["rho"]) < 0.2


def test_score_no_better_than_first_pass_std_fails(vs):
    # Difficulty confound inside a family: hard episodes have a large residual AND a large first-pass std
    # AND a large error. The residual predicts the error, but no better than the std: not passed.
    def make(rng, fi, n):
        hard = rng.gamma(2.0, 0.1, n)
        err = hard + rng.normal(0, 0.01, n)
        return hard + rng.normal(0, 0.04, n), err, hard + rng.normal(0, 0.005, n)
    v = _judge(vs, _rows(5, ["f", "g"], 60, make))
    assert v["rho"] >= 0.3 and v["rho_lower_one_sided_95"] > 0  # would pass without the baseline
    assert v["rho_minus_base"] < 0 and v["verdict"] == "FAIL"


def test_family_confound_does_not_pass(vs):
    # The larger-clearance family has both larger residuals and larger errors, but inside each family the
    # score says nothing. A pooled correlation would be strong; the within-family statistic must not pass.
    def make(rng, fi, n):
        return 1.0 + fi + rng.random(n) * 0.1, 0.2 + 0.5 * fi + rng.gamma(2.0, 0.05, n), rng.random(n)
    rows = _rows(5, ["f", "g"], 60, make)
    seed0 = [r for r in rows if r["seed_tag"] == "M-s0"]
    assert vs.spearman([r["s_min"] for r in seed0], [r["error"] for r in seed0]) > 0.6  # the confounded pooled view
    v = _judge(vs, rows)
    assert v["verdict"] == "FAIL" and abs(v["rho"]) < 0.25


def test_too_few_episodes_cannot_be_judged(vs):
    v = _judge(vs, _rows(5, ["f", "g"], 45, predictive))  # 90 < 100 effective episodes
    assert v["episodes"] == 90 and v["verdict"] == "CANNOT_JUDGE"


def test_dev_preview_never_gives_a_verdict(vs):
    table = vs.build_table(_rows(5, ["f", "g"], 15, predictive, systems=1), 0.0)
    v = vs.verdict(table, "preview", "episode", draws=200)
    assert v["verdict"] == "PREVIEW" and v["rho"] > 0.6 and v["underpowered"]
    with pytest.raises(ValueError, match="unit=system"):
        vs.verdict(table, "judge", "episode", draws=10)


def test_build_table_requires_paired_seeds_finite_values_and_picks_the_fraction(vs):
    def make(rng, fi, n):
        return rng.random(n), rng.random(n), rng.random(n)
    rows = _rows(2, ["f"], 10, make) + _rows(1, ["f"], 10, make, frac=-0.5)
    assert set(vs.build_table(rows, -0.5)) == {"M-s0"}
    assert len(vs.build_table(rows, 0.0)["M-s1"]["f"]["error"]) == 10
    bad = [r for r in rows if not (r["seed_tag"] == "M-s1" and r["episode_id"] == "e003")]
    with pytest.raises(ValueError, match="same episodes"):
        vs.build_table(bad, 0.0)
    nan = [dict(r, s_base=float("nan")) if r["episode_id"] == "e001" else r for r in rows]
    with pytest.raises(ValueError, match="non-finite"):
        vs.build_table(nan, 0.0)


def test_system_bootstrap_is_wider_when_systems_differ(vs):
    # The score-error link exists in only 2 of 6 systems per family: resampling whole systems
    # must give a lower (wider) lower end than resampling episodes; the point estimate is the same.
    def make(rng, fi, n):
        err = rng.gamma(2.0, 0.1, n)
        strong = (np.arange(n) % 6) < 2
        return np.where(strong, err, 0) + rng.normal(0, 0.05, n), err, rng.random(n)
    table = vs.build_table(_rows(2, ["f", "g"], 60, make), 0.0)
    ep = vs.verdict(table, "preview", "episode", draws=400)
    sy = vs.verdict(table, "preview", "system", draws=400)
    assert sy["rho"] == ep["rho"] and sy["rho_lower_one_sided_95"] < ep["rho_lower_one_sided_95"]


def test_guards(vs, tmp_path):
    log = tmp_path / "v5log"
    log.mkdir()
    assert "UNBLIND_TEST" in vs.unblind_guard("test_composition", log)
    assert vs.unblind_guard("val", log) is None
    (log / "UNBLIND_TEST").write_text("")
    assert vs.unblind_guard("test_composition", log) is None
    # the dev set before n*: run() refuses before loading anything (reuses hyp_mech_gate.nstar_guard)
    root = tmp_path / "data" / "mainline-v5dev-sim_force"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"episodes": [
        {"episode_id": "e01-q000", "split": "test_composition", "system_id": "v5-fam-f-d01"}]}))
    args = vs.argparse.Namespace(data=str(root), split="test_composition", v5_log=str(tmp_path / "nolog"), out=str(tmp_path / "dev.jsonl"),
                                 checkpoint=str(tmp_path / "missing.pt"))
    with pytest.raises(SystemExit, match="before n\\*"):
        vs.run(args)


def test_test_set_is_evaluated_once(vs, tmp_path):
    out = tmp_path / "V5-M-s0-test-ood.jsonl"
    assert vs.once_guard("test_composition", out) is None
    out.write_text("")
    assert "evaluated once" in vs.once_guard("test_composition", out)
    assert vs.once_guard("val", out) is None  # other splits may be rerun
    # run() refuses before loading anything, even with UNBLIND_TEST present
    log = tmp_path / "v5log"
    log.mkdir()
    (log / "UNBLIND_TEST").write_text("")
    args = vs.argparse.Namespace(data=str(tmp_path), split="test_composition", v5_log=str(log), out=str(out),
                                 checkpoint=str(tmp_path / "missing.pt"))
    with pytest.raises(SystemExit, match="evaluated once"):
        vs.run(args)
    assert out.read_text() == ""  # not overwritten


def test_summarize_end_to_end(vs, tmp_path):
    rows = _rows(5, ["f", "g"], 60, predictive) + _rows(5, ["f", "g"], 60, predictive, frac=-0.5)
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "summary.json"
    vs.summarize(vs.argparse.Namespace(rows=[path], draws=200, output=out, unit="system", role="judge"))
    s = json.loads(out.read_text())
    assert s["verdict"] == "PASS" and s["by_fraction"]["0.0"]["primary"]
    assert s["by_fraction"]["-0.5"]["s_min"]["verdict"] == "PREVIEW"  # other query times: reported only
    assert s["by_fraction"]["0.0"]["s_w (reported only)"]["verdict"] == "PREVIEW"
