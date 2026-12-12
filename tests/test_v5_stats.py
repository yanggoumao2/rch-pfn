"""V5 statistics table (scripts/v5_stats.py): the pre-registered rules on synthetic evaluation outputs."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "v5_stats.py"
KS = (1, 3, 5, 9, 17, 33)


def _mod():
    spec = importlib.util.spec_from_file_location("v5_stats", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(runs: Path, run: str, tag: str, rows: list[dict]) -> None:
    d = runs / run / f"eval-{tag}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _rows(scale: float, seed: int, n: int = 180, k_slope: float | None = None, noise: float = 0.03) -> list[dict]:
    """Episodes whose final-belief error is about scale * base(episode) (+ per-seed noise); plus decoy rows at
    another query fraction with a huge error, which the 0 % metric must ignore."""
    base = np.random.default_rng(99).uniform(0.15, 0.45, n)
    rng = np.random.default_rng(1000 * seed + int(scale * 1000) + (0 if k_slope is None else int(1e4 * (1 + k_slope))))
    rows = []
    for i in range(n):
        true = [0.5 * np.cos(i), 0.5 * np.sin(i)]
        err = max(scale * base[i] + rng.normal(0, noise), 0.0)
        ang = rng.uniform(0, 2 * np.pi)
        row = {"system_id": f"v5-fam-f-g{i // 15:02d}", "episode_id": f"e{i % 15:02d}", "query_fraction": 0.0,
               "true_offset_uv_mm": true, "q1": {"offset_uv_mm": [true[0] + err * np.cos(ang), true[1] + err * np.sin(ang)]}}
        if k_slope is not None:
            row["k_err_mm"] = {str(k): float(err + k_slope * np.log2(k) + rng.normal(0, 0.005)) for k in KS}
        rows.append(row)
        rows.append({**row, "query_fraction": -0.5, "q1": {"offset_uv_mm": [true[0] + 9.0, true[1]]}})
    return rows


def _setup(tmp_path, m=0.80, controls=None, seeds=range(5), bonly=1.3, kslopes=None):
    runs = tmp_path / "runs"
    controls = controls or {"O1": 1.0, "O2": 1.0, "O3": 1.0, "O4": 1.0, "O4b": 1.0}
    for s in seeds:
        _write(runs, f"V5-M-s{s}", "test-ood", _rows(m, s))
        _write(runs, f"V5-M-s{s}", "val", _rows(m, s + 50))
        for c, f in controls.items():
            _write(runs, f"V5-{c}-s{s}", "test-ood", _rows(f, s))
            _write(runs, f"V5-{c}-s{s}", "val", _rows(f, s + 50))
        _write(runs, f"V5-Bonly-s{s}", "val", _rows(bonly, s + 50))
    for arm, slope in (kslopes or {}).items():
        for s in (range(3) if arm == "O5" else seeds):
            _write(runs, f"V5-{arm}-s{s}", "test-ood-k", _rows(0.8, s, k_slope=slope))
    return runs


def test_holm_adjustment_is_the_step_down_rule():
    t = _mod()
    adj = t.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.002, "e": 0.5})
    assert adj["d"] == pytest.approx(0.01) and adj["a"] == pytest.approx(0.04)
    assert adj["c"] == pytest.approx(0.09) and adj["b"] == pytest.approx(0.09) and adj["e"] == pytest.approx(0.5)


def test_hc2a_passes_when_m_is_clearly_better_and_ignores_other_query_fractions(tmp_path):
    t = _mod()
    a = t.hc2a(_setup(tmp_path), draws=300)
    assert a["verdict"] == "pass" and a["failing"] == []
    for v in a["comparisons"].values():
        assert v["episodes"] == 180 and v["seeds"] == [0, 1, 2, 3, 4]
        assert 0.15 < v["reduction"] < 0.25 and v["control_mm"] < 1.0  # the -0.5 decoys (9 mm) are not counted
        assert v["interval95_control_minus_m"][0] > 0 and v["p_holm"] < 0.05


def test_hc2a_partial_names_the_control_m_does_not_beat(tmp_path):
    t = _mod()
    runs = _setup(tmp_path, controls={"O1": 1.0, "O2": 1.0, "O3": 1.0, "O4": 0.80, "O4b": 1.0})
    a = t.hc2a(runs, draws=300)
    assert a["verdict"] == "partial" and a["failing"] == ["O4"] and a["strongest_control"] == "O4"
    assert not a["comparisons"]["O4"]["criteria"]["3_effect"]


def test_hc2a_small_effect_fails_the_8_percent_threshold(tmp_path):
    t = _mod()
    runs = _setup(tmp_path, m=0.95, controls={c: 1.0 for c in ("O1", "O2", "O3", "O4", "O4b")})
    a = t.hc2a(runs, draws=300)
    assert all(v["reduction"] < 0.08 for v in a["comparisons"].values())
    assert a["verdict"] in ("partial", "no") and all(not v["criteria"]["3_effect"] for v in a["comparisons"].values())


def test_a_missing_seed_is_tolerated_by_the_n_minus_one_rule(tmp_path):
    t = _mod()
    a = t.hc2a(_setup(tmp_path, seeds=range(4)), draws=200)
    assert all(v["seeds"] == [0, 1, 2, 3] for v in a["comparisons"].values()) and a["verdict"] == "pass"


def test_hc2b_needs_m_to_fall_faster_than_o4b(tmp_path):
    t = _mod()
    b = t.hc2b(_setup(tmp_path / "a", kslopes={"M": -0.02, "O4b": 0.0, "O4": 0.0, "O5": -0.002}), draws=300)
    assert b["verdict"] == "pass" and b["criteria"]["k33_not_above_k9"]
    assert b["m_slope_mm_per_doubling"] == pytest.approx(-0.02, abs=2e-3)
    assert set(b["differences"]) == {"O4b", "O4", "O5"} and b["differences"]["O5"]["upper_below_zero"]
    b = t.hc2b(_setup(tmp_path / "b", kslopes={"M": -0.02, "O4b": -0.02, "O4": 0.0, "O5": 0.0}), draws=300)
    assert b["verdict"] == "no" and not b["criteria"]["m_minus_o4b_upper_below_zero"]


def test_p2_gate_is_o1_against_bonly_and_m_is_reference_only(tmp_path):
    t = _mod()
    out = t.p2(_setup(tmp_path / "a", bonly=1.3))  # O1 1.0 < B-only 1.3
    assert out["gate"] is True and out["O1"]["pass"] and out["M"]["pass"]
    out = t.p2(_setup(tmp_path / "b", bonly=0.90))  # M 0.8 beats B-only, O1 1.0 does not: the gate follows O1
    assert out["M"]["pass"] and out["gate"] is False
    assert out["m_direction_agrees"] is False
    assert "**不一致**" in t.markdown({"H-C2a": {"verdict": None, "strongest_control": None, "failing": [], "comparisons": {}},
                                     "H-C2b": {"verdict": None}, "P2": out})
    assert t.p2(_setup(tmp_path / "c", bonly=1.3))["m_direction_agrees"] is True


def test_bootstrap_resamples_whole_groups():
    """A group-level effect widens the interval beyond what independent episodes give; deterministic."""
    t = _mod()
    rng = np.random.default_rng(0)
    groups = [f"g{g}" for g in range(12) for _ in range(15)]
    flat = rng.normal(0.02, 0.05, (5, 180))
    clustered = flat * 0.3 + np.repeat(rng.normal(0, 0.05, 12), 15)[None, :]
    zero = np.zeros((5, 180))
    w_clu = np.diff(t.bootstrap(clustered, zero, groups, draws=2000))[0]
    w_naive = np.diff(t.bootstrap(clustered, zero, list(range(180)), draws=2000))[0]  # one group per episode
    assert w_clu > 2 * w_naive
    assert t.bootstrap(flat, zero, groups, draws=300) == t.bootstrap(flat, zero, groups, draws=300)


def test_groups_pair_across_arms_but_seeds_do_not():
    """(a) Same groups for both arms: a group effect shared by both arms cancels. Seeds resampled within each
    arm: a large seed effect shared by seed index does NOT cancel (seed indices are not paired across arms)."""
    t = _mod()
    groups = [f"g{g}" for g in range(12) for _ in range(15)]
    rng = np.random.default_rng(1)
    shared_group = np.repeat(rng.normal(0, 0.2, 12), 15)[None, :]
    a, b = shared_group + 0.01, shared_group + np.zeros((5, 180))
    lo, hi = t.bootstrap(a, b, groups, draws=1000)
    assert abs(lo - 0.01) < 1e-9 and abs(hi - 0.01) < 1e-9  # group effect cancels exactly: groups are paired
    seed_effect = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])[:, None] * np.ones((1, 180))
    lo, hi = t.bootstrap(seed_effect + 0.01, seed_effect, groups, draws=1000)
    assert hi - lo > 0.1  # had s0 been paired with s0 the difference would be exactly 0.01


def test_reference_interval_averages_seeds_first():
    """(b) Group-only reference: seeds averaged first, so seed spread does not enter it."""
    t = _mod()
    groups = [f"g{g}" for g in range(12) for _ in range(15)]
    seed_effect = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])[:, None] * np.ones((1, 180))
    lo, hi = t.bootstrap_groups_only(seed_effect + 0.01, seed_effect, groups, draws=500)
    assert abs(lo - 0.01) < 1e-9 and abs(hi - 0.01) < 1e-9


def test_the_test_decides_and_a_disagreeing_interval_is_flagged():
    """(c) The interval reports the effect only: Holm significant with 8 % passes even when the interval's
    lower bound is <= 0, and the comparison is marked."""
    t = _mod()
    v = {"seeds": [0, 1, 2, 3, 4], "p_holm": 0.001, "reduction": 0.12, "interval95_control_minus_m": [-0.001, 0.05],
         "interval95_groups_only": [0.0, 0.04], "m_mm": 0.2, "control_mm": 0.23, "p_merged": 0.0002}
    t.judge(v, better=5, worse=[])
    assert v["pass"] and v["interval_disagrees_with_test"]
    md = t.markdown({"H-C2a": {"verdict": "pass", "strongest_control": "O1", "failing": [], "comparisons": {"O1": v}},
                     "H-C2b": {"verdict": None}, "P2": {"gate": None}})
    assert "⚠ 与检验不一致" in md and "以检验为准" in md
    w = dict(v, p_holm=0.2, interval95_control_minus_m=[0.01, 0.05])
    t.judge(w, better=5, worse=[])
    assert not w["pass"] and w["interval_disagrees_with_test"]
    x = dict(v, interval95_control_minus_m=[0.01, 0.05])
    t.judge(x, better=5, worse=[])
    assert x["pass"] and not x["interval_disagrees_with_test"]


def test_command_line_writes_json_and_table(tmp_path):
    runs = _setup(tmp_path, kslopes={"M": -0.02, "O4b": 0.0})
    out = tmp_path / "stats"
    res = subprocess.run([sys.executable, str(SCRIPT), "--runs", str(runs), "--output", str(out), "--draws", "200"],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout) == {"H-C2a": "pass", "H-C2b": "pass", "P2": True}
    assert "H-C2a 判定：**pass**" in (out / "stats.md").read_text()
    assert json.loads((out / "stats.json").read_text())["rules"]["min_effect"] == 0.08


def test_a_control_without_results_fails_that_comparison_and_holm_uses_the_rest(tmp_path):
    t = _mod()
    runs = _setup(tmp_path, controls={"O1": 1.0, "O2": 1.0, "O3": 1.0, "O4": 1.0})  # no O4b results at all
    a = t.hc2a(runs, draws=200)
    assert a["comparisons"]["O4b"]["missing"] and a["failing"] == ["O4b"] and a["verdict"] == "partial"
    assert "O4b | 缺失" in t.markdown({"H-C2a": a, "H-C2b": {"verdict": None}, "P2": {"gate": None}})
