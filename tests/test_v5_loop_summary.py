"""V5 closed-loop summary (scripts/p_layer_v3/v5_loop_summary.py): pairing, group-clustered interval, verdict, missing."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("v5_loop_summary", REPO_ROOT / "scripts" / "p_layer_v3" / "v5_loop_summary.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _setup(tmp_path, p_m=(0.8, 0.8), p_o=(0.5, 0.5), group_shift=0.0, seed=0, drop=None):
    """12 groups x 15 out-of-range test episodes; two layers: (blind, oracle, m_s0, o1_s0) and (m_s1, o1_s1)."""
    rng = np.random.default_rng(seed)
    gm = tmp_path / "gm"
    gm.mkdir(parents=True)
    eps = [{"episode_id": f"v5-fam-{'F' if g < 6 else 'G'}-g{g + 1:02d}-e{e + 1:02d}", "system_group_id": f"v5-fam-x-g{g + 1:02d}",
            "split": "test-composition"} for g in range(12) for e in range(15)]
    eps.append({"episode_id": "v5-fam-A-g01-e01", "system_group_id": "v5-fam-A-g01", "split": "train"})
    (gm / "episodes.json").write_text(json.dumps({"episodes": eps}))
    layers = []
    for li, strategies in enumerate((["oracle_hole", "m_s0", "o1_s0"], ["m_s1", "o1_s1"])):
        layer = tmp_path / f"loop{li}"
        records = []
        for e in eps[:-1]:
            case = e["episode_id"].lower()
            g = int(e["system_group_id"][-2:]) - 1
            shift = group_shift * (1 if g % 2 else -1)
            records.append({"case": case, "blind_success": bool(rng.random() < 0.3)})
            for s in strategies:
                k = int(s[-1]) if s[-1].isdigit() else 0
                p = {"oracle_hole": 0.95}.get(s, (p_m if s.startswith("m_") else p_o)[k] + shift)
                if drop and (case, s) in drop:
                    continue
                d = layer / "runs" / f"{case}-ins-{s.replace('_', '-')}" / "episode"
                d.mkdir(parents=True)
                (d / "outcome.json").write_text(json.dumps({"success": bool(rng.random() < p)}))
        (layer / "plan.json").write_text(json.dumps({"strategies": strategies, "episodes": records}))
        layers.append(layer)
    return gm, layers


def test_clear_advantage_is_supported_in_both_seeds(tmp_path):
    t = _mod()
    gm, layers = _setup(tmp_path)
    out = t.summarize(gm, layers)
    assert out["episodes_out_of_range_test"] == 180 and out["verdict"] == "support"
    for k in (0, 1):
        s = out["seeds"][k]
        assert s["episodes"] == 180 and s["groups"] == 12 and s["interval95"][0] > 0
        assert abs(s["difference"] - (s["m_rate"] - s["o1_rate"])) < 1e-12
    assert out["rates"]["oracle_hole"]["n"] == 180 and out["rates"]["blind"]["n"] == 180


def test_no_difference_gives_no_support_and_one_seed_gives_partial(tmp_path):
    t = _mod()
    gm, layers = _setup(tmp_path / "a", p_m=(0.5, 0.5), p_o=(0.5, 0.5), seed=1)
    assert t.summarize(gm, layers)["verdict"] == "no support"
    gm, layers = _setup(tmp_path / "b", p_m=(0.85, 0.5), p_o=(0.45, 0.5), seed=2)
    assert t.summarize(gm, layers)["verdict"] == "partial"


def test_interval_is_clustered_by_group(tmp_path):
    """A group-level effect widens the interval beyond what independent episodes would give."""
    t = _mod()
    groups = [f"g{g}" for g in range(12) for _ in range(15)]
    rng = np.random.default_rng(0)
    flat = rng.choice([-1.0, 0.0, 1.0], 180, p=[0.2, 0.5, 0.3])
    clustered = np.repeat(rng.choice([-1.0, 1.0], 12), 15) * 0.6 + flat * 0.4
    w_flat = np.diff(t.cluster_interval(groups, flat, draws=2000))[0]
    w_clu = np.diff(t.cluster_interval(groups, clustered, draws=2000))[0]
    assert w_clu > 1.5 * w_flat
    assert t.cluster_interval(groups, flat, draws=500) == t.cluster_interval(groups, flat, draws=500)  # fixed rng


def test_missing_outcomes_are_dropped_pairwise_and_listed(tmp_path):
    t = _mod()
    drop = {("v5-fam-f-g01-e01", "m_s0"), ("v5-fam-f-g01-e02", "o1_s0")}
    gm, layers = _setup(tmp_path, drop=drop)
    out = t.summarize(gm, layers)
    assert out["seeds"][0]["episodes"] == 178 and out["seeds"][1]["episodes"] == 180
    assert out["missing"] == {"m_s0": ["v5-fam-f-g01-e01"], "o1_s0": ["v5-fam-f-g01-e02"]}


def test_a_planned_case_outside_the_test_split_stops(tmp_path):
    t = _mod()
    gm, layers = _setup(tmp_path)
    plan = json.loads((layers[0] / "plan.json").read_text())
    plan["episodes"].append({"case": "v5-fam-a-g01-e01", "blind_success": True})
    (layers[0] / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(SystemExit):
        t.summarize(gm, layers)
