"""v4 scaling-curve configs (configs/labutopia/v4scale) and launcher: risk checks, no training."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
V4SCALE = REPO_ROOT / "configs" / "labutopia" / "v4scale"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, V4SCALE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_subsets_are_nested_family_balanced_and_differ_by_seed():
    m = _load("make_configs")
    six = [m.subset(6, i) for i in range(5)]
    for i in range(5):
        twelve = m.subset(12, i)
        assert set(six[i]) < set(twelve)
        assert Counter(s.split("-")[2] for s in six[i]) == {"A": 2, "B": 2, "C": 2}
        assert Counter(s.split("-")[2] for s in twelve) == {"A": 4, "B": 4, "C": 4}
    assert len({tuple(s) for s in six}) == 5


def test_committed_configs_match_the_generator_and_pair_arms():
    m = _load("make_configs")
    files = sorted((V4SCALE / "runs").glob("*.yaml"))
    expected = {name for name, arm, n, _ in m.runs() if (arm, n) not in m.REUSED_V4}
    assert {f.stem for f in files} == expected and len(expected) == 27
    for name, arm, n, i in m.runs():
        if (arm, n) in m.REUSED_V4:
            continue
        text = (V4SCALE / "runs" / f"{name}.yaml").read_text()
        assert text == m.config_text(arm, n, i)
        raw = yaml.safe_load(text)
        assert raw["train"]["seed"] == m.TRAIN_SEEDS[i]
        assert raw["train"].get("train_system_ids", []) == (m.subset(n, i) if n < 24 else [])
        assert (V4SCALE / "runs" / raw["base"]).resolve().exists()


def test_v4_seeds_are_reused_for_the_24_system_cells():
    m = _load("make_configs")
    for i, seed in enumerate(m.TRAIN_SEEDS[:3]):
        for v4 in ("sim_force", "rounds1"):
            path = REPO_ROOT / "configs" / "labutopia" / "v4" / (f"{v4}.yaml" if i == 0 else f"seeds/{v4}_s{i}.yaml")
            raw = yaml.safe_load(path.read_text())
            assert raw.get("train", {}).get("seed", 20261025) == seed


def test_launcher_parses_and_orders_the_key_point_first():
    script = REPO_ROOT / "scripts" / "mainline_v4scale.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    order = subprocess.run(["bash", "-c", f"eval \"$(sed -n '/^ORDER=()/,/^add loop 24/p' {script})\"; "
                            'printf "%s\\n" "${ORDER[@]}"'], check=True, capture_output=True, text=True).stdout.split()
    assert order[:6] == ["V4S-twopass-n6-s0", "V4S-onepass-n6-s0", "V4S-twopass-n6-s1", "V4S-onepass-n6-s1",
                         "V4S-twopass-n6-s2", "V4S-onepass-n6-s2"]
    m = _load("make_configs")
    assert sorted(order) == sorted(name for name, arm, n, _ in m.runs() if (arm, n) not in m.REUSED_V4)


def _write_eval(path, rows):
    path.mkdir(parents=True)
    (path / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _row(group, ep, true, believed, fraction=0.0):
    return {"system_id": group, "episode_id": ep, "query_fraction": fraction, "true_offset_uv_mm": true,
            "q0": {"offset_uv_mm": believed}, "q1": {"offset_uv_mm": believed}}


def test_scale_table_uses_the_val_bias_and_reads_query_zero_only(tmp_path):
    t = _load("scale_table")
    run = tmp_path / "V4S-twopass-n6-s0"
    # val: constant bias +0.3 in u, noise +-0.1 -> err 0.3, debiased in sample 0.1; a 50 % row is ignored
    _write_eval(run / "eval-val", [_row("v4-v", f"e{k}", [0.1 * k, 0.0], [0.1 * k + 0.3 + (0.1 if k % 2 else -0.1), 0.0])
                                   for k in range(4)] + [_row("v4-v", "e9", [0, 0], [9, 9], 0.5)])
    # scale test: bias +0.5 (its own mean); the val bias (0.3) leaves 0.2 -- not 0 as test-set self-debiasing would
    _write_eval(run / "eval-scaletest-system", [_row("v4-g1", f"t{k}", [0.0, 0.0], [0.5, 0.0]) for k in range(3)])
    _write_eval(run / "eval-scaletest-composition", [_row("v4-g2", f"t{k}", [0.0, 0.0], [0.5, 0.0]) for k in range(3)])
    (run / "validation-000200.json").write_text(json.dumps({"loss": 1.0}))
    (run / "validation-000400.json").write_text(json.dumps({"loss": 0.5}))
    (run / "validation-000600.json").write_text(json.dumps({"loss": 0.7}))
    blind = t.run_record(tmp_path, "V4S-twopass-n6-s0", scaletest=False)
    assert "scaletest" not in blind and blind["best_step"] == 400
    assert abs(blind["val"]["err"] - 0.3) < 1e-9 and abs(blind["val"]["debiased_in_sample"] - 0.1) < 1e-9
    rec = t.run_record(tmp_path, "V4S-twopass-n6-s0", scaletest=True)
    assert rec["scaletest"]["episodes"] == 6 and set(rec["scaletest"]["by_group"]) == {"v4-g1", "v4-g2"}
    assert abs(rec["scaletest"]["debiased_with_val_bias"] - 0.2) < 1e-9
    assert t.cell_of("V4-rounds1-s2") == ("onepass", 24, 2)


def test_primary_comparison_is_episode_level_and_clustered_by_group():
    t = _load("scale_table")
    rng = np.random.default_rng(1)

    def recs(level):
        return [{"scaletest": {"per_episode": {f"g{g}/t{e}": level + 0.05 * g + float(rng.normal(0, 0.01))
                                               for g in range(6) for e in range(15)}}} for _ in range(3)]
    res = t.compare(recs(0.30), recs(0.20))
    assert res["episodes"] == 90 and abs(res["mean_difference_mm"] - 0.10) < 0.01
    assert res["wilcoxon_one_sided_p"] < 1e-6 and 0.09 < res["cluster_bootstrap_95"][0] < res["cluster_bootstrap_95"][1] < 0.11
    assert set(res["by_group"]) == {f"g{g}" for g in range(6)}
    # clustering: one group-level shift makes the interval much wider than episode-level noise would
    one_group = {f"g{g}/t{e}": (0.5 if g == 0 else 0.0) + float(rng.normal(0, 0.01)) for g in range(6) for e in range(15)}
    lo, hi = t.cluster_boot(one_group, draws=2000)
    assert hi - lo > 0.2


def test_launcher_scores_the_scale_test_only_after_unblinding():
    text = (REPO_ROOT / "scripts" / "mainline_v4scale.sh").read_text()
    body = text[text.index("evaluate_run() {"):]
    assert "if unblinded; then evaluate_scaletest" in body
    assert 'unblinded() { [[ -f $LOG/UNBLIND_TEST' in text
    # every scale-test evaluation call sits in evaluate_scaletest, which is only called behind unblinded
    calls = [line for line in text.splitlines() if "evaluate_scaletest $" in line]
    assert calls and all("unblinded" in line or line.strip().startswith("evaluate_scaletest $r &") for line in calls)


def test_scale_table_refuses_non_v4_episodes(tmp_path):
    t = _load("scale_table")
    _write_eval(tmp_path / "x", [_row("v5-fam-E-g01", "e01", [0, 0], [0, 0])])
    with pytest.raises(SystemExit):
        t.rows_at_zero(tmp_path / "x" / "episodes.jsonl")


def _fake_runs(root, skip=None, short=None):
    """Two-pass runs of every pre-registered seed with 6 scale-test episodes; 6 systems worse by 0.2 mm."""
    t = _load("scale_table")
    names = []
    for n, seeds in t.PREREG_SEEDS.items():
        for s in seeds:
            name = t.run_name("twopass", n, s)
            names.append(name)
            if name == skip:
                continue
            err = {6: 0.5, 12: 0.4, 24: 0.3}[n] + 0.01 * s
            rows = [_row(f"v4-g{g}", f"t{k}", [0.0, 0.0], [err + 0.01 * k, 0.0]) for g in range(3) for k in range(2)]
            _write_eval(root / name / "eval-scaletest-system", rows[:5] if name == short else rows)
            _write_eval(root / name / "eval-scaletest-composition", [])
    return names


def _table(tmp_path, names, *extra):
    out = tmp_path / "out.json"
    subprocess.run([sys.executable, str(REPO_ROOT / "configs" / "labutopia" / "v4scale" / "scale_table.py"), "--runs",
                    str(tmp_path / "runs"), "--order", *names, "--output", str(out), "--scaletest",
                    "--expect-episodes", "6", *extra], check=True, capture_output=True)
    return json.loads(out.read_text())


def test_scale_table_withholds_the_criterion_when_a_run_or_episode_is_missing(tmp_path):
    names = _fake_runs(tmp_path / "runs")
    full = _table(tmp_path, names)
    # only two-pass runs exist here: the other arms are listed as missing but do not touch the verdict
    assert not any("twopass" in k or "sim_force" in k for k in full["completeness"]["missing"])
    assert full["completeness"]["unregistered_missing_primary"] == [] and full["primary"]["seeds"] == {"6": [0, 1, 2, 3, 4], "12": [0, 1, 2], "24": [0, 1, 2]}
    assert isinstance(full["primary"]["criterion_met"], bool)
    assert full["primary"]["24_vs_6"]["groups_positive"] == "3/3"
    # one 6-system seed lost, one 12-system run short of an episode: no verdict, both listed
    names = _fake_runs(tmp_path / "runs2", skip="V4S-twopass-n6-s4", short="V4S-twopass-n12-s1")
    (tmp_path / "runs").rename(tmp_path / "runs-full")
    (tmp_path / "runs2").rename(tmp_path / "runs")
    gap = _table(tmp_path, names)
    assert gap["primary"]["criterion_met"] is None
    assert set(gap["completeness"]["unregistered_missing_primary"]) == {"V4S-twopass-n6-s4", "V4S-twopass-n12-s1"}
    assert "5 of 6" in gap["completeness"]["missing"]["V4S-twopass-n12-s1"]
    # registered as missing by the pre-registration's rules: the verdict is given on the remaining runs
    reg = _table(tmp_path, names, "--registered-missing", "V4S-twopass-n6-s4", "V4S-twopass-n12-s1")
    assert isinstance(reg["primary"]["criterion_met"], bool) and reg["primary"]["seeds"]["6"] == [0, 1, 2, 3]


def test_launcher_counts_the_new_groups_only_when_declared_at_unblinding():
    text = (REPO_ROOT / "scripts" / "mainline_v4scale.sh").read_text()
    assert "new_groups() { grep -q '^new_groups' $LOG/UNBLIND_TEST" in text
    assert "! new_groups || [[ -f $DSN/manifest.json ]]" in text
    assert "if new_groups; then evaluate $1 test_system $DSN $GSN scalenew-system; fi" in text
    assert "--expect-episodes $(new_groups && echo 180 || echo 90)" in text
    assert "loop_ready() { [[ -f $LOG/LOOP_READY ]]" in text
