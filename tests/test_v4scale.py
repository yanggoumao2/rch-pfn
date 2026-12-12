"""v4 scaling-curve configs (configs/labutopia/v4scale) and launcher: risk checks, no training."""
from __future__ import annotations

import importlib.util
import json
import subprocess
from collections import Counter
from pathlib import Path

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


def test_scale_table_reads_query_zero_and_removes_bias(tmp_path):
    t = _load("scale_table")
    for run, shift in (("V4S-twopass-n6-s0", 0.3), ("V4S-onepass-n6-s0", 0.0)):
        out = tmp_path / run / "eval-val"
        out.mkdir(parents=True)
        rows = []
        for k in range(4):
            true = [0.1 * k, -0.1 * k]
            for fraction, noise in ((0.0, 0.1), (0.5, 9.0)):
                believed = [true[0] + shift + (noise if k % 2 else -noise), true[1]]
                rows.append({"query_fraction": fraction, "true_offset_uv_mm": true,
                             "q0": {"offset_uv_mm": believed}, "q1": {"offset_uv_mm": believed}})
        (out / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    two = t.errors(tmp_path / "V4S-twopass-n6-s0" / "eval-val" / "episodes.jsonl")
    assert two["episodes"] == 4
    assert abs(two["q1"]["err"] - 0.3) < 1e-9 and abs(two["q1"]["debiased"] - 0.1) < 1e-9
    assert t.cell_of("V4-rounds1-s2") == ("onepass", 24, 2)
