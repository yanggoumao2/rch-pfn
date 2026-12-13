"""Synthetic check of the scale_table.py fix (pre-registration 8.2 item 2). No real data is read.
  SCALE_TABLE=path/to/scale_table.py pytest -q -p no:cacheprovider test_scale_table_fix.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT = os.environ.get("SCALE_TABLE", str(Path(__file__).with_name("scale_table.py")))
GROUPS = [f"v4-g{g:02d}" for g in range(6)]
ARMS = {"twopass": {6: range(5), 12: range(3)}, "onepass": {6: range(5), 12: range(3)}}
REUSED = {"V4-sim_force": "twopass", "V4-rounds1": "onepass"}


def write_eval(run_dir: Path, tag: str, err_mm: float, rng) -> None:
    d = run_dir / f"eval-{tag}"
    d.mkdir(parents=True)
    rows = []
    for g in GROUPS:
        for e in range(15):
            true = rng.normal(0, 1, 2)
            ang = rng.uniform(0, 2 * np.pi)
            belief = true + err_mm * np.array([np.cos(ang), np.sin(ang)])
            rows.append({"system_id": g, "episode_id": f"e{e:02d}", "query_fraction": 0.0,
                         "q1": {"offset_uv_mm": belief.tolist()}, "true_offset_uv_mm": true.tolist()})
    (d / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_runs(root: Path, skip: set[str]) -> list[str]:
    rng = np.random.default_rng(1)
    names = []
    for arm, cells in ARMS.items():
        for n, seeds in cells.items():
            for s in seeds:
                names.append(f"V4S-{arm}-n{n}-s{s}")
    names += [f"{k}-s{s}" for k in REUSED for s in range(3)]
    for name in names:
        n = 24 if name.startswith("V4-") else int(name.split("-n")[1].split("-")[0])
        err = {6: 3.0, 12: 2.0, 24: 1.0}[n]
        run = root / name
        run.mkdir(parents=True)
        (run / "validation-1000.json").write_text(json.dumps({"loss": 1.0}))
        write_eval(run, "val", err, rng)
        if name not in skip:
            write_eval(run, "scaletest-system", err, rng)
    return names


def run_table(tmp_path: Path, skip: set[str]):
    names = make_runs(tmp_path / "runs", skip)
    out = tmp_path / "out.json"
    p = subprocess.run([sys.executable, SCRIPT, "--runs", str(tmp_path / "runs"), "--order", *names,
                        "--output", str(out), "--scaletest", "--tags", "scaletest-system"],
                       capture_output=True, text=True, timeout=300)
    return p, (json.loads(out.read_text()) if out.exists() else None)


def test_primary_computable_also_reports_12_vs_6_and_24_vs_12(tmp_path):
    p, out = run_table(tmp_path, set())
    assert p.returncode == 0, p.stderr[-2000:]
    assert out["primary"]["criterion_met"] is True
    desc = out["descriptive"]
    assert {"twopass_12_vs_6", "twopass_24_vs_12"} <= set(desc)
    assert desc["twopass_12_vs_6"]["mean_difference_mm"] > 0.5 and desc["twopass_24_vs_12"]["mean_difference_mm"] > 0.5
    assert "onepass_minus_twopass_n6" in desc  # the arm comparisons are still there


def test_missing_twopass_cell_gives_null_criterion_without_crash(tmp_path):
    # every twopass n12 run lacks its scale-test evaluation: the primary cannot be computed
    p, out = run_table(tmp_path, {f"V4S-twopass-n12-s{s}" for s in range(3)})
    assert p.returncode == 0, p.stderr[-2000:]
    assert out["primary"]["criterion_met"] is None
    assert set(out["completeness"]["unregistered_missing_primary"]) == {f"V4S-twopass-n12-s{s}" for s in range(3)}
    assert "twopass_12_vs_6" not in out.get("descriptive", {}) and "twopass_24_vs_12" not in out.get("descriptive", {})
