"""Error-against-FLOPs figure (scripts/v5_flops_plot.py): seed means, measured vs derived vs unmeasured points."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "v5_flops_plot.py"
KS = (1, 3, 5, 9, 17, 33)


def _summary(runs: Path, run: str, base: float) -> None:
    d = runs / run / "eval-test-ood-k"
    d.mkdir(parents=True)
    other = {str(k): 9.0 for k in KS}  # another query fraction: must not be used
    (d / "summary.json").write_text(json.dumps({"k_curve": {"by_query_fraction": {
        "0.00": {"k_err_mm": {str(k): base - 0.01 * i for i, k in enumerate(KS)}}, "-0.50": {"k_err_mm": other}}}}))


def test_points_seed_means_and_flops_sources(tmp_path):
    runs = tmp_path / "runs"
    _summary(runs, "V5-M-s0", 0.30)
    _summary(runs, "V5-M-s1", 0.40)
    _summary(runs, "V5-O4b-s0", 0.35)
    _summary(runs, "V5-O5-s0", 0.50)
    flops = tmp_path / "f.json"
    flops.write_text(json.dumps({"arms": {"M": {"K=1": 34.7, "K=9": 115.1, "K=17": 195.5, "K=33": 356.3},
                                          "O4b": {"K=9": 114.1}, "O5": {"K=8": 24.8}}}))
    out = tmp_path / "plot"
    res = subprocess.run([sys.executable, str(SCRIPT), "--runs", str(runs), "--flops", str(flops), "--output", str(out)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    pts = json.loads((out / "points.json").read_text())
    m = {p["k"]: p for p in pts["points"] if p["arm"] == "M"}
    assert sorted(m) == [1, 9, 17, 33] and abs(m[1]["error_mm"] - 0.35) < 1e-12  # mean of the two seeds, 0 % only
    assert m[9]["gflop"] == 115.1 and m[9]["flops_source"] == "measured"
    o5 = {p["k"]: p for p in pts["points"] if p["arm"] == "O5"}
    assert sorted(o5) == list(KS) and abs(o5[3]["gflop"] - 3 * 24.8) < 1e-9 and o5[3]["flops_source"] == "derived"
    assert "M K=3" in pts["unmeasured"] and "O4b K=1" in pts["unmeasured"] and "O4b K=9" not in pts["unmeasured"]
    svg = (out / "flops-vs-error.svg").read_text()
    assert svg.startswith("<svg") and svg.count("<polyline") == 3  # M, O4b, O5
