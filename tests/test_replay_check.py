"""Replay determinism check (scripts/p_layer_v3/replay_check.py): identical before the insertion, any drift caught."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "p_layer_v3" / "replay_check.py"


def _run(root: Path, name: str, rows: list[dict], insert_start: float = 2.0) -> Path:
    ep = root / name / "episode"
    ep.mkdir(parents=True)
    (ep / "model-observations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (ep / "outcome.json").write_text(json.dumps({"probe": {"insert_start_s": insert_start}, "success": True}))
    return root / name


def _rows(drift_at=None, drift=0.0, after_insert=0.0):
    rows = []
    for k in range(40):
        t = -1.0 + 0.1 * k
        q = [0.1 * k, 0.2, -0.3 + (drift if drift_at is not None and k >= drift_at else 0.0)]
        if t >= 2.0:
            q[0] += after_insert  # the insertion itself differs: not compared
        rows.append({"physics_step": k, "time_s": t, "event": "step", "encoder_observation": {"arm_joint_positions_rad": q},
                     "action": {"arm_joint_positions_rad": q, "phase": "probe_dwell"}})
    return rows


def _check(tmp_path, orig, rep):
    out = tmp_path / "check.json"
    res = subprocess.run([sys.executable, str(SCRIPT), "--pairs", f"{orig}:{rep}", "--output", str(out)],
                         capture_output=True, text=True)
    return res.returncode, json.loads(out.read_text())


def test_identical_touches_pass_even_when_the_insertion_differs(tmp_path):
    orig = _run(tmp_path, "orig", _rows())
    rep = _run(tmp_path, "rep", _rows(after_insert=0.5))
    code, out = _check(tmp_path, orig, rep)
    assert code == 0 and out["pass"] and out["pairs"][0]["max_abs_diff"] == 0.0
    assert out["pairs"][0]["steps"] == [30, 30]  # rows before insert_start_s = 2.0 only


def test_a_drift_during_the_touches_fails(tmp_path):
    orig = _run(tmp_path, "orig", _rows())
    rep = _run(tmp_path, "rep", _rows(drift_at=20, drift=1e-4))
    code, out = _check(tmp_path, orig, rep)
    assert code == 1 and not out["pass"]
    assert out["pairs"][0]["worst_field"].endswith("arm_joint_positions_rad[2]")
    assert abs(out["pairs"][0]["max_abs_diff"] - 1e-4) < 1e-9


def test_a_missing_step_or_field_fails(tmp_path):
    orig = _run(tmp_path, "orig", _rows())
    short = _rows()
    del short[10]
    code, _ = _check(tmp_path, orig, _run(tmp_path, "short", short))
    assert code == 1
    extra = _rows()
    extra[5]["encoder_observation"]["finger_joint_positions_m"] = [0.01, 0.01]
    code, out = _check(tmp_path, orig, _run(tmp_path, "extra", extra))
    assert code == 1 and out["pairs"][0]["missing_fields"] == 2
