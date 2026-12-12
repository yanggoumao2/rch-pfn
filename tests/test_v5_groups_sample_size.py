"""V5 n* script (configs/labutopia/v5/sample_size.py): reads O1/O2 dev evaluations only, never M."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "configs" / "labutopia" / "v5" / "sample_size.py"
CONFIG = REPO_ROOT / "configs" / "labutopia" / "v5" / "system_groups_v5.json"


def _load():
    spec = importlib.util.spec_from_file_location("v5_sample_size", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(errors):
    return "".join(json.dumps({"system_id": "v5-fam-F-d01", "episode_id": f"e{k:02d}", "query_fraction": q,
                               "true_offset_uv_mm": [0.0, 0.0], "q1": {"offset_uv_mm": [err if q == 0 else 9.0, 0.0]}}) + "\n"
                   for k, err in enumerate(errors) for q in (0.0, 0.5))


def _fake_runs(root: Path, n=30, o1=0.30, o2=0.28, noise=0.05, seed=0, m_split="eval-val"):
    rng = np.random.default_rng(seed)
    for arm, level in (("V5-O1", o1), ("V5-O2", o2)):
        for s in range(5):
            d = root / f"{arm}-s{s}" / "eval-ooddev"
            d.mkdir(parents=True)
            (d / "episodes.jsonl").write_text(_rows(np.abs(level + rng.normal(0, noise, n))))
    if m_split:  # bait: M's evaluation files, unparseable, so any read of them would crash
        for s in range(5):
            d = root / f"V5-M-s{s}" / m_split
            d.mkdir(parents=True)
            (d / "episodes.jsonl").write_text("M RESULTS MUST NOT BE READ\n")
    return root


def test_whitelist_refuses_m_other_splits_and_escapes(tmp_path):
    t = _load()
    _fake_runs(tmp_path)
    assert len(t.ALLOWED) == 10 and all(r.startswith(("V5-O1-s", "V5-O2-s")) for r in t.ALLOWED)
    for rel in ("V5-M-s0/eval-val/episodes.jsonl", "V5-M-s0/eval-ooddev/episodes.jsonl", "V5-O1-s0/eval-ooddev/../../V5-M-s0/eval-ooddev/episodes.jsonl",
                "V5-O1-s0/eval-test/episodes.jsonl", "V5-O1-s5/eval-ooddev/episodes.jsonl", "/etc/passwd"):
        with pytest.raises(SystemExit):
            t.read_allowed(tmp_path, rel)
    assert t.read_allowed(tmp_path, "V5-O1-s0/eval-ooddev/episodes.jsonl").startswith(b"{")


def test_a_symlink_from_a_whitelisted_name_to_m_is_refused(tmp_path):
    t = _load()
    _fake_runs(tmp_path)
    o1 = tmp_path / "V5-O1-s0" / "eval-ooddev"
    (o1 / "episodes.jsonl").unlink()
    (o1 / "episodes.jsonl").symlink_to(tmp_path / "V5-M-s0" / "eval-val" / "episodes.jsonl")
    with pytest.raises(SystemExit):
        t.read_allowed(tmp_path, "V5-O1-s0/eval-ooddev/episodes.jsonl")


def test_the_script_never_opens_an_m_file(tmp_path):
    """Run main under an audit hook that records every file opened; M's files must not appear."""
    runs = _fake_runs(tmp_path / "runs")
    out = tmp_path / "n.json"
    probe = textwrap.dedent(f"""
        import json, runpy, sys
        opened = []
        sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if ev == "open" and args and isinstance(args[0], str) else None)
        sys.argv = ["sample_size.py", "--runs", {str(runs)!r}, "--output", {str(out)!r}, "--config", {str(CONFIG)!r}]
        try:
            runpy.run_path({str(SCRIPT)!r}, run_name="__main__")
        finally:
            sys.stderr.write("OPENED " + json.dumps([p for p in opened if {str(runs)!r} in p]) + "\\n")
    """)
    res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    opened = json.loads(res.stderr.split("OPENED ", 1)[1])
    assert len(opened) == 10 and not [p for p in opened if "V5-M" in p]
    assert all("/V5-O1-s" in p or "/V5-O2-s" in p for p in opened)
    result = json.loads(out.read_text())
    assert result["read"] == list(_load().ALLOWED) and len(result["inputs_sha256"]) == 10
    assert result["layout"] == json.loads(CONFIG.read_text())["layout"] and result["out_of_range_families"] in (2, 3)
    assert len(result["layout_sha256"]) == 64 and result["config_sha256"] == hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    rel = "V5-O1-s0/eval-ooddev/episodes.jsonl"  # equals sha256sum of the file (raw bytes)
    assert result["inputs_sha256"][rel] == hashlib.sha256((runs / rel).read_bytes()).hexdigest()


def test_refuses_to_run_once_any_m_dev_evaluation_exists(tmp_path):
    """reviewer S-1: n* before M's dev evaluation, enforced by the code (directory listed, never opened)."""
    runs = _fake_runs(tmp_path / "runs", m_split="eval-ooddev")
    out = tmp_path / "n.json"
    res = subprocess.run([sys.executable, str(SCRIPT), "--runs", str(runs), "--config", str(CONFIG), "--output", str(out)],
                         capture_output=True, text=True)
    assert res.returncode != 0 and "M dev evaluations already exist" in res.stderr and not out.exists()


def test_formula_matches_the_preregistration_and_caps_at_270(tmp_path):
    t = _load()
    rng = np.random.default_rng(3)
    n = 30
    o1 = [{f"e{k}": 0.30 + x for k, x in enumerate(rng.normal(0, 0.05, n))} for _ in range(5)]
    o2 = [{f"e{k}": 0.28 + x for k, x in enumerate(rng.normal(0, 0.05, n))} for _ in range(5)]
    res = t.n_star(o1, o2, families=2)
    a = np.array([[e[f"e{k}"] for k in range(n)] for e in o1])
    b = np.array([[e[f"e{k}"] for k in range(n)] for e in o2])
    sd = max(np.std(a.mean(0) - b.mean(0), ddof=1), np.mean([np.std(x - y, ddof=1) for x, y in zip(a, b)]) / math.sqrt(5))
    sd_u = sd * 1.136  # one-sided 80 % upper bound factor at n = 30 (pre-registration section 2)
    delta = 0.08 * min(a.mean(), b.mean())  # F-2: relative to the stronger of O1 and O2 (here O2)
    assert abs(res["delta_mm"] - delta) < 1e-12 and res["o2_mean_err_mm"] < res["o1_mean_err_mm"]
    assert res["delta_from"] == "O2"
    expect = math.ceil(1.9 * (2.576 + 0.842) ** 2 * sd_u ** 2 / delta ** 2 / 0.955)
    assert abs(res["sd_upper80"] / res["sd"] - 1.136) < 1e-3 and abs(res["n_star"] - expect) <= 1
    assert res["test_episodes"] >= min(res["n_star"], 270) and (res["test_episodes"] - 180) % 15 == 0
    # very noisy dev set: capped at 270 = 6 more groups, 3 per family (A-E: F, G), and flagged
    loud = t.n_star([{k: v * 0 + 0.3 + 0.5 * rng.normal() for k, v in e.items()} for e in o1], o2, families=2)
    assert loud["test_episodes"] == 270 and loud["groups_added_per_family"] == [3, 3] and loud["power_below_80"]
    # unequal episode sets: no answer
    with pytest.raises(SystemExit):
        t.n_star(o1[:4] + [dict(list(o1[4].items())[1:])], o2, families=2)


def test_refuses_to_overwrite_a_computed_answer(tmp_path):
    runs = _fake_runs(tmp_path / "runs")
    out = tmp_path / "n.json"
    out.write_text("{}")
    res = subprocess.run([sys.executable, str(SCRIPT), "--runs", str(runs), "--config", str(CONFIG), "--output", str(out)],
                         capture_output=True, text=True)
    assert res.returncode != 0 and out.read_text() == "{}"
