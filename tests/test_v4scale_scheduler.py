"""Regression tests for the real v4scale scheduler loop with isolated tools and paths."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "scripts" / "mainline_v4scale.sh"


def _project(tmp_path: Path, order: tuple[str, ...], reused: tuple[str, ...] = (), *, sleep_mode: str = "plain"):
    root = tmp_path / "project"
    root.mkdir()
    artifacts = root / "artifacts"
    tools = root / "mock-bin"
    (root / ".venv" / "bin").mkdir(parents=True)
    (root / "configs" / "labutopia" / "v4scale" / "runs").mkdir(parents=True)
    (root / "logs" / "mainline" / "v4scale").mkdir(parents=True)
    tools.mkdir()

    source = SOURCE.read_text()
    source, p_count = re.subn(r"(?m)^P=.*$", f"P={root}", source, count=1)
    source, a_count = re.subn(r"(?m)^A=.*$", f"A={artifacts}", source, count=1)
    assert p_count == a_count == 1, "scheduler P/A path assignments changed"
    source, order_count = re.subn(
        r"(?ms)^ORDER=\(\)\n.*?^add loop 24 0 1 2\n",
        "ORDER=(" + " ".join(order) + ")\n",
        source,
        count=1,
    )
    assert order_count == 1, "scheduler ORDER block changed"
    source, reused_count = re.subn(r"(?m)^REUSED=\(.*\)$", "REUSED=(" + " ".join(reused) + ")", source, count=1)
    assert reused_count == 1, "scheduler REUSED declaration changed"
    script = root / "scripts" / "mainline_v4scale.sh"
    script.parent.mkdir(parents=True)
    script.write_text(source)

    python_mock = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

root = Path(os.environ["MOCK_ROOT"])
log = root / "mock-events.jsonl"
args = sys.argv[1:]
if args and args[0] == "-":
    sys.stdin.read()
    event = {"kind": "preflight"}
elif args and args[0].endswith("mainline_eval.py"):
    def arg(flag):
        return args[args.index(flag) + 1]
    output = Path(arg("--output"))
    event = {
        "kind": "eval", "checkpoint": arg("--checkpoint"), "split": arg("--split"),
        "data": arg("--data"), "output": str(output),
        "unblinded": (root / "logs/mainline/v4scale/UNBLIND_TEST").exists(),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text("{}\n")
elif args and args[0].endswith("scale_table.py"):
    event = {"kind": "table", "args": args}
else:
    event = {"kind": "other", "args": args}
with log.open("a") as stream:
    stream.write(json.dumps(event) + "\n")
'''
    py = root / ".venv" / "bin" / "python"
    py.write_text(python_mock)
    py.chmod(0o755)

    train_mock = tools / "rch-pfn"
    train_mock.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$MOCK_ROOT/train-calls.log"\nexit 0\n')
    train_mock.chmod(0o755)
    (root / ".venv" / "bin" / "rch-pfn").symlink_to(train_mock)
    pgrep_mock = tools / "pgrep"
    pgrep_mock.write_text("#!/bin/sh\nexit 1\n")
    pgrep_mock.chmod(0o755)
    sleep_mock = tools / "sleep"
    sleep_mock.write_text(r'''#!/usr/bin/env python3
import os, time
from pathlib import Path

root = Path(os.environ["MOCK_ROOT"])
count_file = root / "sleep-count"
count = int(count_file.read_text()) + 1 if count_file.exists() else 1
count_file.write_text(str(count))
if os.environ.get("MOCK_SLEEP_MODE") == "retry":
    log = root / "logs/mainline/v4scale/V4S-twopass-n6-s0.log"
    if count == 1:
        log.write_text("train start replaced\ntrain exit=0 now\ndone now\n")
    elif count == 2:
        (root / "logs/mainline/v4scale/UNBLIND_TEST").write_text("lead\n")
        manifest = root / "data/mainline-v4scaletest-sim_force/manifest.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("{}\n")
time.sleep(0.01)
''')
    sleep_mock.chmod(0o755)

    env = os.environ.copy()
    env.update({
        "MOCK_ROOT": str(root),
        "MOCK_SLEEP_MODE": sleep_mode,
        "PATH": str(tools) + os.pathsep + env.get("PATH", ""),
        "POLL": "0.01",
        "MIN_FREE_MIB": "0",
    })
    return root, script, env


def _clean_training(root: Path, run: str, *, reused: bool = False) -> None:
    run_dir = root / "runs" / "mainline" / run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "best.pt").write_bytes(b"mock checkpoint\n")
    log = root / ("logs/mainline/v4/" if reused else "logs/mainline/v4scale/") / f"{run}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("train start mocked\ntrain exit=0 now\ndone now\n")
    if reused:
        eval_val = run_dir / "eval-val"
        eval_val.mkdir()
        (eval_val / "summary.json").write_text("{}\n")


def _unblind(root: Path) -> None:
    log = root / "logs/mainline/v4scale"
    (log / "UNBLIND_TEST").write_text("lead\n")
    manifest = root / "data/mainline-v4scaletest-sim_force/manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("{}\n")


def _events(root: Path) -> list[dict]:
    path = root / "mock-events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_failed_train_marker_can_be_replaced_and_test_waits_for_unblind(tmp_path):
    run = "V4S-twopass-n6-s0"
    root, script, env = _project(tmp_path, (run,), sleep_mode="retry")
    run_dir = root / "runs" / "mainline" / run
    run_dir.mkdir(parents=True)
    (run_dir / "best.pt").write_bytes(b"mock checkpoint\n")
    (root / "logs/mainline/v4scale" / f"{run}.log").write_text(
        "train start mocked\ntrain exit=1 now\ndone now\n"
    )

    result = subprocess.run(["bash", str(script)], cwd=root, env=env, capture_output=True, text=True, timeout=5)

    assert result.returncode == 0, result.stderr + result.stdout
    evals = [event for event in _events(root) if event["kind"] == "eval"]
    assert [(Path(e["checkpoint"]).parent.name, e["split"], e["unblinded"]) for e in evals] == [
        (run, "val", False),
        (run, "test_system", True),
        (run, "test_composition", True),
    ]
    assert not (root / "train-calls.log").exists(), "a completed run must not be retrained"
    assert "pipeline done" in result.stdout


def test_disabled_loop_arm_does_not_block_completion(tmp_path):
    run = "V4S-twopass-n6-s0"
    root, script, env = _project(tmp_path, (run, "V4S-loop-n6-s0"))
    _clean_training(root, run)
    _unblind(root)

    result = subprocess.run(["bash", str(script)], cwd=root, env=env, capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr + result.stdout
    assert "pipeline done" in result.stdout


def test_stale_log_cannot_make_scheduler_report_ready(tmp_path):
    run = "V4S-twopass-n6-s0"
    root, script, env = _project(tmp_path, (run,))
    _unblind(root)
    (root / "logs/mainline/v4scale" / f"{run}.log").write_text("train start mocked\n")
    output = (root / "scheduler.log").open("w")
    proc = subprocess.Popen(["bash", str(script)], cwd=root, env=env, stdout=output, stderr=subprocess.STDOUT,
                            start_new_session=True, text=True)
    try:
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and not (root / "sleep-count").exists() and proc.poll() is None:
            time.sleep(0.01)
        time.sleep(0.05)
        assert proc.poll() is None, (root / "scheduler.log").read_text()
        assert (root / "sleep-count").exists(), "scheduler did not reach its waiting loop"
        assert not any(event["kind"] in {"table", "eval"} for event in _events(root))
        assert "pipeline done" not in (root / "scheduler.log").read_text()
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=2)
        output.close()


def test_reused_v4_run_is_scored_after_unblind(tmp_path):
    reused = "V4-sim_force-s0"
    root, script, env = _project(tmp_path, (), (reused,))
    _clean_training(root, reused, reused=True)
    _unblind(root)

    result = subprocess.run(["bash", str(script)], cwd=root, env=env, capture_output=True, text=True, timeout=5)

    assert result.returncode == 0, result.stderr + result.stdout
    evals = [event for event in _events(root) if event["kind"] == "eval"]
    assert [(Path(e["checkpoint"]).parent.name, e["split"], e["unblinded"]) for e in evals] == [
        (reused, "test_system", True),
        (reused, "test_composition", True),
    ]
    assert "pipeline done" in result.stdout


def test_full_scale_test_and_restart_do_not_duplicate_scores(tmp_path):
    run = "V4S-twopass-n6-s0"
    root, script, env = _project(tmp_path, (run,))
    _clean_training(root, run)
    _unblind(root)
    (root / "logs/mainline/v4scale/UNBLIND_TEST").write_text("new_groups\n")
    manifest = root / "data/mainline-v4scalenew-sim_force/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}\n")
    for _ in range(2):
        subprocess.run(["bash", str(script)], cwd=root, env=env, check=True, timeout=5)
    events = _events(root)
    assert [Path(e["output"]).name for e in events if e["kind"] == "eval"] == [
        "eval-val", "eval-scaletest-system", "eval-scaletest-composition", "eval-scalenew-system",
    ]
    tables = [e["args"] for e in events if e["kind"] == "table"]
    assert len(tables) == 2
    for args in tables:
        assert args[args.index("--expect-episodes") + 1] == "180"
