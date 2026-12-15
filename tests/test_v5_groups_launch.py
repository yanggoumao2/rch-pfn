"""V5 training pipeline (scripts/mainline_v5.sh): run names, n* before M's dev evaluation, test only after unblinding."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "mainline_v5.sh"


def _sample_size():
    spec = importlib.util.spec_from_file_location("v5_sample_size", REPO_ROOT / "configs" / "labutopia" / "v5" / "sample_size.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bash(root: Path, body: str) -> list[str]:
    """Source the pipeline's functions in ROOT (no training, no GPU); evaluate is stubbed to log its calls."""
    calls = root / "calls.txt"
    calls.touch()
    script = f"""
        set -u
        export P={root} V5_SOURCE_ONLY=1
        source {SCRIPT}
        evaluate() {{ echo "$1 $5" >> {calls}; }}
        PREREG_SHA=$(sha256sum {root}/reports/mainline/V5/预注册.md | cut -d' ' -f1)
        {body}
    """
    subprocess.run(["bash", "-c", script], check=True, cwd=root)
    return calls.read_text().split("\n")[:-1]


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "hp"
    (root / ".venv" / "bin").mkdir(parents=True)
    os.symlink(sys.executable, root / ".venv" / "bin" / "python")
    (root / "reports" / "mainline" / "V5").mkdir(parents=True)
    (root / "reports" / "mainline" / "V5" / "预注册.md").write_text("frozen\n")
    # Isolate the shell gate. The real revision 10 checker has its own fixture suite.
    checker = root / "scripts" / "p_layer_v3" / "v5_unblind_check.py"
    checker.parent.mkdir(parents=True)
    checker.write_text("raise SystemExit(0)\n")
    (root / "logs" / "mainline" / "v5").mkdir(parents=True)
    (root / "logs" / "mainline" / "v5" / "LAYOUT").write_text(
        "layout train-A-E\nmain data/g-main\ndev data/g-dev\nconfig data/g-main/v5_config_chosen.json\n")
    return root


def test_done_after_stale_evaluates_once_and_requires_clean_exit(tmp_path):
    root = _root(tmp_path)
    calls = _bash(root, """
        r=V5-O2-s1
        EVALED[$r]=stale
        printf 'train exit=0 now\\ndone now\\n' > "$LOG/$r.log"
        schedule_done "$r"; wait
        schedule_done "$r"; wait
        [[ ${EVALED[$r]} == dev ]] || exit 1
        r=V5-O2-s2
        EVALED[$r]=stale
        printf 'train exit=1 now\\ndone now\\n' > "$LOG/$r.log"
        schedule_done "$r"; wait
        [[ ${EVALED[$r]} == failed ]]
    """)
    assert calls == ["V5-O2-s1 val", "V5-O2-s1 ooddev"]


def test_revision10_refusal_blocks_shell_gate(tmp_path):
    root = _root(tmp_path)
    log = root / "logs" / "mainline" / "v5"
    (log / "UNBLIND_TEST").touch()
    (log / "sample-size.json").write_text(json.dumps({"test_episodes": 180}))
    (root / "scripts/p_layer_v3/v5_unblind_check.py").write_text("raise SystemExit(3)\n")
    assert _bash(root, "evaluate_run V5-O2-s1") == ["V5-O2-s1 val", "V5-O2-s1 ooddev"]


def test_script_parses_and_registers_the_preregistered_runs():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
    order = subprocess.run(["bash", "-c", f"eval \"$(sed -n '/^ORDER=()/,/^add \"O5/p' {SCRIPT})\"; printf '%s\\n' \"${{ORDER[@]}}\""],
                           capture_output=True, text=True, check=True).stdout.split()
    five = [f"V5-{a}-s{s}" for a in ("M", "O1", "O2", "O3", "O4", "O4b", "Bonly") for s in range(5)]
    three = [f"V5-{a}-s{s}" for a in ("O5", "shared_read", "Mwide") for s in range(3)]
    assert sorted(order) == sorted(five + three) and len(order) == len(set(order)) == 44
    assert order[:10] == [f"V5-{a}-s{s}" for s in range(5) for a in ("O1", "O2")]  # n* inputs first
    # the n* whitelist reads exactly the O1/O2 runs of this pipeline, and every M variant is caught by its guard
    allowed = {rel.split("/")[0] for rel in _sample_size().ALLOWED}
    assert allowed == {r for r in order if r.startswith(("V5-O1-", "V5-O2-"))}
    assert [r for r in order if r.startswith("V5-M")] == [r for r in order if r.split("-")[1] in ("M", "Mwide")]
    assert "prereg" in SCRIPT.read_text() and "29c7aca16cfe583e7cc7c50812a692988f2a72a4286370e312fdd671730768c7" in SCRIPT.read_text()


def test_m_dev_evaluation_waits_for_n_star_and_tests_wait_for_unblinding(tmp_path):
    root = _root(tmp_path)
    calls = _bash(root, "evaluate_run V5-M-s0; evaluate_run V5-Mwide-s1; evaluate_run V5-O1-s0; evaluate_run V5-O4b-s2")
    assert calls == ["V5-M-s0 val", "V5-Mwide-s1 val", "V5-O1-s0 val", "V5-O1-s0 ooddev", "V5-O4b-s2 val", "V5-O4b-s2 ooddev"]
    log = root / "logs" / "mainline" / "v5"
    (log / "sample-size.json").write_text(json.dumps({"test_episodes": 180}))
    calls = _bash(root, "evaluate_run V5-M-s0")[-2:]
    assert calls == ["V5-M-s0 val", "V5-M-s0 ooddev"]
    # UNBLIND_TEST alone is not enough when the pre-registration on the workstation differs
    (log / "UNBLIND_TEST").write_text("lead\n")
    calls = _bash(root, "PREREG_SHA=0; evaluate_run V5-O2-s3")[-2:]
    assert calls == ["V5-O2-s3 val", "V5-O2-s3 ooddev"]
    calls = _bash(root, "evaluate_run V5-O2-s3")[-4:]
    assert calls == ["V5-O2-s3 val", "V5-O2-s3 ooddev", "V5-O2-s3 test-inrange", "V5-O2-s3 test-ood"]


def test_unblinding_waits_for_added_groups_when_n_star_asks_for_them(tmp_path):
    root = _root(tmp_path)
    log = root / "logs" / "mainline" / "v5"
    (log / "UNBLIND_TEST").write_text("lead\n")
    (log / "sample-size.json").write_text(json.dumps({"test_episodes": 210}))
    assert _bash(root, "evaluate_run V5-O3-s0") == ["V5-O3-s0 val", "V5-O3-s0 ooddev"]
    (log / "ADDED_GROUPS_DONE").write_text("")
    assert _bash(root, "evaluate_run V5-O3-s0")[-2:] == ["V5-O3-s0 test-inrange", "V5-O3-s0 test-ood"]
    for invalid in ("{", "{}", '{"test_episodes": 0}'):
        (log / "sample-size.json").write_text(invalid)
        assert _bash(root, "evaluate_run V5-O3-s0")[-2:] == ["V5-O3-s0 val", "V5-O3-s0 ooddev"]


def test_n_star_runs_only_once_all_ten_dev_evaluations_exist(tmp_path):
    root = _root(tmp_path)
    for a in ("O1", "O2"):
        for s in range(5):
            if (a, s) != ("O2", 4):
                (root / "runs" / "mainline" / f"V5-{a}-s{s}" / "eval-ooddev").mkdir(parents=True)
                (root / "runs" / "mainline" / f"V5-{a}-s{s}" / "eval-ooddev" / "summary.json").write_text("{}")
    out = subprocess.run(["bash", "-c", f"export P={root} V5_SOURCE_ONLY=1; source {SCRIPT}; "
                          "nstar_inputs_ready && echo ready || echo waiting"], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "waiting"
    d = root / "runs" / "mainline" / "V5-O2-s4" / "eval-ooddev"
    d.mkdir(parents=True)
    (d / "summary.json").write_text("{}")
    out = subprocess.run(["bash", "-c", f"export P={root} V5_SOURCE_ONLY=1; source {SCRIPT}; "
                          "nstar_inputs_ready && echo ready || echo waiting"], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "ready"


def test_o3_takes_at_most_one_slot_per_gpu(tmp_path):
    root = _root(tmp_path)
    out = subprocess.run(["bash", "-c", f"export P={root} V5_SOURCE_ONLY=1; source {SCRIPT}; "
                          "o3_on() { [[ $1 == cuda:1 ]] && echo 1 || echo 0; }; "
                          "for r in V5-O3-s1 V5-M-s0; do for d in cuda:0 cuda:1; do slot_ok $r $d && echo \"$r $d ok\" || echo \"$r $d no\"; done; done"],
                         capture_output=True, text=True, check=True).stdout.split("\n")[:-1]
    assert out == ["V5-O3-s1 cuda:0 ok", "V5-O3-s1 cuda:1 no", "V5-M-s0 cuda:0 ok", "V5-M-s0 cuda:1 ok"]
    # the launch pattern o3_on counts matches the job's command line: train --config C --data D --run R --device G
    text = SCRIPT.read_text()
    assert ".venv/bin/rch-pfn train --config $cfg --data $DM --run $run --device $dev" in text
    assert "dev=$(free_gpu $r)" in text


def test_a_hold_file_keeps_cuda0_free(tmp_path):
    root = _root(tmp_path)
    probe = (f"LOG={root}/logs/mainline/v5; pgrep() {{ return 1; }}; eval \"$(grep '^isaac_running()' {SCRIPT})\"; "
             "isaac_running && echo held || echo free")
    assert subprocess.run(["bash", "-c", probe], capture_output=True, text=True, check=True).stdout.split() == ["free"]
    (root / "logs" / "mainline" / "v5" / "HOLD_CUDA0").write_text("")
    assert subprocess.run(["bash", "-c", probe], capture_output=True, text=True, check=True).stdout.split() == ["held"]


def test_imports_yield_to_isaac():
    text = SCRIPT.read_text()
    assert "nice -n 19 .venv/bin/rch-pfn import-system-groups" in text and "--workers 4 " in text
    assert "--workers 8" not in text


def test_k_curve_evaluations_for_m_o4b_o4_and_o5_only(tmp_path):
    root = _root(tmp_path)
    out = subprocess.run(["bash", "-c", f"export P={root} V5_SOURCE_ONLY=1; source {SCRIPT}; "
                          "evaluate() { echo \"$1 $5 ${*:6}\"; }; "
                          "for r in V5-M-s0 V5-O4b-s1 V5-O4-s2 V5-O5-s2 V5-Mwide-s0 V5-O1-s0 V5-shared_read-s0; do evaluate_test $r; done"],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    k = [line for line in out if " test-ood-k " in line]
    assert [line.split()[0] for line in k] == ["V5-M-s0", "V5-O4b-s1", "V5-O4-s2", "V5-O5-s2"]
    for line in k:
        assert "--candidates 1,3,5,9,17,33 --candidate-seed 0,1,2,3,4" in line
        assert line.endswith("--k-mode forwards") == line.startswith("V5-O5-")
    assert len([line for line in out if line.split()[1] == "test-ood"]) == 7  # the primary test evaluation for all
    text = SCRIPT.read_text()
    assert '--groups $4 "${@:6}" --output $out' in text  # options before --output: the running-eval check still matches
    assert "test_done $r || all=0" in text
