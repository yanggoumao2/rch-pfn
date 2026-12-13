"""Tests for scripts/p_layer_v3/v5_unblind_check.py (V5 revision 10 section 6; design2 2026-12-13).

Every check runs on a temporary fake workstation tree: nothing reads real runs, nothing evaluates, nothing
creates UNBLIND_TEST. Place: tests/test_v5_unblind_check.py.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_CANDIDATES = [HERE / "v5_unblind_check.py", HERE.parent / "scripts" / "p_layer_v3" / "v5_unblind_check.py"]
_spec = importlib.util.spec_from_file_location("v5_unblind_check", next(p for p in _CANDIDATES if p.is_file()))
uc = importlib.util.module_from_spec(_spec)
sys.modules["v5_unblind_check"] = uc
_spec.loader.exec_module(uc)


def _pinned(root: Path, monkeypatch) -> None:
    """Write placeholder documents and pin their sha256 in the module (the real ones are on the workstation)."""
    pins = {}
    for rel in uc.SHA:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"placeholder {rel}\n", encoding="utf-8")
        pins[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    monkeypatch.setattr(uc, "SHA", pins)


def _train(root: Path, run: str, exit_line: str = "train exit=0") -> None:
    d = root / uc.RUNS / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "best.pt").write_bytes(b"x")
    (d / "summary.json").write_text("{}")
    log = root / uc.LOG / f"{run}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f"train start\n{exit_line} now\ndone\n")


@pytest.fixture
def ready(tmp_path, monkeypatch):
    """A tree where every condition holds: 23 runs trained, 21 listed, n* present, whitelist and shas right."""
    _pinned(tmp_path, monkeypatch)
    w = tmp_path / uc.WHITELIST_FILE
    w.parent.mkdir(parents=True, exist_ok=True)
    w.write_text(uc.whitelist_text(), encoding="utf-8")
    for r in uc.WHITELIST:
        _train(tmp_path, r)
    (tmp_path / uc.LOG / "REGISTERED_MISSING").write_text(
        "".join(f"{r} not trained in V5 (revision 10 section 1.2)\n" for r in uc.NOT_TRAINED))
    (tmp_path / uc.LOG / "sample-size.json").write_text("{}")
    return tmp_path


def _has(problems, text):
    return any(text in p for p in problems)


def test_frozen_lists():
    assert len(uc.WHITELIST) == 23 and len(uc.NOT_TRAINED) == 21
    assert sum(r.startswith("V5-O5-") for r in uc.WHITELIST) == 3
    assert {r.rsplit("-", 1)[0] for r in uc.WHITELIST} == {"V5-O1", "V5-O2", "V5-O3", "V5-Bonly", "V5-O5"}
    assert uc.SHA["reports/mainline/V5/预注册.md"].startswith("29c7aca1")
    assert uc.SHA["reports/mainline/V5/修订10-追加1-1b降为只报告.md"].startswith("94b12773")
    assert uc.SHA["reports/mainline/V5/修订10-追加2-O1矩与查询时刻.md"].startswith("c3b45f91")
    assert uc.SHA["reports/mainline/V5/bhat/geometry-bias-prediction.json"].startswith("3f6d3d88")
    assert uc.SHA["scripts/newM/geometry_bias.py"].startswith("0bfef989")
    assert uc.SHA["scripts/newM/geometry_bias_v1b.py"].startswith("e7e20fe3")
    assert uc.SHA["scripts/newM/physics_forward.py"].startswith("16b730af")
    assert uc.SHA["logs/team-20261212/design/rev10/friction-strata.json"].startswith("344d5bb1")
    assert uc.SHA["reports/mainline/V5/bhat/有效间隙敏感度.md"].startswith("1d8d2cd4")
    assert uc.SHA["reports/mainline/V5/bhat/sensitivity/bhat-eff-rest0.15.json"].startswith("bdbcd945")
    assert uc.SHA["scripts/newM/bhat_eff_sens.py"].startswith("c61475ed")


def test_shipped_whitelist_file_is_the_frozen_list():
    f = HERE / "test_whitelist.txt"
    if not f.is_file():
        f = HERE.parent / uc.WHITELIST_FILE
    assert f.read_text(encoding="utf-8") == uc.whitelist_text()


def test_all_conditions_hold(ready):
    assert uc.check(ready) == []


# --- whitelist guard of mainline_eval.py ---

@pytest.mark.parametrize("split", ["test_system", "test_composition", "test-system", "test-composition"])
def test_whitelisted_run_may_be_scored(ready, split):
    uc.require_whitelisted(ready / uc.RUNS / "V5-O1-s0" / "best.pt", split, root=ready)


@pytest.mark.parametrize("run", ["V5-M-s0", "V5-O4-s1", "V5-O4b-s0", "V5-Mwide-s0", "V5-shared_read-s2",
                                 "V5-O5-s3", "V5-O1-s5", "V5-o1-s0", "V5-O1-s0-copy"])
@pytest.mark.parametrize("split", ["test_system", "test_composition"])
def test_run_outside_whitelist_is_refused(ready, run, split):
    """The deliberate intruder: a run not on the list is refused on both test splits."""
    _train(ready, run)
    with pytest.raises(SystemExit, match="not in the revision-10 whitelist"):
        uc.require_whitelisted(ready / uc.RUNS / run / "best.pt", split, root=ready)


@pytest.mark.parametrize("split", ["val", "test_composition_dev", "ooddev"])
def test_non_test_splits_unaffected(ready, split):
    uc.require_whitelisted(ready / uc.RUNS / "V5-M-s0" / "best.pt", split, root=ready)


def test_symlinked_run_refused(ready):
    """A whitelisted name that is a symlink (e.g. pointing at another run) is refused."""
    _train(ready, "V5-M-s0")
    alias = ready / "elsewhere" / "V5-O2-s4"
    alias.parent.mkdir()
    alias.symlink_to(ready / uc.RUNS / "V5-M-s0")
    with pytest.raises(SystemExit, match="symlink"):
        uc.require_whitelisted(alias / "best.pt", "test_system", root=ready)


def test_tampered_whitelist_file_refuses_everything(ready):
    f = ready / uc.WHITELIST_FILE
    f.write_text(uc.whitelist_text() + "V5-M-s0\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="differs"):
        uc.require_whitelisted(ready / uc.RUNS / "V5-O1-s0" / "best.pt", "test_system", root=ready)
    assert _has(uc.check(ready), "differs from the frozen")


def test_missing_whitelist_file(ready):
    (ready / uc.WHITELIST_FILE).unlink()
    assert _has(uc.check(ready), "test_whitelist.txt missing")


# --- unblinding check, one test per missing condition ---

def test_o1_needs_four_trained_seeds(ready):
    import shutil
    for s in (3, 4):
        shutil.rmtree(ready / uc.RUNS / f"V5-O1-s{s}")
    assert _has(uc.check(ready), "O1 has 3 trained seeds")


def test_o1_missing_seed_cannot_be_excused(ready):
    import shutil
    for s in (2, 3):
        shutil.rmtree(ready / uc.RUNS / f"V5-O1-s{s}")
    with (ready / uc.LOG / "REGISTERED_MISSING").open("a") as f:
        f.write("V5-O1-s2 training failed\nV5-O1-s3 training failed\n")
    assert _has(uc.check(ready), "O1 has 3 trained seeds")


def test_o1_four_seeds_enough(ready):
    import shutil
    shutil.rmtree(ready / uc.RUNS / "V5-O1-s4")
    assert uc.check(ready) == []


def test_other_run_missing_without_registration(ready):
    (ready / uc.RUNS / "V5-O3-s2" / "best.pt").unlink()
    assert _has(uc.check(ready), "V5-O3-s2 neither trained")


def test_other_run_missing_with_reason_ok(ready):
    (ready / uc.RUNS / "V5-O3-s2" / "best.pt").unlink()
    with (ready / uc.LOG / "REGISTERED_MISSING").open("a") as f:
        f.write("V5-O3-s2 training diverged at step 4200 (log)\n")
    assert uc.check(ready) == []


def test_registration_without_reason_rejected(ready):
    (ready / uc.RUNS / "V5-O5-s1" / "summary.json").unlink()
    with (ready / uc.LOG / "REGISTERED_MISSING").open("a") as f:
        f.write("V5-O5-s1\n")
    p = uc.check(ready)
    assert _has(p, "V5-O5-s1 has no reason") and _has(p, "V5-O5-s1 neither trained")


def test_unclean_training_exit_is_not_trained(ready):
    _train(ready, "V5-Bonly-s0", exit_line="train exit=1")
    assert _has(uc.check(ready), "V5-Bonly-s0 neither trained")


def test_symlinked_run_dir_is_not_trained(ready):
    import shutil
    real = ready / "elsewhere-O2-s0"
    shutil.move(ready / uc.RUNS / "V5-O2-s0", real)
    (ready / uc.RUNS / "V5-O2-s0").symlink_to(real)
    assert _has(uc.check(ready), "V5-O2-s0 neither trained")


def test_not_trained_runs_must_be_registered(ready):
    lines = (ready / uc.LOG / "REGISTERED_MISSING").read_text().splitlines()
    (ready / uc.LOG / "REGISTERED_MISSING").write_text("\n".join(l for l in lines if not l.startswith("V5-M-s0")) + "\n")
    assert _has(uc.check(ready), "V5-M-s0 (not trained in V5) is not listed")


def test_no_registered_missing_file(ready):
    (ready / uc.LOG / "REGISTERED_MISSING").unlink()
    assert len([p for p in uc.check(ready) if "not trained in V5" in p]) == 21


def test_unknown_run_in_registered_missing(ready):
    with (ready / uc.LOG / "REGISTERED_MISSING").open("a") as f:
        f.write("V5-X9-s0 typo\n")
    assert _has(uc.check(ready), "unknown run 'V5-X9-s0'")


def test_sample_size_must_exist_and_is_not_read(ready, monkeypatch):
    (ready / uc.LOG / "sample-size.json").write_text("not json at all")  # never parsed
    assert uc.check(ready) == []
    (ready / uc.LOG / "sample-size.json").unlink()
    assert _has(uc.check(ready), "sample-size.json")


@pytest.mark.parametrize("rel", list(uc.SHA))
def test_each_registered_sha(ready, rel):
    (ready / rel).write_text("edited\n", encoding="utf-8")
    assert _has(uc.check(ready), rel)


@pytest.mark.parametrize("rel", list(uc.SHA))
def test_each_registered_file_missing(ready, rel):
    (ready / rel).unlink()
    assert _has(uc.check(ready), f"{rel} sha256 missing")


def test_check_never_creates_unblind_flag(ready):
    uc.check(ready)
    assert not (ready / uc.LOG / "UNBLIND_TEST").exists()


def test_cli_exit_codes(ready, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(ready)])
    uc.main()
    (ready / uc.LOG / "sample-size.json").unlink()
    with pytest.raises(SystemExit) as e:
        uc.main()
    assert e.value.code == 3 and "NOT UNBLINDED" in capsys.readouterr().out


def test_pending_sha_fails_closed(ready, monkeypatch):
    """A registered file whose sha is not filled in blocks unblinding even when the file exists."""
    rel = "reports/mainline/V5/bhat/geometry-bias-prediction.json"
    monkeypatch.setitem(uc.SHA, rel, uc.PENDING)
    assert _has(uc.check(ready), f"{rel} sha256 not registered yet")


def test_shipped_table_has_no_pending_entry():
    """After main edf87a2 every registered file has a real sha256 (64 hex digits)."""
    assert all(len(w) == 64 and int(w, 16) >= 0 for w in uc.SHA.values())
