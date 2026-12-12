"""Unblinding gate of closed-loop planning on V5 test episodes (scripts/p_layer_v3/v5_unblind_gate.py)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "p_layer_v3"))
import v5_unblind_gate as gate  # noqa: E402


def _manifest(kind: str, letter: str, split: str = "test-composition", protocol: str | None = "v5") -> dict:
    groups = [f"v5-fam-E-{letter}{i:02d}" for i in (1, 2)]  # real ids: v5-<family>-gNN / -dNN, family fam-E
    meta = {"manifest": kind} if protocol is None else {"protocol": protocol, "manifest": kind}
    return {"meta": meta, "episodes": [{"episode_id": f"{g}-e00", "system_group_id": g, "split": split,
                                        "layer": 0} for g in groups]}


MAIN, DEV = _manifest("main", "g"), _manifest("out_of_range_dev", "d")


def _repo(tmp_path: Path, unblind: bool, prereg: bytes | None) -> Path:
    if unblind:
        (tmp_path / gate.UNBLIND).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / gate.UNBLIND).write_text("")
    if prereg is not None:
        (tmp_path / gate.PREREG).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / gate.PREREG).write_bytes(prereg)
    return tmp_path


REAL_PREREG = (REPO_ROOT / gate.PREREG).read_bytes()


@pytest.mark.parametrize("unblind, prereg", [(False, None), (False, REAL_PREREG), (True, None),
                                             (True, REAL_PREREG + b"\n")])
def test_main_test_split_refused_without_switch_or_registered_sha(tmp_path, unblind, prereg):
    root = _repo(tmp_path, unblind, prereg)
    with pytest.raises(SystemExit, match="refusing"):
        gate.require_unblinded(MAIN, ["test-composition"], root)
    with pytest.raises(SystemExit, match="refusing"):
        gate.require_unblinded(_manifest("main", "g", "test-system"), ["test-system"], root)


def test_main_test_split_allowed_after_unblinding(tmp_path):
    gate.require_unblinded(MAIN, ["test-composition"], _repo(tmp_path, True, REAL_PREREG))


def test_dev_manifest_and_unblinded_splits_are_not_gated(tmp_path):
    root = _repo(tmp_path, False, None)
    gate.require_unblinded(DEV, ["test-composition"], root)  # the dev layer's own test-composition episodes
    gate.require_unblinded(_manifest("main", "g", "validation"), ["validation", "test-composition"], root)
    gate.require_unblinded(MAIN, ["validation"], root)  # no test split selected
    v4 = {"episodes": [{"episode_id": "G03-e00", "system_group_id": "G03", "split": "test-composition"}]}
    gate.require_unblinded(v4, ["test-composition"], root)  # earlier protocols


def test_fails_closed_on_mislabelled_or_meta_less_manifests(tmp_path):
    root = _repo(tmp_path, False, None)
    mixed = {"meta": DEV["meta"], "episodes": DEV["episodes"] + MAIN["episodes"]}  # dev label, main groups
    no_meta = {"episodes": MAIN["episodes"]}  # v5 group ids without meta
    no_protocol = _manifest("main", "g", protocol=None)
    for manifest in (mixed, no_meta, no_protocol):
        with pytest.raises(SystemExit, match="refusing"):
            gate.require_unblinded(manifest, ["test-composition"], root)


def test_dev_group_pattern_matches_real_ids():
    assert all(gate._DEV_GROUP.match(g) for g in ("v5-fam-A-d01", "v5-fam-F-d01", "v5-fam-G-d12"))
    assert not any(gate._DEV_GROUP.match(g) for g in ("v5-fam-A-g01", "v5-fam-A-d01x", "v4-fam-A-d01", "v5-E-d03", "G03"))


REAL_MAIN = REPO_ROOT / "data" / "system-groups-v5ae-20261213"
REAL_DEV = REPO_ROOT / "data" / "system-groups-v5aedev-20261213"


@pytest.mark.skipif(not (REAL_MAIN / "episodes.json").is_file() or not (REAL_DEV / "episodes.json").is_file(),
                    reason="the real v5ae manifests exist only on the HP workstation")
def test_real_v5ae_manifests():
    """Regression on the generated manifests (lead 2026-12-12: a dev-id pattern without "fam-" blocked the dev set)."""
    main = json.loads((REAL_MAIN / "episodes.json").read_text())
    dev = json.loads((REAL_DEV / "episodes.json").read_text())
    assert dev["meta"]["manifest"] == "out_of_range_dev" and main["meta"]["manifest"] == "main"
    assert not gate.needs_unblinding(dev, ["test-composition"])
    assert gate.needs_unblinding(main, ["test-composition"])
    assert gate.needs_unblinding(main, ["test-system"])
    assert not gate.needs_unblinding(main, ["train"])
    assert not gate.needs_unblinding(main, ["train", "validation"])


def test_registered_sha_is_the_pipeline_and_report_sha():
    pipeline = (REPO_ROOT / "scripts" / "mainline_v5.sh").read_text()
    assert re.search(r"PREREG_SHA=(\w+)", pipeline).group(1) == gate.PREREG_SHA
    assert gate.REPO_ROOT == REPO_ROOT  # the gate reads this repository's switch and report


def _groups_dir(tmp_path: Path, manifest: dict) -> Path:
    d = tmp_path / manifest["meta"]["manifest"]
    d.mkdir()
    (d / "episodes.json").write_text(json.dumps(manifest))
    (d / "system_groups.json").write_text(json.dumps({"groups": [
        {"system_group_id": e["system_group_id"], "prepared_stage": "x"} for e in manifest["episodes"]]}))
    return d


def test_plan_insert_refuses_main_and_plans_dev_without_switch(tmp_path, monkeypatch):
    """The real planner entry: main test episodes stop before anything is read or written; the dev
    manifest plans as before (no runs here, so 0 episodes)."""
    pytest.importorskip("torch")  # plan_insert imports the model reader
    import plan_insert

    monkeypatch.setattr(gate, "REPO_ROOT", _repo(tmp_path / "repo", False, None))
    runs = tmp_path / "runs"
    runs.mkdir()
    for manifest, refused in ((MAIN, True), (DEV, False)):
        layer = tmp_path / f"layer-{manifest['meta']['manifest']}"
        argv = ["plan_insert.py", "--groups", str(_groups_dir(tmp_path, manifest)), "--runs", str(runs),
                "--layer", str(layer), "--splits", "test-composition", "--baselines", "oracle_hole"]
        monkeypatch.setattr(sys, "argv", argv)
        if refused:
            with pytest.raises(SystemExit, match="refusing"):
                plan_insert.main()
            assert not layer.exists()
        else:
            plan_insert.main()
            assert json.loads((layer / "plan.json").read_text())["episodes"] == []


def test_plan_label_check_refuses_main_before_reading_data(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import plan_label_check

    monkeypatch.setattr(gate, "REPO_ROOT", _repo(tmp_path / "repo", False, None))
    argv = ["plan_label_check.py", "plan", "--groups", str(_groups_dir(tmp_path, MAIN)), "--runs",
            str(tmp_path / "runs"), "--layer", str(tmp_path / "layer"), "--data", str(tmp_path / "no-data"),
            "--config", str(REPO_ROOT / "configs" / "labutopia" / "v5" / "import.yaml")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="refusing"):
        plan_label_check.main()
