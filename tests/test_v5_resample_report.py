"""Retry/resample report of a simulation layer (scripts/p_layer_v3/v5_resample_report.py; V5 revision 5)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "p_layer_v3"))

OK = {"held_relative_slip_m": 0.002, "strict_geometry": {"max_raw_excess_m": 0.0001}}
BAD = {"held_relative_slip_m": 0.2, "strict_geometry": {"max_raw_excess_m": 0.0}}  # slip 200 mm: gate fails


def _attempt(layer: Path, rel: str, phase: str | None, outcome: dict | None) -> None:
    ep = layer / rel / "episode"
    ep.mkdir(parents=True)
    if phase is not None:
        (ep / "physics-status.json").write_text(json.dumps({"phase": phase}))
    if outcome is not None:
        (ep / "outcome.json").write_text(json.dumps(outcome))


def _layer(tmp_path: Path, done: bool = True) -> tuple[Path, Path]:
    """c1 stalls once (starting) then succeeds; c2 fails three times during physics -> rs1 (ok) with its seed
    partner c3 (test-composition) -> rs1; c4 (test-composition) fails the physics gate -> rs1 (ok); c5 is clean."""
    man, layer = tmp_path / "groups", tmp_path / "layer"
    man.mkdir()
    eps = [("v5-fam-A-g01-e01", "v5-fam-A-g01", "train"), ("v5-fam-A-g01-e02", "v5-fam-A-g01", "train"),
           ("v5-fam-F-g02-e01", "v5-fam-F-g02", "test-composition"),
           ("v5-fam-F-g02-e02", "v5-fam-F-g02", "test-composition"), ("v5-fam-A-g03-e01", "v5-fam-A-g03", "validation")]
    (man / "episodes.json").write_text(json.dumps({"meta": {"protocol": "v5", "manifest": "main"}, "episodes": [
        {"episode_id": e, "system_group_id": g, "split": s} for e, g, s in eps]}))
    (man / "system_groups.json").write_text(json.dumps({"groups": [
        {"system_group_id": g, "system_family_id": g.rsplit("-", 1)[0].removeprefix("v5-")} for g in
        ("v5-fam-A-g01", "v5-fam-F-g02", "v5-fam-A-g03")]}))
    c1, c2, c3, c4, c5 = (e.lower() for e, _, _ in eps)
    _attempt(layer, f"failed/{c1}-try1", "starting", None)
    _attempt(layer, f"runs/{c1}", "done", OK)
    for rel in (f"failed/{c2}-try1", f"failed/{c2}-try2", f"runs/{c2}"):
        _attempt(layer, rel, "insert", None)
    _attempt(layer, f"runs/{c3}", "done", OK)
    _attempt(layer, f"runs/{c4}", "done", BAD)
    _attempt(layer, f"runs/{c5}", "done", OK)
    for c in (c2, c3, c4):
        _attempt(layer, f"runs/{c}-rs1", "done", OK)
    t = "2026-12-12T18:00:00+08:00"
    lines = [f"{t} driver start pid=1", f"{t} pass start pid=1 parallel=22",
             f"{t} start {c1}", f"{t} stall {c1} still starting after 300s, stopping it",
             f"{t} end {c1} exit=143 elapsed=306s outcome=no"]
    lines += [f"{t} start {c2}", f"{t} end {c2} exit=124 elapsed=3600s outcome=no"]
    for c in (c3, c4, c5):
        lines += [f"{t} start {c}", f"{t} end {c} exit=0 elapsed=880s outcome=yes"]
    lines += [f"{t} requeue {c1} as try1", f"{t} requeue {c2} as try1", f"{t} start {c1}",
              f"{t} end {c1} exit=0 elapsed=870s outcome=yes", f"{t} start {c2}",
              f"{t} end {c2} exit=124 elapsed=3600s outcome=no", f"{t} requeue {c2} as try2", f"{t} start {c2}",
              f"{t} end {c2} exit=124 elapsed=3600s outcome=no", f"{t} resample [...]"]
    for c in (c2, c3, c4):
        lines += [f"{t} start {c}-rs1", f"{t} end {c}-rs1 exit=0 elapsed=900s outcome=yes"]
    if done:
        lines.append(f"{t} driver done")
    (layer / "status.log").write_text("\n".join(lines) + "\n")
    (layer / "resamples.json").write_text(json.dumps([
        {"resample_id": f"{c2}-rs1", "original_case": c2, "role": "gate_failure",
         "original_physics_sanity": {"reason": "no outcome after retries"}},
        {"resample_id": f"{c3}-rs1", "original_case": c3, "role": f"pair_partner_of_{c2}", "original_physics_sanity": None},
        {"resample_id": f"{c4}-rs1", "original_case": c4, "role": "gate_failure",
         "original_physics_sanity": {"reason": "slip 200.0 mm, penetration 0.0 mm"}}]))
    return layer, man


@pytest.fixture
def mod():
    pytest.importorskip("torch")  # rch_pfn.data (physics_sanity) imports the dataset module
    import v5_resample_report
    return v5_resample_report


def test_stages_resamples_and_family_table(tmp_path, mod):
    layer, man = _layer(tmp_path)
    r = mod.report(layer, man)
    stages = {c: [a["stage"] for a in v["attempts"]] for c, v in r["cases"].items()}
    assert stages["v5-fam-a-g01-e01"] == ["starting", "ok"]
    assert stages["v5-fam-a-g01-e02"] == ["physics", "physics", "physics"]
    assert stages["v5-fam-f-g02-e02"] == ["gate"]
    assert stages["v5-fam-a-g03-e01"] == ["ok"] and stages["v5-fam-a-g01-e02-rs1"] == ["ok"]
    assert r["cases"]["v5-fam-a-g01-e01"]["attempts"][0]["stall"] is True
    reasons = {x["original_case"]: (x["reason"], x["family"], x["split"], x["rs1_result"]) for x in r["resamples"]}
    assert reasons == {"v5-fam-a-g01-e02": ("retries exhausted", "fam-A", "train", "ok"),
                       "v5-fam-f-g02-e01": ("seed partner of v5-fam-a-g01-e02", "fam-F", "test-composition", "ok"),
                       "v5-fam-f-g02-e02": ("physics gate", "fam-F", "test-composition", "ok")}
    t = r["by_family_split"]
    assert t["fam-A"]["train"] == {"episodes": 2, "retried": 2, "resampled_self": 1, "resampled_partner": 0}
    assert t["fam-F"]["test-composition"] == {"episodes": 2, "retried": 0, "resampled_self": 1, "resampled_partner": 1}
    assert t["fam-A"]["validation"] == {"episodes": 1, "retried": 0, "resampled_self": 0, "resampled_partner": 0}


def test_physics_related_table_and_sensitivity_list(tmp_path, mod):
    layer, man = _layer(tmp_path)
    r = mod.report(layer, man)
    related = {x["case"]: x["partner_only"] for x in r["physics_related"]}
    # the starting-stage stall (c1) is only counted; physics (c2), gate (c4) and c2's seed partner (c3) are listed
    assert related == {"v5-fam-a-g01-e02": False, "v5-fam-f-g02-e01": True, "v5-fam-f-g02-e02": False}
    assert r["sensitivity_drop_test_cases"] == ["v5-fam-f-g02-e01", "v5-fam-f-g02-e02"]
    assert r["stage_counts"] == {"ok": 6, "gate": 1, "starting": 1, "physics": 3, "running": 0}
    assert r["warnings"] == []
    assert "物理开始后失败" in mod.markdown(r)


def test_refuses_a_running_layer_and_previews_with_allow_running(tmp_path, mod):
    layer, man = _layer(tmp_path, done=False)
    with open(layer / "status.log", "a") as handle:
        handle.write("2026-12-12T19:00:00+08:00 start v5-fam-a-g03-e01-rs9\n")  # unrelated; layer not done
    with pytest.raises(SystemExit, match="driver done"):
        mod.report(layer, man)
    r = mod.report(layer, man, allow_running=True)
    assert r["driver_done"] is False and r["stage_counts"]["physics"] == 3


def test_missing_status_file_counts_as_starting_and_misalignment_is_warned(tmp_path, mod):
    layer, man = _layer(tmp_path)
    c5 = "v5-fam-a-g03-e01"
    _attempt(layer, f"failed/{c5}-try1", None, None)  # died before physics-status.json; no start line logged
    r = mod.report(layer, man)
    assert [a["stage"] for a in r["cases"][c5]["attempts"]] == ["starting", "ok"]
    assert r["warnings"] == [{"case": c5, "dirs": 2, "logged_starts": 1}]


def test_preview_counts_a_case_waiting_for_the_startup_lock_as_running(tmp_path, mod):
    """The driver makes runs/<case> before it takes the Kit startup lock and logs "start": in a preview that
    case is running, not a starting-stage failure (seen on the live v5 main layer, 12-12 18:5x)."""
    layer, man = _layer(tmp_path, done=False)
    c6 = "v5-fam-a-g03-e01"
    (layer / "runs" / c6 / "episode" / "outcome.json").unlink()
    (layer / "runs" / c6 / "episode" / "physics-status.json").unlink()
    log = (layer / "status.log").read_text().replace(f" start {c6}\n", " start other\n")
    (layer / "status.log").write_text(log.replace(f" end {c6} exit=0", " end other exit=0"))
    r = mod.report(layer, man, allow_running=True)
    assert [a["stage"] for a in r["cases"][c6]["attempts"]] == ["running"] and r["warnings"] == []
