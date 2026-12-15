from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "c2pilot"))
import pilot


def _measurements(signal=True):
    rows = pilot.design()
    for row in rows:
        g, p = row["group"], row["pair"]
        target = [float(g), float(g * g)]
        row.update(early=[0.0, 0.0], transfer=target if signal else [0.0, 0.0],
                   target_mm=target, drift_mm=[0.2 if row["band"] == "heavy" else 0.0, 0.0],
                   commands_sha256=f"commands-{g}-{p}")
    return rows


def test_design_is_reproducible_balanced_and_paired_without_overlap():
    rows = pilot.design()
    assert rows == pilot.design() and len(rows) == 48
    assert {(r["group"], r["pair"], r["band"]) for r in rows} == {
        (g, p, b) for g in range(1, 13) for p in (1, 2) for b in ("light", "heavy")
    }
    assert len({r["case"]["case_id"] for r in rows}) == 48
    pair_seeds = set()
    for g in range(1, 13):
        masses = {}
        for p in (1, 2):
            pair = [r for r in rows if (r["group"], r["pair"]) == (g, p)]
            assert {r["band"] for r in pair} == {"light", "heavy"}
            cases = {r["band"]: r["case"] for r in pair}
            for case in cases.values():
                assert {"case_id", "tube_mass_kg", "initial_pose_seed"} <= case.keys()
            assert cases["light"]["initial_pose_seed"] == cases["heavy"]["initial_pose_seed"]
            same = lambda c: {k: v for k, v in c.items() if k not in {"tube_mass_kg", "case_id"}}
            assert same(cases["light"]) == same(cases["heavy"])
            pair_seeds.add(cases["light"]["initial_pose_seed"])
            masses[p] = {b: cases[b]["tube_mass_kg"] for b in cases}
        assert masses[1]["light"] == masses[2]["light"]
        assert masses[1]["heavy"] == masses[2]["heavy"]
        assert 0.044 <= masses[1]["light"] < 0.055 <= masses[1]["heavy"] <= 0.066
    assert len(pair_seeds) == 24


def test_score_rejects_incomplete_tampered_or_unpaired_inputs():
    rows = _measurements()
    with pytest.raises(ValueError):
        pilot.score(rows[:-1])
    tampered = copy.deepcopy(rows)
    tampered[0]["case"]["tube_mass_kg"] += 0.001
    with pytest.raises(ValueError):
        pilot.score(tampered)
    rows[1]["commands_sha256"] = "different-command"
    with pytest.raises(ValueError):
        pilot.score(rows)


@pytest.mark.parametrize("field", ["early", "transfer", "target_mm", "drift_mm"])
def test_score_rejects_nonfinite_features(field):
    rows = _measurements()
    rows[0][field][0] = float("nan")
    with pytest.raises(ValueError):
        pilot.score(rows)


def test_synthetic_signal_passes_and_no_signal_fails():
    good = pilot.score(_measurements(signal=True))
    assert good["passed"] and good["drift_mm"] == pytest.approx(0.2)
    assert good["gain"] >= 0.10 and good["late_mm"] < good["early_mm"]
    bad = pilot.score(_measurements(signal=False))
    assert not bad["passed"] and bad["gain"] < 0.10


def test_group_loo_does_not_leak_heldout_group_identity():
    group = np.repeat(np.arange(5), 3)
    target = np.column_stack((group, group**2)).astype(float)
    one_hot = np.eye(5)[group]
    expected = np.array([
        np.linalg.norm(target[i] - target[group != g].mean(axis=0))
        for i, g in enumerate(group)
    ])
    assert pilot.loo(one_hot, target, group) == pytest.approx(expected)


def test_extract_separates_cutoffs_commands_and_labels(tmp_path, monkeypatch):
    import extract

    holes = list("AAAABBBB")
    schedule = []
    for i, hole in enumerate(holes):
        for phase, start, end in (("probe_descend", 0, .2), ("probe_dwell", .2, .4), ("probe_retreat", .4, 1)):
            schedule.append(dict(phase=phase, start_s=i+start, end_s=i+end, touch=i, hole=hole))
    for i, (phase, hole) in enumerate([("transfer", "B"), ("transfer", "C"), ("approach", "C")]):
        schedule.append(dict(phase=phase, start_s=8+i, end_s=9+i, hole=hole))
    sample = dict(hand_position_world_m=[0]*3, hand_orientation_wxyz=[1, 0, 0, 0],
                  tube_position_world_m=[0, 0, .126], tube_orientation_wxyz=[1, 0, 0, 0],
                  liner_contact_oracle={"per_liner": {"C": [0, 0.]}})
    pose = [dict(sample, time_s=i/480) for i in range(11*480+1)]
    pose[-2]["tube_position_world_m"] = [.001, 0, .126]
    pose[-1] = {"time_s": 11}
    contacts = {s: dict(force_world_n=[0]*3) for s in ("left", "right")}
    frames = [dict(time=i/120, applied_targets=[0]*9, joint_positions=[0]*9,
                   grasp_contacts=contacts) for i in range(11*120)] + [{"time": 11}]
    c = dict(actual_mouth_world_m=[.002, .003, 0], u_world=[1, 0, 0], v_world=[0, 1, 0])
    motion = dict(probe=dict(touch_hole=holes, touches_uv_m=[[0, 0]]*8, schedule=schedule, insert_start_s=11),
                  frames=frames, actual_pose_samples_480hz=pose, perturbation={"rotor": {"holes": {"C": c}}})
    (tmp_path / "motion.json").touch()
    monkeypatch.setattr(extract.json, "loads", lambda _: motion)
    r = extract.extract(tmp_path)
    assert len(r["early"]) == 264 and len(r["transfer"]) == 99
    assert r["drift_mm"] == pytest.approx([1, 0])
    assert r["target_mm"] == pytest.approx([1, 3])
    frames[955]["joint_positions"][0] = 1  # t=7.958 after t_d, before transfer
    assert extract.extract(tmp_path) == r
    frames[-2]["joint_positions"][1] = 1
    later = extract.extract(tmp_path)
    assert r["early"] == later["early"] and r["transfer"] != later["transfer"]
    assert r["commands_sha256"] == later["commands_sha256"]
    frames[-2]["applied_targets"][1] = 1
    assert r["commands_sha256"] != extract.extract(tmp_path)["commands_sha256"]
    pose[-2]["liner_contact_oracle"] = {"per_liner": {"C": [1, .01]}}
    with pytest.raises(ValueError, match="C liner contact"):
        extract.extract(tmp_path)
