"""v5 pilot check (scripts/p_layer_v3/v5_pilot_check.py): the analysis recovers a known reading model."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

PLV3 = Path(__file__).resolve().parents[1] / "scripts" / "p_layer_v3"


@pytest.fixture(scope="module")
def check():
    sys.path[:0] = [str(PLV3), str(PLV3.parent)]
    spec = importlib.util.spec_from_file_location("v5_pilot_check", PLV3 / "v5_pilot_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_v4(rng, n=40):
    """v4-like episodes: touch errors e ~ 0.2 mm, small slips, creep mostly along the tube axis."""
    cmds = [[0.8, 0], [-0.8, 0], [0, 0.8], [0, -0.8]]
    eps = []
    for i in range(n):
        off = {h: rng.uniform(-1, 1, 2) for h in "AB"}
        ts = [{"k": k, "hole": "AB"[k // 4], "cmd_mm": cmds[k % 4], "hole_offset_mm": off["AB"[k // 4]].tolist(),
               "r_mm": (np.asarray(cmds[k % 4]) - off["AB"[k // 4]] + rng.normal(0, 0.2, 2)).tolist()} for k in range(8)]
        eps.append({"episode": f"v4-fam-a-g{i:02d}-e01", "family": "a", "success": True, "inserted": True,
                    "held_slip_mm": 0.5, "insert_phase_slip_mm": 0.3, "in_hand_change_total_mm": 0.8,
                    "creep_xyz_mm": [0.3, 0.2, 0.7], "touches": ts})
    return {"episodes": eps}


def _pilot(check, seed=0, fault="none", noise=0.18):
    """A synthetic pilot built like the real one, its reference, expected manifest and full plan."""
    rng = np.random.default_rng(seed)
    v4 = _fake_v4(rng)["episodes"]
    errors = check.hand_errors([dict(t, episode=e["episode"]) for e in v4 for t in e["touches"]])
    mix = rng.normal(size=(2, 63))
    ref_eps = [(f"v4-fam-{f}-g{j:02d}-e01", "plan") for f in check.V4_CLEARANCE_MM for j in range(30)]
    ref = check.synthetic_layer(rng, check.V4_CLEARANCE_MM, ref_eps, 0.8, mix, v4, errors, noise,
                                {f: c + 0.73 for f, c in check.V4_CLEARANCE_MM.items()})
    reference = [dict(t, episode=e["episode"]) for e in ref["episodes"] for t in e["touches"]]
    clearance = check.PILOT_CLEARANCE_MM
    knee = {f: c + 0.73 for f, c in clearance.items()} if fault != "beta0" else dict.fromkeys(clearance, 1.05)
    eps = [(f"v5-fam-{f}-g{j:02d}-s01", role) for f in clearance for j, role in enumerate(("small", "large", "large"))]
    pilot = check.synthetic_layer(rng, clearance, eps, 1.2, mix, v4, errors, noise, knee,
                                  creep_scale=3.0 if fault == "creep" else 1.0)
    plan = [{"family": f, "radial_clearance_mm": c, "hole_offset_uv_mm": {h: rng.uniform(-1, 1, 2) for h in "AB"},
             "touch_uv_mm": None} for f, c in clearance.items() for _ in range(10)]
    expected = {e: check.family_of(e) for e, _ in eps}
    return pilot, clearance, reference, expected, plan


def test_clearance_from_manifest(check):
    eps = [{"family": "d", "radial_clearance_mm": 0.445}, {"family": "a", "radial_clearance_mm": 0.245}]
    assert check.parse_clearance("", eps) == {"d": 0.445, "a": 0.245}
    assert check.parse_clearance("", [{"family": "a"}]) == check.V4_CLEARANCE_MM
    assert check.parse_clearance("a=0.3,D=0.5") == {"a": 0.3, "d": 0.5}


def test_family_parsing(check):
    assert check.family_of("v4-fam-A-g01") == "a"
    assert check.family_of("v5-fam-D-g12") == "d"
    assert check.family_of("v3-g01") is None
    # The v5 manifests write family "fam-A": every key must still be the bare letter, or the
    # out-of-range 1b rule (e/f/g) and the C-D knee step silently never apply.
    ep = {"family": "fam-G", "system_group_id": "v5-fam-G-d01", "radial_clearance_mm": 0.82,
          "latent": {"hole_offset_uv_mm": {"A": [0, 0], "B": [0, 0]}}}
    assert check.manifest_family(ep) == "g" and check.plan_entry(ep, {})["family"] == "g"
    assert check.manifest_family({"system_group_id": "v5-fam-E-d01"}) == "e"
    assert set(check.OUT_OF_RANGE_FAMILIES) == {"e", "f", "g"}


def test_hinge_fit_recovers_knee(check):
    rng = np.random.default_rng(0)
    dist = rng.uniform(0, 2.5, 600)
    push = 1.0 * np.maximum(0, dist - 1.1) + rng.normal(0, 0.03, 600)
    fit = check.fit_hinge(dist, push)
    assert fit["knee_mm"] == pytest.approx(1.1, abs=0.05)
    assert fit["slope"] == pytest.approx(1.0, abs=0.08)
    assert fit["r2_hinge"] > fit["r2_line"] + 0.03


def test_good_pilot_passes_every_check(check):
    pilot, clearance, reference, expected, plan = _pilot(check)
    out = check.analyze(pilot, clearance, draws=40, reference=reference, expected=expected, plan=plan)
    assert out["criteria"]["passed"], out["criteria"]
    assert set(out["criteria"]["checks"]) == set(check.CHECKS)
    kv = out["knee_vs_clearance"]
    assert kv["beta"] == pytest.approx(1.0, abs=0.2) and kv["alpha_mm"] == pytest.approx(0.73, abs=0.15)
    assert "knee_step_d_minus_c_mm" in kv
    for hole in "AB":  # the transferred reading model recovers the 0.18 mm reading noise
        assert out["reading_noise"][hole]["transfer"]["recalibrated_radial_contact_mm"] < 0.25
    # Reviewer R-2: an out-of-range family at 0.35 fails unless plancheck relaxed e/f/g to 0.30;
    # a training family at 0.35 fails either way.
    out["extrapolated_contact"] = dict(out["extrapolated_contact"], g=0.35)
    assert check.verdict(out)["checks"]["1b extrapolated contact"] is False
    saved = check.CRITERIA["contact_rate_min_out_of_range"]
    try:
        check.CRITERIA["contact_rate_min_out_of_range"] = 0.30
        assert check.verdict(out)["checks"]["1b extrapolated contact"] is True
        out["extrapolated_contact"]["a"] = 0.35
        assert check.verdict(out)["checks"]["1b extrapolated contact"] is False
    finally:
        check.CRITERIA["contact_rate_min_out_of_range"] = saved


def test_missing_data_fails_instead_of_vanishing(check):
    """Reviewer D-1..D-3: a check without data is registered as None and the gate fails."""
    pilot, clearance, reference, expected, plan = _pilot(check, seed=1)
    pilot["episodes"][0]["creep_xyz_mm"] = None
    out = check.analyze(pilot, clearance, draws=20, reference=None, expected=expected, plan=plan)
    checks = out["criteria"]["checks"]
    assert checks["4c lateral creep"] is None and checks["2 reading noise"] is None and checks["1b extrapolated contact"] is None
    assert not out["criteria"]["passed"]
    dropped = {"episodes": pilot["episodes"][3:]}  # family a lost entirely
    out = check.analyze(dropped, clearance, draws=20, reference=reference, expected=expected, plan=plan)
    assert out["criteria"]["checks"]["0 coverage"] is False and not out["criteria"]["passed"]


def test_faults_are_caught(check):
    pilot, clearance, reference, expected, plan = _pilot(check, seed=2, fault="beta0")
    out = check.analyze(pilot, clearance, draws=40, reference=reference, expected=expected, plan=plan)
    assert out["criteria"]["checks"]["3a beta"] is False
    pilot, clearance, reference, expected, plan = _pilot(check, seed=3, fault="creep")
    out = check.analyze(pilot, clearance, draws=20, reference=reference, expected=expected, plan=plan)
    assert out["criteria"]["checks"]["4c lateral creep"] is False


def test_hand_errors_and_extrapolation(check):
    rng = np.random.default_rng(5)
    v4 = _fake_v4(rng)["episodes"]
    errors = check.hand_errors([dict(t, episode=e["episode"]) for e in v4 for t in e["touches"]])
    assert len(errors) == 40 and np.std(np.concatenate(list(errors.values()))) == pytest.approx(0.2, abs=0.03)
    plan = [{"family": "x", "radial_clearance_mm": 0.0, "hole_offset_uv_mm": {"A": [0, 0], "B": [0, 0]}, "touch_uv_mm": None}]
    near = check.extrapolate_contact(plan, {"alpha_mm": 0.6, "beta": 1.0}, errors, 50, rng)["x"]
    far = check.extrapolate_contact(plan, {"alpha_mm": 1.8, "beta": 1.0}, errors, 50, rng)["x"]
    assert near > 0.95 and far < 0.05  # 1.2 mm probes, knee 0.6 vs 1.8 mm


def test_simulation_runs(check):
    v4 = _fake_v4(np.random.default_rng(6))
    out = check.simulate(v4, runs=2, draws=10, faults=("none", "noise35"))
    assert set(out) == {"none", "noise35"} and 0.0 <= out["none"]["pass_rate"] <= 1.0


def test_slip_clusters(check):
    s = check.slip_clusters([0.3, 1.9, 2.5, 8.0, 15.0, None], 2.0, 8.0)
    assert (s["n"], s["small"], s["middle"], s["large"]) == (5, 2, 1, 2)


def _calibration(check, noise, seed=0, groups=12, per_group=4):
    """A full-layer-like batch of training-family episodes, several per system, plus the pilot."""
    rng = np.random.default_rng(seed)
    v4 = _fake_v4(rng)["episodes"]
    errors = check.hand_errors([dict(t, episode=e["episode"]) for e in v4 for t in e["touches"]])
    mix = rng.normal(size=(2, 63))
    clearance = check.PILOT_CLEARANCE_MM
    knee = {f: c + 0.73 for f, c in clearance.items()}
    pilot_ids = [(f"v5-fam-{f}-g{j:02d}-s01", r) for f in clearance for j, r in enumerate(("small", "large", "large"))]
    pilot = check.synthetic_layer(rng, clearance, pilot_ids, 1.2, mix, v4, errors, noise, knee)["episodes"]
    for e in pilot:  # as in the real pilot: one system per family, its 3 episodes
        e["system_id"] = f"v5-fam-{e['family']}-d01"
    full_ids = [(f"v5-fam-{'abcd'[g % 4]}-g{10 + g:02d}-s{i:02d}", "plan") for g in range(groups) for i in range(per_group)]
    full = check.synthetic_layer(rng, clearance, full_ids, 1.2, mix, v4, errors, noise, knee)["episodes"]
    for i, e in enumerate(full):
        e["system_id"] = e["episode"].rsplit("-", 1)[0]  # per_group episodes share one system
        e["finished_at"] = float(i)
        e["split"] = "train"
    return pilot, full


def test_selfnoise_recovers_the_reading_noise(check):
    """Reviewer N-1/N-2: nested lambda, folds by system; the gate separates 0.18 from 0.35."""
    pilot, full = _calibration(check, 0.18)
    out = check.selfnoise(pilot + check.select_calibration(full, set(check.SELFNOISE["training_families"]), 48))
    assert out["episodes"] == 69 and out["systems"] == 7 + 12
    for hole in "AB":
        assert out["holes"][hole]["radial_contact_mm"] == pytest.approx(0.18, abs=0.05)
        assert set(out["holes"][hole]["per_family_radial_contact_mm"]) == set("abcdefg")  # N-4
    assert out["passed"] is True
    # Layout train-A-E: F and G are the out-of-range families of N-4, E trains.
    assert check.SELFNOISE["out_of_range"] == check.SELFNOISE_OUT_OF_RANGE == ("f", "g") and "e" in check.SELFNOISE["training_families"]
    ood = max(out["holes"][h]["per_family_radial_contact_mm"][f]["value"] for h in "AB" for f in "fg")
    assert out["out_of_range_max_mm"] == pytest.approx(ood)
    assert out["c5_noise_mm"] == pytest.approx(max(out["pooled_max_mm"], ood))
    pilot, full = _calibration(check, 0.35, seed=1)
    assert check.selfnoise(pilot + check.select_calibration(full, {"a", "b", "c", "d"}, 48))["passed"] is False


def test_selfnoise_untested_when_small_and_selection_order(check):
    pilot, full = _calibration(check, 0.18)
    assert check.selfnoise(pilot)["passed"] is None  # 21 episodes: untested, not passed
    full[0]["family"] = "e"  # a non-training family is skipped
    full[1]["error"] = "crash"  # and an errored episode
    full[2]["finished_at"] = 1e9  # finished last
    full[3]["split"] = "validation"  # N-5: only the train split calibrates
    chosen = check.select_calibration(full, {"a", "b", "c", "d"}, 5)
    assert [e["episode"] for e in chosen] == [full[i]["episode"] for i in (4, 5, 6, 7, 8)]
    # One physical system, one name: the pilot's v5-fam-A-g01 is the full layer's v5-fam-A-g01.
    pilot_like = [{"system_id": "v5-fam-A-g01"}, {"system_id": "v5-fam-F-d01"}]
    assert check.check_system_names(pilot_like, [{"system_id": "v5-fam-a-g01"}]) == ["v5-fam-a-g01"]
    with pytest.raises(ValueError, match="naming"):
        check.check_system_names(pilot_like, [{"system_id": "pilot-A-1"}])
    with pytest.raises(ValueError, match="test/development"):
        check.select_calibration(full, {"a", "b", "c", "d"}, 5, {full[5]["system_id"]})
