"""Geometry-predicted bias b_hat, added-groups version (scripts/newM/geometry_bias_v1b.py) on a synthetic rotor and readings.
Replaces method2's tests (f9806f69): the wrong test "bias vanishes when readings ignore the gap" (it zeroed the
columns that also carry the hole position, so hole C could not be estimated at all) is rewritten to keep the
position dependence and remove only the clearance dependence."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "newM" / "geometry_bias_v1b.py"   # repo layout
CMD4 = [[1.2, 0.0], [-1.2, 0.0], [0.0, 1.2], [0.0, -1.2]]
POS = {"A": np.array([30.0, 0.0]), "B": np.array([-15.0, 26.0]), "C": np.array([-15.0, -26.0])}
FAMS = {"A": 0.245, "B": 0.32, "C": 0.395, "D": 0.47, "E": 0.57, "F": 0.72, "G": 0.82}


@pytest.fixture(scope="module")
def gb():
    spec = importlib.util.spec_from_file_location("geometry_bias_v1b", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _offsets(rng):
    shift, turn = rng.normal(0, 0.3, 2), rng.normal(0, 0.8)
    t = np.deg2rad(turn)
    rot = np.array([[np.cos(t) - 1, -np.sin(t)], [np.sin(t), np.cos(t) - 1]])
    return {k: (shift + rot @ p).tolist() for k, p in POS.items()}, turn


def _world(gb, seed=0):
    """v5ae-like layout: A-E train 12 + validation 2 + test-system 3 per family; F, G test-composition 12.
    Training readings = W @ features(r, physical gap) + noise."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 1, (12, 90))
    manifest, touches = [], []
    for f, g in FAMS.items():
        splits = ["train"] * 12 + ["validation"] * 2 + ["test-system"] * 3 if f in "ABCDE" else ["test-composition"] * 12
        for i, split in enumerate(splits):
            off, turn = _offsets(rng)
            eid = f"v5-fam-{f}-g01-e{i:02d}"
            manifest.append({"episode_id": eid, "system_group_id": f"v5-fam-{f}-g{1 + (split != 'train'):02d}",
                             "split": split, "family": f"fam-{f}", "radial_clearance_mm": g, "touch_uv_mm": CMD4,
                             "latent": {"hole_offset_uv_mm": off, "rotor_turn_deg": turn}})
            if split != "train":
                continue
            h = np.array([0.2, 0.7]) + rng.normal(0, 0.3, 2)
            ts = []
            for hole in ("A", "B"):
                for c in CMD4:
                    r = np.array(c) + h + rng.normal(0, 0.2, 2) - np.array(off[hole])
                    x = gb.pf.features(r[None], g + 0.145, np.array(c)[None], np.array([("A", "B").index(hole)]),
                                       face_width=True)[0]
                    v = x @ W + rng.normal(0, 0.05, 90)
                    ts.append({"hole": hole, "cmd_mm": c, "r_mm": r.tolist(), "residual_mrad": v[:63].tolist(),
                               "grip_n": v[63:].tolist()})
            touches.append({"episode": eid.lower(), "touches": ts})
    return manifest, {"layer": "/x/p-layer-v5main", "missing": ["v5-fam-a-g01-e99"], "episodes": touches}


@pytest.fixture(scope="module")
def world(gb):
    return _world(gb)


def _files(tmp_path, world):
    manifest, data = world
    mdir = tmp_path / "system-groups-v5ae"
    mdir.mkdir(exist_ok=True)
    (mdir / "episodes.json").write_text(json.dumps({"episodes": manifest}))
    t = tmp_path / "touches.json"
    t.write_text(json.dumps(data))
    g = tmp_path / "grid-axes-train.json"
    g.write_text(json.dumps({"median_centred_reference": {"u_mm": {"median": 0.21}, "v_mm": {"median": 0.67}}}))
    return t, mdir, g


@pytest.fixture(scope="module")
def fitted(gb, world, tmp_path_factory):
    manifest, data = world
    p = tmp_path_factory.mktemp("w") / "touches.json"
    p.write_text(json.dumps(data))
    train = gb.load_train(p, manifest)
    fw, rotor = gb.fit_forward(train), gb.fit_rotor(train)
    g_bar = float(np.mean([e["gap"] for e in train]))
    h = np.median(np.stack([gb.h_bar(e) for e in train]), 0)
    test = gb.select_test(manifest)
    return train, fw, rotor, g_bar, h, test, gb.predict(fw, rotor, test, h, g_bar)


def test_rotor_map_and_h_median(fitted) -> None:
    train, _, rotor, _, h, _, _ = fitted
    assert len(train) == 60
    assert max(rotor["rms"].values()) < 0.01                       # small-turn rigid rotor: near exact
    np.testing.assert_allclose(h, [0.2, 0.7], atol=0.15)


def test_test_set_is_out_of_range_plus_in_range_test_system(fitted) -> None:
    *_, test, rows = fitted
    assert len(rows) == len(test) == 24 + 15                      # F, G 12 each; A-E test-system 3 each
    assert {r["split"] for r in rows} == {"test-composition", "test-system"}
    assert all((r["range"] == "out") == (r["family"] in "FG") for r in rows)
    assert sum(r["range"] == "in" for r in rows) == 15


def test_estimate_at_the_mean_gap_recovers_the_truth(fitted) -> None:
    *_, rows = fitted
    assert max(np.linalg.norm(r["check_estimate_at_mean_mm"]) for r in rows) < 0.005


def test_bias_is_zero_when_the_forward_ignores_the_clearance(gb, fitted) -> None:
    """Readings still depend on the tip position (so hole C is estimable) but not on the clearance."""
    _, fw, rotor, g_bar, h, test, rows = fitted

    class NoGap:
        s = fw.s

        def __call__(self, r, clearance, cmd, hole):
            return fw(r, np.full(np.shape(clearance), g_bar), cmd, hole)

    none = gb.predict(NoGap(), rotor, test, h, g_bar)
    assert max(r["b_hat_norm_mm"] for r in none) < 1e-9
    assert max(np.linalg.norm(r["check_estimate_at_mean_mm"]) for r in none) < 0.005   # still estimable
    assert gb.summary(rows)["out_of_range"]["median_norm_mm"] > 0.02                     # the real one is not 0


def test_in_range_bias_smaller_than_out_of_range(gb, fitted) -> None:
    s = gb.summary(fitted[-1])
    assert s["in_of_range"]["median_norm_mm"] < s["out_of_range"]["median_norm_mm"]


def test_grid_edge_flag(gb, fitted) -> None:
    _, fw, rotor, g_bar, h, test, rows = fitted
    assert gb.at_edge(np.array([0.6, 0.0])) and gb.at_edge(np.array([0.0, -0.596]))
    assert not gb.at_edge(np.array([0.5, -0.5]))
    tight = gb.predict(fw, rotor, test[:6], h, g_bar, half=0.02)
    assert sum(r["grid_edge"] for r in tight) >= 1
    assert gb.summary(rows)["out_of_range"]["n_grid_edge"] == sum(r["grid_edge"] for r in rows if r["range"] == "out")


def test_refuses_test_readings_and_sealed(gb, world, tmp_path) -> None:
    manifest, data = world
    bad = dict(data, episodes=data["episodes"] + [{"episode": "v5-fam-f-g01-e00", "touches": []}])
    p = tmp_path / "with-test.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        gb.load_train(p, manifest)
    s = tmp_path / "touches-sealed.json"
    s.write_text(json.dumps({"layer": "/x/p-layer-sweep-main-sealed-20261213", "episodes": []}))
    with pytest.raises(SystemExit):
        gb.load_train(s, manifest)
    t, mdir, g = _files(tmp_path, world)
    sealed_dir = tmp_path / "gap-sweep-main-sealed"
    sealed_dir.mkdir()
    (sealed_dir / "episodes.json").write_text((mdir / "episodes.json").read_text())
    with pytest.raises(SystemExit):
        gb.run(t, sealed_dir, g)


def test_main_writes_one_file_with_provenance(gb, world, tmp_path) -> None:
    t, mdir, g = _files(tmp_path, world)
    out = tmp_path / "geometry-bias-prediction.json"
    gb.main(["--train-touches", str(t), "--manifest", str(mdir), "--grid-axes", str(g), "--out", str(out),
             "--expect", "24,15,2,5"])
    d = json.loads(out.read_text())
    assert d["inputs"]["manifest_sha256"] == hashlib.sha256((mdir / "episodes.json").read_bytes()).hexdigest()
    assert d["inputs"]["train_touches_sha256"] == hashlib.sha256(t.read_bytes()).hexdigest()
    assert d["code"]["geometry_bias.py"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    assert d["test_episodes"] == {"total": 39, "out_of_range": 24, "in_range": 15}
    cov = d["train_coverage"]
    assert (cov["used"], cov["A_E_train_in_manifest"], cov["in_touch_file"], cov["missing_in_touch_file"]) == (60, 60, 60, 1)
    assert cov["per_family"] == {f: {"used": 12, "in_manifest": 12} for f in "ABCDE"}
    assert d["counts_checked"] == {"out_of_range": 24, "in_range": 15, "out_groups": 2, "in_groups": 5}
    np.testing.assert_allclose(d["g_bar_all_manifest_train_phys_mm_report_only"],
                               np.mean([FAMS[f] for f in "ABCDE"]) + 0.145)
    assert isinstance(d["per_episode"], list) and len(d["per_episode"]) == 39           # main value only
    assert "A4 B4" in d["touch_set"] and "grid-axes" in d["h_source"]
    assert d["files_read"] == sorted([str(mdir / "episodes.json"), str(t), str(g)])
    np.testing.assert_allclose(d["h_difference_AE_minus_smoke_mm"],
                               np.array(d["h_median_AE_mm"]) - [0.21, 0.67])
    with pytest.raises(SystemExit):                                                    # never overwrite
        gb.main(["--train-touches", str(t), "--manifest", str(mdir), "--grid-axes", str(g), "--out", str(out),
                 "--expect", "24,15,2,5"])


def test_test_episodes_carry_only_geometry_fields(gb, world) -> None:
    """Hard line: a test episode's simulated output (motion, outcome, readings) never reaches predict()."""
    manifest, _ = world
    leaky = [dict(m, outcome={"success": True}, motion=[1, 2], readings=[0.0]) for m in manifest]
    test = gb.select_test(leaky)
    assert all(set(m) == set(gb.TEST_FIELDS) | {"latent"} for m in test)
    assert all(set(m["latent"]) == {"hole_offset_uv_mm"} for m in test)


def test_wrong_counts_exit_without_output(gb, world, tmp_path) -> None:
    """Registered counts 180/75 episodes, 12/5 groups: the synthetic world has fewer, so nothing is written."""
    t, mdir, g = _files(tmp_path, world)
    out = tmp_path / "never.json"
    with pytest.raises(SystemExit, match="expected"):
        gb.main(["--train-touches", str(t), "--manifest", str(mdir), "--grid-axes", str(g), "--out", str(out)])
    assert not out.exists()
    with pytest.raises(SystemExit):                       # one in-range episode short
        gb.check_counts(gb.select_test(world[0])[:-1], {"out_of_range": 24, "in_range": 15, "out_groups": 2, "in_groups": 5})


def test_added_groups_raise_the_expected_counts(gb, world, tmp_path) -> None:
    t, mdir, g = _files(tmp_path, world)
    manifest, _ = world
    added = [dict(m, episode_id=m["episode_id"] + "-x", system_group_id="v5-fam-F-g99")
             for m in manifest if gb.fam(m) == "F"][:5]
    adir = tmp_path / "added"
    adir.mkdir()
    (adir / "episodes.json").write_text(json.dumps({"episodes": added}))
    out = tmp_path / "with-added.json"
    gb.main(["--train-touches", str(t), "--manifest", str(mdir), "--grid-axes", str(g), "--out", str(out),
             "--expect", "24,15,2,5", "--added-manifest", str(adir), "--expect-added", "5,1"])
    d = json.loads(out.read_text())
    assert d["counts_checked"] == {"out_of_range": 29, "in_range": 15, "out_groups": 3, "in_groups": 5}
    assert str(adir / "episodes.json") in d["files_read"] and len(d["per_episode"]) == 44


def test_added_counts_must_be_explicit_and_match(gb, world, tmp_path) -> None:
    """The added groups' counts come from the n* result, not from the added manifest itself."""
    t, mdir, g = _files(tmp_path, world)
    manifest, _ = world
    added = [dict(m, episode_id=m["episode_id"] + "-x", system_group_id="v5-fam-F-g99")
             for m in manifest if gb.fam(m) == "F"][:5]
    adir = tmp_path / "added2"
    adir.mkdir()
    (adir / "episodes.json").write_text(json.dumps({"episodes": added}))
    base = ["--train-touches", str(t), "--manifest", str(mdir), "--grid-axes", str(g), "--expect", "24,15,2,5",
            "--added-manifest", str(adir)]
    with pytest.raises(SystemExit, match="expect-added"):
        gb.main(base + ["--out", str(tmp_path / "a.json")])
    with pytest.raises(SystemExit, match="expected"):                  # n* asked for 6, the manifest has 5
        gb.main(base + ["--out", str(tmp_path / "b.json"), "--expect-added", "6,1"])
    assert not (tmp_path / "a.json").exists() and not (tmp_path / "b.json").exists()
