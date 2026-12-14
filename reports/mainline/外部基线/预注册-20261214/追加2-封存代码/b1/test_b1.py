"""Tests for B1 / B1b (numpy only; run `python3 test_b1.py` or pytest). Synthetic episodes from the B1 forward model
with a known linear reading map, so recovery, the split guards and the no-refit rule can be checked without HP data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b1_extract  # noqa: E402
import b1_geom  # noqa: E402
from b1_geom import B1, G_PRIOR, quadratic  # noqa: E402

CMDS = [[1.2, 0.0], [-1.2, 0.0], [0.0, 1.2], [0.0, -1.2]]
HINGE = {"alpha_mm": 0.45, "beta": 1.0, "slope": 0.6, "c0_mm": 0.0}


def synth(n_groups: int, per_group: int, split: str, seed: int, read_noise: float = 0.02, fams=(0.245, 0.395, 0.57),
          hand_sd: float = 0.0):
    rng = np.random.default_rng(seed)
    gen = B1()
    gen.hinge = HINGE
    gen.bias = {"A": np.array([0.05, -0.03]), "B": np.array([-0.02, 0.04])}
    mix = np.random.default_rng(1).normal(size=(2, 90))  # fixed reading map d -> 90 numbers
    eps = []
    for gi in range(n_groups):
        g = fams[gi % len(fams)]
        for j in range(per_group):
            shift, turn = b1_geom.prior_samples(gen.geo, rng, 50)
            th = np.r_[shift[0], turn[0], g]
            holes = ["A"] * 4 + ["B"] * 4
            cmd = np.array(CMDS * 2, float)
            bias = {h: gen.bias[h] + rng.normal(0, hand_sd, 2) for h in ("A", "B")}  # per-episode in-hand bias
            d = gen.predict_d(np.r_[th, bias["A"], bias["B"]][None], cmd, holes)[0]
            touches = []
            for k in range(8):
                o = b1_geom.offsets_uv(gen.geo, holes[k], th[None, :2], th[2:3])[0]
                reading = d[k] @ mix + rng.normal(0, read_noise, 90)
                touches.append({"k": k, "hole": holes[k], "cmd_mm": cmd[k].tolist(),
                                "r_mm": (cmd[k] - o + bias[holes[k]]).tolist(), "hole_offset_mm": o.tolist(),
                                "d_mm": d[k].tolist(), "residual_mrad": reading[:63].tolist(), "grip_n": reading[63:].tolist()})
            eps.append({"episode": f"{split}-g{gi}-e{j}", "split": split, "family": f"f{gi % len(fams)}",
                        "system_id": f"{split}-g{gi}", "clearance_mm": g, "touches": touches,
                        "c_offset_mm": gen.c_offset(th[None])[0].tolist()})
    return eps


def test_recovers_hole_c_and_beats_nominal():
    model = B1()
    info = model.fit(synth(12, 10, "train", 0, read_noise=0.5))
    assert abs(info["hinge"]["beta"] - 1.0) <= 0.1 and abs(info["hinge"]["alpha_mm"] - 0.45) <= 0.05, info["hinge"]
    rows = model.evaluate(synth(4, 10, "validation", 1, read_noise=0.5), samples=40000, seed=3, hand=False)
    err = {k: np.mean([r["error_mm"][k] for r in rows]) for k in rows[0]["error_mm"]}
    assert err["diag-truepush-LS"] < 0.1, err
    assert err["B1-LS"] < 0.5 * err["nominal"], err
    assert err["B1-Bayes"] < 0.5 * err["nominal"], err
    assert err["B1b-quad"] < err["nominal"], err
    assert err["B1b-GP"] < err["nominal"], err
    for m in ("B1-Bayes", "B1b-GP"):
        cov = np.mean([r[m + "_covered"] for r in rows])
        assert 0.7 <= cov <= 1.0, (m, cov)
    assert all(0.0 <= r["B1-Bayes_g_pit"] <= 1.0 for r in rows)


def test_b1prime_handles_per_episode_hand_bias():
    model = B1()
    model.fit(synth(12, 10, "train", 0, read_noise=0.5, hand_sd=0.3))
    rows = model.evaluate(synth(2, 10, "validation", 1, read_noise=0.5, hand_sd=0.3), samples=40000, seed=3,
                          diagnostics=False)
    err = {k: np.mean([r["error_mm"][k] for r in rows]) for k in rows[0]["error_mm"]}
    assert err["B1p-LS"] < err["nominal"] and err["B1p-Bayes"] < err["nominal"], err
    cov = {m: np.mean([r[m + "_covered"] for r in rows]) for m in ("B1-Bayes", "B1p-Bayes")}
    assert cov["B1p-Bayes"] >= cov["B1-Bayes"] - 0.05, cov
    assert abs(model.bias_prior["A"][1][0, 0] - 0.09) < 0.05, model.bias_prior["A"]


def test_inference_refuses_simulator_truth():
    model = B1()
    eps = synth(6, 5, "train", 0, read_noise=0.5)
    model.fit(eps)
    try:
        model.d_hat(eps[0])
    except ValueError as err:
        assert "simulator truth" in str(err)
    else:
        raise AssertionError("d_hat accepted an episode with r_mm / d_mm")
    vis = b1_geom.sanitize(eps[0])
    assert all(set(t) <= b1_geom.VISIBLE_KEYS for t in vis["touches"])
    model.d_hat(vis)
    assert min(b1_geom.LAMBDAS) == 1e-3 and 3e-3 in b1_geom.LAMBDAS


def test_train_oof_scores_every_train_episode_once():
    eps = synth(5, 4, "train", 0, read_noise=0.5, hand_sd=0.2)
    rows = b1_geom.train_oof(eps, folds=5, samples=5000, seed=3)
    assert sorted(r["episode"] for r in rows) == sorted(e["episode"] for e in eps)
    assert {r["split"] for r in rows} == {"train-oof"}
    assert all("B1p-Bayes_covered" in r and "B1-Bayes_covered" in r for r in rows)
    s = b1_geom.summarize(rows)
    assert "train-oof" in s, s.keys()


def test_low_noise_refines():
    model = B1()
    model.fit(synth(12, 10, "train", 0, read_noise=0.02))
    rows = model.evaluate(synth(2, 10, "validation", 1, read_noise=0.02), samples=40000, seed=3, diagnostics=False, hand=False)
    assert all(r["B1-Bayes_refined"] >= 1 for r in rows)
    err = np.mean([r["error_mm"]["B1-Bayes"] for r in rows])
    # coverage is not asserted here: with a 0.003 mm reading s.d. the 80 % interval is ~0.01 mm wide and the
    # reader's own bias dominates; coverage is checked at a realistic noise in the test above
    assert err < 0.05, err


def test_fit_refuses_non_train_rows():
    model = B1()
    try:
        model.fit(synth(3, 3, "train", 0) + synth(1, 2, "validation", 1))
    except ValueError as e:
        assert "train" in str(e)
    else:
        raise AssertionError("fit accepted validation rows")


def test_sign_check_fires():
    eps = synth(6, 5, "train", 0)
    for e in eps:
        for t in e["touches"]:
            t["hole_offset_mm"] = [-x for x in t["hole_offset_mm"]]
    try:
        B1().fit(eps)
    except ValueError as e:
        assert "sign" in str(e)
    else:
        raise AssertionError("wrong sign accepted")


def test_select_main_drops_test_splits():
    eps = [{"split": s, "system_group_id": f"g{i}", "episode_id": f"e{i}"}
           for i, s in enumerate(["train", "validation", "test-system", "test-composition", "train"])]
    keep, dropped = b1_extract.select(eps, "main")
    assert [e["split"] for e in keep] == ["train", "validation", "train"]
    assert dropped == {"test-system": 1, "test-composition": 1}


def test_select_dev_refuses_overlap_with_main():
    dev = [{"split": "test-composition", "system_group_id": "v5-fam-F-d01", "episode_id": "x"}]
    keep, _ = b1_extract.select(dev, "dev", {"v5-fam-A-g01"})
    assert len(keep) == 1
    for bad in ({"v5-fam-F-d01"}, None):
        try:
            b1_extract.select(dev, "dev", bad)
        except ValueError:
            pass
        else:
            raise AssertionError("dev overlap / missing main manifest accepted")


def test_sealed_layer_refused():
    try:
        b1_extract.check_layer(Path("/x/p-layer-gapsweep-main-sealed"))
    except ValueError:
        return
    raise AssertionError("sealed layer accepted")


def test_label_units_unchanged():
    """Reviewer must-fix 1: the clearance is the manifest value as is (label units), prior = M's [0.17, 0.95]."""
    assert G_PRIOR == (0.17, 0.95)
    for v in (0.245, 0.57, 0.82):
        assert b1_extract.clearance_of({"radial_clearance_mm": v}) == v
    assert not hasattr(b1_extract, "LABEL_TO_PHYSICAL_MM") and not hasattr(b1_geom, "LABEL_TO_PHYSICAL_MM")


def test_coverage_matches_supp_eval_rule():
    c = b1_geom.coverage("x", np.array([1.0, 0.0]), np.eye(2) * 0.25, np.zeros(2))
    assert abs(c["x_mahalanobis2"] - 4.0) < 1e-9 and c["x_covered"]
    c = b1_geom.coverage("x", np.array([1.3, 0.0]), np.eye(2) * 0.25, np.zeros(2))
    assert not c["x_covered"] and abs(c["x_det_quarter_mm"] - 0.5) < 1e-6


def test_quadratic_size():
    assert quadratic(np.zeros((2, 32))).shape[1] == 32 + 32 * 33 // 2


def _write(path: Path, role: str, eps: list) -> Path:
    import json
    path.write_text(json.dumps({"role": role, "episodes": eps}))
    return path


def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_main(argv: list) -> str | None:
    old = sys.argv
    sys.argv = ["b1_geom.py", *argv]
    try:
        b1_geom.main()
    except SystemExit as e:
        return str(e)
    finally:
        sys.argv = old
    return None


def test_test_scoring_guards():
    """Seal append 2: --test needs UNBLIND_TEST (temporary fake repo only) and sealed shas; test rows never go
    through the normal path. Fake data only."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        closed, opened = d / "closed", d / "open"
        for r in (closed, opened):
            (r / "logs/mainline/v5").mkdir(parents=True)
        (opened / "logs/mainline/v5/UNBLIND_TEST").write_text("fake, test only\n")
        main = _write(d / "main.json", "main", synth(3, 3, "train", 0, read_noise=0.5))
        test = _write(d / "test.json", "test", synth(1, 2, "test-system", 1, read_noise=0.5))
        out = d / "o.json"
        fz = ["--frozen", f"{main}={_sha(main)[:8]}", "--frozen", f"{test}={_sha(test)[:8]}"]
        msg = _run_main(["--train", str(d / "nofile.json"), "--eval", str(d / "nofile2.json"), "--out", str(out),
                         "--test", "--repo", str(closed), *fz])
        assert msg and "UNBLIND_TEST" in msg, msg                        # refused before any file is read
        msg = _run_main(["--train", str(main), "--eval", str(test), "--out", str(out), "--test", "--repo", str(opened),
                         "--frozen", f"{main}={_sha(main)[:8]}"])
        assert msg and "must be among" in msg, msg                       # test file not sealed
        msg = _run_main(["--train", str(main), "--eval", str(test), "--out", str(out), "--test", "--repo", str(opened),
                         "--frozen", f"{main}={_sha(main)[:8]}", "--frozen", f"{test}=00000000"])
        assert msg and "sha" in msg, msg                                 # wrong sha
        msg = _run_main(["--train", str(main), "--eval", str(test), "--out", str(out)])
        assert msg and "role 'test'" in msg, msg                         # test file without --test
        sneaky = _write(d / "sneaky.json", "dev", synth(1, 2, "test-composition", 2, read_noise=0.5))
        msg = _run_main(["--train", str(main), "--eval", str(sneaky), "--out", str(out)])
        assert msg and "test splits only with --test" in msg, msg        # test rows inside a non-test file
        assert not out.exists()
        out.write_text("{}")                                             # scored once: an existing output is refused
        msg = _run_main(["--train", str(main), "--eval", str(test), "--out", str(out), "--test", "--repo", str(opened), *fz])
        assert msg and "scored once" in msg, msg


def test_test_scoring_runs_after_unblinding():
    """Positive path on fake data: scores the test rows by split, never refits on them."""
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "repo/logs/mainline/v5").mkdir(parents=True)
        (d / "repo/logs/mainline/v5/UNBLIND_TEST").write_text("fake, test only\n")
        main = _write(d / "main.json", "main", synth(6, 5, "train", 0, read_noise=0.5))
        test = _write(d / "test.json", "test", synth(1, 2, "test-system", 1, read_noise=0.5)
                      + synth(1, 2, "test-composition", 2, read_noise=0.5))
        out = d / "o.json"
        msg = _run_main(["--train", str(main), "--eval", str(test), "--out", str(out), "--test", "--repo",
                         str(d / "repo"), "--samples", "5000", "--frozen", f"{main}={_sha(main)}",
                         "--frozen", f"{test}={_sha(test)[:12]}"])
        assert msg is None, msg
        res = json.loads(out.read_text())
        assert set(res["summary"]) == {"test-system", "test-composition"}, res["summary"].keys()
        assert len(res["episodes"]) == 4 and res["fit"]



def _extract_with(fake_run) -> list:
    """extract_one with stand-in simulator modules (HP-only imports), for three manifest episodes."""
    import types
    rpa, vpc = types.ModuleType("rotor_probe_analyze"), types.ModuleType("v5_pilot_check")
    rpa.load = lambda path: {"mouth_offset_uv_mm": {"C": [0.1, -0.2]}, "rotor_turn_deg": 3.0}
    vpc.extract_run, vpc.family_of = fake_run, lambda sid: "f-" + sid
    vpc.normalize_family = lambda name: str(name).upper()
    keep = {k: sys.modules.get(k) for k in ("rotor_probe_analyze", "v5_pilot_check")}
    sys.modules.update({"rotor_probe_analyze": rpa, "v5_pilot_check": vpc})
    try:
        eps = [{"episode_id": f"E{i}", "system_group_id": f"g{i}", "split": "test-system", "family": None,
                "radial_clearance_mm": 0.3, "latent": {"hole_offset_uv_mm": {"C": [0.0, 0.0]}}} for i in range(3)]
        tasks = [((e["episode_id"].lower(), "/run", e["system_group_id"], e["split"], None, 0.3), e, "test")
                 for e in eps]
        return [b1_extract.extract_one(t) for t in tasks]
    finally:
        for k, v in keep.items():
            sys.modules.pop(k) if v is None else sys.modules.__setitem__(k, v)


def test_extract_error_rows_are_scored_as_missing():
    """Reviewer 补记 4: a run that raises, or returns an error row without split/family, must neither take the
    extraction pool down nor crash test scoring; it becomes a missing episode. Normal rows are left as they were."""
    import json
    import tempfile

    def fake(t):
        if t[0] == "e0":
            raise FileNotFoundError("motion.json")
        if t[0] == "e1":
            return {"episode": t[0], "error": None}  # base is None
        return {"episode": t[0], "split": "keep-me", "family": "fam", "touches": []}
    rows = _extract_with(fake)
    assert rows[0]["error"].startswith("FileNotFoundError") and rows[1]["error"] is None, rows
    for r in rows[:2]:
        assert r["split"] == "test-system" and r["family"] == "F-G" + r["episode"][1], r
        assert r["system_id"] and "c_offset_mm" not in r
    assert rows[2]["split"] == "keep-me" and rows[2]["family"] == "fam" and rows[2]["c_offset_mm"] == [0.1, -0.2]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "repo/logs/mainline/v5").mkdir(parents=True)
        (d / "repo/logs/mainline/v5/UNBLIND_TEST").write_text("fake, test only\n")
        main = _write(d / "main.json", "main", synth(6, 5, "train", 0, read_noise=0.5))
        good = synth(1, 2, "test-system", 1, read_noise=0.5)
        test = _write(d / "test.json", "test", good + rows[:2])
        out = d / "o.json"
        msg = _run_main(["--train", str(main), "--eval", str(test), "--out", str(out), "--test", "--repo",
                         str(d / "repo"), "--samples", "2000", "--frozen", f"{main}={_sha(main)}",
                         "--frozen", f"{test}={_sha(test)}"])
        assert msg is None, msg
        res = json.loads(out.read_text())
        assert len(res["episodes"]) == 4
        assert [("missing" in r) for r in res["episodes"]] == [False, False, True, True], res["episodes"]

if __name__ == "__main__":
    import sys
    import time
    only = set(sys.argv[1:])  # optional test names; none = all
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (not only or name in only):
            t0 = time.time()
            print("start", name, time.strftime("%H:%M:%S"), flush=True)
            fn()
            print("ok", name, f"{time.time() - t0:.1f}s", flush=True)
