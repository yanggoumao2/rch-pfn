"""Unit tests for B2/B5 (run on HP inside the project .venv; CPU, about a minute)."""
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import b2b5  # noqa: E402
import cache  # noqa: E402

T, F_IN, TASK = 32, len(cache.FEATURES), 16


def synth(n_ep: int, seed: int) -> dict:
    """Episodes whose frames carry the rotor state (noisy) in some channels: a learnable signal."""
    rng = np.random.default_rng(seed)
    shift = rng.uniform(-0.6, 0.6, (n_ep, 2))
    turn = rng.uniform(-0.8, 0.8, n_ep)
    c = shift + np.c_[turn, -turn] * 0.5
    a, b = shift - 0.2 * turn[:, None], shift + 0.2 * turn[:, None]
    d = {k: [] for k in ("x", "phase", "segment", "valid", "task", "system_id", "episode", "query_fraction",
                         "truth_c_mm", "truth_a_mm", "truth_b_mm", "truth_shift_mm", "truth_turn_deg")}
    for e in range(n_ep):
        for frac in (0.0, 0.5):
            x = rng.normal(0, 1, (T, F_IN)).astype(np.float32)
            x[:, 1:3] = c[e] + rng.normal(0, 0.05, (T, 2))
            x[:, 3] = turn[e]
            d["x"].append(x)
            d["phase"].append(np.repeat(np.arange(4), T // 4).astype(np.int16))
            d["segment"].append(np.repeat(np.arange(8), T // 8).astype(np.int16))
            d["valid"].append(np.ones(T, bool))
            d["task"].append(np.zeros(TASK, np.float32))
            d["system_id"].append(f"g{e % 5}")
            d["episode"].append(f"ep{seed}-{e}")
            d["query_fraction"].append(frac)
            d["truth_c_mm"].append(c[e]); d["truth_a_mm"].append(a[e]); d["truth_b_mm"].append(b[e])
            d["truth_shift_mm"].append(shift[e]); d["truth_turn_deg"].append(turn[e])
    return {k: np.asarray(v) for k, v in d.items()}


def write_cache(tmp: Path) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp / "train.npz", **synth(60, 0))
    np.savez_compressed(tmp / "val.npz", **synth(20, 1))
    return tmp


def test_refuses_test_split_and_truth_inputs(tmp: Path):
    try:
        b2b5.load_split(tmp, "test_system")
    except ValueError:
        pass
    else:
        raise AssertionError("test split accepted")
    d = b2b5.load_split(tmp, "train")
    inp = b2b5.batch_inputs(d, np.arange(2), b2b5.Normalizer(d))
    assert set(inp) == set(b2b5.INPUT_KEYS)
    model = b2b5.B2(F_IN, TASK, 16)
    try:
        model({**inp, "truth_c_mm": torch.zeros(2, 2)})
    except ValueError:
        pass
    else:
        raise AssertionError("truth accepted as input")


def test_b2_learns(tmp: Path):
    info = b2b5.run("B2", tmp, tmp / "b2.json", width=32, lr=3e-3, seed=0, steps=400, particles=0, log_every=100,
                    val_every=100)
    s = info["val_summary"]["0.00"]
    assert info["best_step"] in (100, 200, 300, 400) and abs(info["best_val_loss_during_training"] - info["val_loss"]) < 1e-4
    assert s["error_mm_mean"] < 0.25, s          # nominal (predict 0) is ~0.45 mm here
    assert (tmp / "b2.log").exists()


def test_b5_learns_and_respects_prior(tmp: Path):
    train = b2b5.load_split(tmp, "train")
    g, gi = b2b5.fit_gmap(train, 0, steps=1500)
    assert gi["train_rmse_mm"] < 0.05, gi
    p, pi = b2b5.prior_particles(g, 256, 0)
    off = g(p[:, :3]).reshape(-1, 3, 2)
    assert float(off.norm(dim=2).max()) <= b2b5.HOLE_MAX_MM + 1e-6
    assert float(p[:, :2].norm(dim=1).max()) <= b2b5.SHIFT_MAX_MM + 1e-6 and float(p[:, 2].abs().max()) <= 1.0
    info = b2b5.run("B5", tmp, tmp / "b5.json", width=32, lr=3e-3, seed=0, steps=400, particles=256, log_every=100,
                    val_every=100)
    s = info["val_summary"]["0.00"]
    assert s["error_mm_mean"] < 0.3, s
    assert "ess_median" in s and s["ess_median"] >= 1


def test_episode_key_includes_system_group(tmp: Path):
    """run1 bug: episode ids repeat across system groups, so g was fitted on 15 rows instead of 375."""
    d = synth(10, 2)
    d["episode"] = np.asarray([f"ep{(i // 2) % 3}" for i in range(len(d["episode"]))])  # ids repeat across groups
    d["system_id"] = np.asarray([f"g{i // 2}" for i in range(len(d["episode"]))])  # 2 fractions per episode
    sub = tmp / "dupkey"
    sub.mkdir(exist_ok=True)
    np.savez_compressed(sub / "train.npz", **d)
    loaded = b2b5.load_split(sub, "train")
    assert len(np.unique(loaded["episode"])) == 10, np.unique(loaded["episode"])
    _, gi = b2b5.fit_gmap(loaded, 0, steps=10)
    assert gi["episodes"] == 10, gi


def _sealed_run(tmp: Path, kind: str) -> tuple[Path, Path, Path, list]:
    """A tiny trained run, a 'test' cache that is a copy of val (fake data), a fake unblinded repo, sha list."""
    import hashlib
    import shutil
    base = tmp / f"seal_{kind}"
    base.mkdir(exist_ok=True)
    rj = base / f"{kind}.json"
    if not rj.exists():
        b2b5.run(kind, tmp, rj, width=16, lr=3e-3, seed=0, steps=100, particles=64, log_every=50, val_every=50)
    tc = base / "testcache"
    tc.mkdir(exist_ok=True)
    shutil.copy(tmp / "val.npz", tc / "test_system.npz")
    repo = base / "repo"
    (repo / "logs/mainline/v5").mkdir(parents=True, exist_ok=True)
    (repo / "logs/mainline/v5/UNBLIND_TEST").write_text("fake, test only\n")
    fz = [f"{f}={hashlib.sha256(f.read_bytes()).hexdigest()[:12]}" for f in (rj, rj.with_suffix(".pt"), tc / "test_system.npz")]
    return rj, tc, repo, fz


def _refused(fn, *a) -> str:
    try:
        fn(*a)
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected a refusal")


def test_score_frozen_guards(tmp: Path):
    """Seal append 2: no UNBLIND_TEST, a missing or wrong sha, or an unsealed .pt -> refused before reading."""
    rj, tc, repo, fz = _sealed_run(tmp, "B2")
    closed = tmp / "closed_repo"
    (closed / "logs/mainline/v5").mkdir(parents=True, exist_ok=True)
    out = tmp / "score_guard.json"
    assert "UNBLIND_TEST" in _refused(b2b5.score_frozen, rj, tc, "test_system", out, closed, fz)
    assert "must all be --frozen" in _refused(b2b5.score_frozen, rj, tc, "test_system", out, repo, [fz[0], fz[2]])
    bad = fz[:1] + [fz[1].rpartition("=")[0] + "=00000000"] + fz[2:]
    assert "sha" in _refused(b2b5.score_frozen, rj, tc, "test_system", out, repo, bad)
    assert "needs" in _refused(b2b5.score_frozen, rj, tc, "test_system", out, repo, [])
    assert not out.exists()
    try:
        b2b5.load_test_split(tc, "val")
    except ValueError:
        pass
    else:
        raise AssertionError("load_test_split accepted val")


def test_score_frozen_reproduces_saved_rows(tmp: Path):
    """Reloading the sealed .pt + json normalizer reproduces the run's own val rows exactly (B2 and B5), so test
    scores come from the frozen model and normalizer, nothing refitted."""
    import json
    for kind in ("B2", "B5"):
        rj, tc, repo, fz = _sealed_run(tmp, kind)
        out = rj.parent / "score.json"
        if out.exists():
            out.unlink()
        res = b2b5.score_frozen(rj, tc, "test_system", out, repo, fz)
        saved = json.loads(rj.read_text())["val_rows"]
        rows = json.loads(out.read_text())["rows"]
        assert res["records"] == len(saved) == len(rows)
        assert {r["split"] for r in rows} == {"test_system"}
        assert all("/" in r["episode"] for r in rows)
        diff = max(abs(a["error_mm"] - b["error_mm"]) for a, b in zip(rows, saved))
        assert diff < 1e-5, (kind, diff)
        assert "exists" in _refused(b2b5.score_frozen, rj, tc, "test_system", out, repo, fz)


def test_coverage_rule():
    ok, det4 = b2b5.coverage(np.zeros(2), np.eye(2), np.array([2.4, 0.0]))
    assert ok and abs(det4 - 1) < 1e-9
    assert not b2b5.coverage(np.zeros(2), np.eye(2), np.array([2.5, 0.0]))[0]


def test_frame_features_shape():
    t = 6
    z = lambda *s: torch.zeros(1, *s)
    rec = SimpleNamespace(contact_valid=torch.ones(1, t, 2, dtype=torch.bool),
                          contact_point_valid=torch.ones(1, t, 2, 128, dtype=torch.bool),
                          contact_points_base=torch.ones(1, t, 2, 128, 3), contact_normals_base=z(t, 2, 128, 3),
                          contact_separations=torch.full((1, t, 2, 128), 0.002),
                          contact_force_base=z(t, 2, 3), contact_normal_force=z(t, 2),
                          contact_count=torch.ones(1, t, 2, dtype=torch.long),
                          phase_valid=torch.ones(1, t, dtype=torch.bool), phase_ids=torch.arange(t)[None])
    ev = SimpleNamespace(frame_valid=torch.ones(1, t, dtype=torch.bool), timestamps=torch.arange(t, dtype=torch.float32)[None],
                         query_time=torch.tensor([5.0]), actions=z(t, 9), robots=z(t, 18),
                         anchor_poses=torch.eye(4).expand(1, t, 2, 4, 4), recorder=rec,
                         segment_ids=torch.arange(t)[None], task=z(16))
    x, ph, sg, va, task = cache.frame_features(ev)
    assert x.shape == (t, len(cache.FEATURES)) and float(x[-1, 0]) == 0.0
    i = cache.FEATURES.index("finger0_px")
    assert abs(x[0, i] - 1) < 1e-6 and abs(x[0, cache.FEATURES.index("finger0_min_sep")] - 0.002) < 1e-6


if __name__ == "__main__":
    torch.set_num_threads(4)
    tmp = write_cache(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tmp_test_cache"))
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            print("start", name, time.strftime("%H:%M:%S"), flush=True)
            fn(tmp) if fn.__code__.co_argcount else fn()
            print("ok", name, f"{time.time() - t0:.1f}s", flush=True)
