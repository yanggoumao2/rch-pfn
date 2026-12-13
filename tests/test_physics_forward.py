"""Physics-led forward model (scripts/newM/physics_forward.py), synthetic data only: geometry, the linear
mode (甲') and the bounded fallback share one code path; clearance enters only through the geometry."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "newM" / "physics_forward.py"


@pytest.fixture(scope="module")
def pf():
    spec = importlib.util.spec_from_file_location("physics_forward", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_clearance_of_the_v5_families(pf) -> None:
    assert pf.clearance_from_bore(22.40) == pytest.approx(0.245, abs=1e-9)
    assert pf.clearance_from_bore(23.05) == pytest.approx(0.57, abs=1e-9)


def test_contact_geometry(pf) -> None:
    r = np.array([[0.2, 0.0], [0.5, 0.0], [0.0, -0.85], [1.2, 0.0]])
    k = pf.contact(r, 0.3, chamfer_mm=0.6)
    np.testing.assert_allclose(k["push_norm"], [0.0, 0.2, 0.55, 0.0])           # free, chamfer, chamfer, face
    np.testing.assert_allclose(k["push"][1], [-0.2, 0.0])                        # toward the axis
    np.testing.assert_allclose(k["push"][2], [0.0, 0.55])
    np.testing.assert_array_equal(k["on_chamfer"], [0, 1, 1, 0])
    np.testing.assert_array_equal(k["on_face"], [0, 0, 0, 1])
    wide = pf.contact(r, 0.57, chamfer_mm=0.6)   # a larger clearance moves the onset out by exactly the change
    np.testing.assert_allclose(wide["push_norm"], [0.0, 0.0, 0.28, 0.0])


def _world(n=600, seed=0, gaps=(0.245, 0.32, 0.395, 0.445)):
    rng = np.random.default_rng(seed)
    return (rng.normal(0, 0.8, (n, 2)), rng.choice(gaps, n), rng.choice([-1.2, 1.2], (n, 2)), rng.integers(0, 2, n))


def _physical_world(pf, seed=1, outputs=5):
    """Synthetic readings linear in the physics features (no direct clearance term)."""
    W = np.random.default_rng(seed).normal(0, 1, (9, outputs))
    return lambda r, c, cmd, hole: pf.features(r, c, cmd, hole) @ W


def test_linear_mode_has_no_network_and_extrapolates_the_physics(pf) -> None:
    truth = _physical_world(pf)
    r, c, cmd, hole = _world()
    y = truth(r, c, cmd, hole) + np.random.default_rng(2).normal(0, 0.01, (len(r), 5))
    model = pf.PhysicsForward(mode="linear", ridge=1e-6).fit(r, c, cmd, hole, y)
    assert not hasattr(model, "net")
    r2, _, cmd2, hole2 = _world(200, 3)
    for gap in (0.57, 0.695, 0.82):  # never seen in fitting
        np.testing.assert_allclose(model(r2, gap, cmd2, hole2), truth(r2, gap, cmd2, hole2), atol=0.05)


def test_clearance_enters_only_through_the_geometry(pf) -> None:
    r, c, cmd, hole = _world(300)
    y = np.random.default_rng(0).normal(0, 1, (300, 4))
    model = pf.PhysicsForward(mode="linear").fit(r, c, cmd, hole, y)
    deep = np.array([[0.05, 0.0], [0.0, -0.1]])          # free at every clearance >= 0.1: no contact
    np.testing.assert_array_equal(model(deep, 0.2, cmd[:2], hole[:2]), model(deep, 0.9, cmd[:2], hole[:2]))
    with_state = pf.PhysicsForward(mode="linear", state_terms=True).fit(r, c, cmd, hole, y)
    assert with_state.w.shape[0] == 14 and model.w.shape[0] == 10


def test_verification_recovers_an_out_of_range_clearance(pf) -> None:
    """In a world that follows the geometry, grid verification with the linear mode finds clearance 0.57
    although it was fitted on 0.245-0.445 only (the failure of the learned forward, reversed)."""
    truth = _physical_world(pf, outputs=20)
    r, c, cmd, hole = _world(800)
    model = pf.PhysicsForward(mode="linear", ridge=1e-6).fit(r, c, cmd, hole, truth(r, c, cmd, hole))
    rng = np.random.default_rng(7)
    rt = rng.uniform(-1.0, 1.0, (8, 2)) + np.array([1.2, 0.0])
    obs = truth(rt, 0.57, cmd[:8], hole[:8])
    gaps = np.round(np.arange(0.17, 0.951, 0.02), 6)
    cost = [((obs - model(rt, g, cmd[:8], hole[:8])) ** 2).mean() for g in gaps]
    assert abs(gaps[int(np.argmin(cost))] - 0.57) <= 0.02


def test_bounded_mode_remainder_never_exceeds_the_bound(pf) -> None:
    r, c, cmd, hole = _world()
    y = np.random.default_rng(2).normal(0, 1, (len(r), 5))
    model = pf.PhysicsForward(seed=0, mode="bounded", bound=0.5, epochs=10).fit(r, c, cmd, hole, y)
    far = np.random.default_rng(4).normal(0, 50, (300, 2))
    rem = model(far, 5.0, cmd[:1], 0) - model.linear(far, 5.0, cmd[:1], 0)
    assert np.abs(rem).max() > 0 and np.all(np.abs(rem) <= 0.5 * model.s + 1e-9)
    lin = pf.PhysicsForward(mode="linear").fit(r, c, cmd, hole, y)
    np.testing.assert_allclose(model.linear(r, c, cmd, hole), lin(r, c, cmd, hole))   # one shared linear part


def test_broadcast_over_candidates(pf) -> None:
    r, c, cmd, hole = _world(100)
    y = np.random.default_rng(0).normal(0, 1, (100, 3))
    for mode in ("linear", "bounded"):
        model = pf.PhysicsForward(seed=0, mode=mode, epochs=2).fit(r, c, cmd, hole, y)
        grid = r[None, :8] + np.random.default_rng(5).normal(0, 0.1, (40, 8, 2))
        out = model(grid, 0.4, cmd[:8], hole[:8])
        assert out.shape == (40, 8, 3)
        np.testing.assert_allclose(out[3], model(grid[3], 0.4, cmd[:8], hole[:8]), atol=1e-5)


def test_face_width_terms(pf) -> None:
    assert pf.OUTER_EDGE_MM == pytest.approx(2.19, abs=1e-9)
    # face width = outer edge - chamfer - physical clearance: A (label 0.245) ~1.2 mm, G (width 0.625)
    for label, width in ((0.245, 1.2), (0.82, 0.625)):
        assert pf.OUTER_EDGE_MM - 0.6 - (label + 0.145) == pytest.approx(width, abs=0.006)
    r = np.array([[1.5, 0.0], [0.0, 2.3], [1.0, 0.0]])
    narrow, wide = pf.face_terms(r, 0.9), pf.face_terms(r, 0.4)
    np.testing.assert_array_equal(narrow[:, 0], [0, 1, 0])                      # outer edge does not move with c
    np.testing.assert_array_equal(wide[:, 0], [0, 1, 0])
    np.testing.assert_allclose(narrow[:, 2], [0, 0.11, 0], atol=1e-9)
    assert narrow[0, 1] == pytest.approx(0.0 / 0.69) and wide[0, 1] == pytest.approx(0.5 / 1.19)
    assert narrow[2, 1] == 0.0 and narrow[1, 1] == 1.0                           # clipped
    f0 = pf.features(r, 0.4, np.zeros(2), np.zeros(3, int))
    f1 = pf.features(r, 0.4, np.zeros(2), np.zeros(3, int), face_width=True)
    np.testing.assert_array_equal(f1[:, :9], f0)                                 # default unchanged
    assert f1.shape[1] == 12                                                     # three terms appended
