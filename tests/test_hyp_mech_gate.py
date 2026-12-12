"""Mechanism gate (scripts/p_layer_v3/hyp_mech_gate.py): the coefficients and the known-rotor posterior."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PLV3 = REPO_ROOT / "scripts" / "p_layer_v3"


@pytest.fixture(scope="module")
def gate():
    sys.path[:0] = [str(PLV3), str(PLV3.parent)]
    spec = importlib.util.spec_from_file_location("hyp_mech_gate", PLV3 / "hyp_mech_gate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def posterior(gate):
    return gate.RotorPosterior(samples=120_000, seed=3)


def test_follow_and_contraction_limits(gate):
    rng = np.random.default_rng(0)
    dh = rng.normal(0, 0.8, (200, 2))
    assert np.allclose(gate.follow_coefficient(dh, dh), 1.0)  # q1 moves with the hypothesis
    assert np.allclose(gate.follow_coefficient(np.zeros_like(dh), dh), 0.0)  # q1 ignores it
    # Moves orthogonal to the hypothesis difference are not "following".
    ortho = np.stack([-dh[:, 1], dh[:, 0]], 1)
    assert np.allclose(gate.follow_coefficient(ortho, dh), 0.0)
    # Near-identical hypotheses carry no direction and are dropped.
    assert len(gate.follow_coefficient(np.ones((3, 2)), np.full((3, 2), 0.01))) == 0
    delta = np.array([[0.3, 0.0], [0.0, -0.3]])
    assert np.allclose(gate.contraction(0.5 * delta, delta), 0.5)


def test_spread_of_collapsed_and_spread_hypotheses(gate):
    w = np.full(8, 1 / 8)
    assert gate.hypothesis_spread(w, np.zeros((8, 2))) == 0.0
    ring = np.stack([np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)], 1) * 0.25
    assert gate.hypothesis_spread(w, ring) == pytest.approx(0.25)
    # A zero-weight outlier does not widen the belief.
    pts = np.zeros((8, 2))
    pts[7] = [5.0, 0.0]
    assert gate.hypothesis_spread(np.r_[np.ones(7), 0.0], pts) == 0.0


def test_touch_schedule(gate):
    assert gate.touches_at(-0.5) == {"A": 4}
    assert gate.touches_at(-0.375) == gate.touches_at(-0.38) == {"A": 4, "B": 1}
    assert gate.touches_at(0.0) == gate.touches_at(0.75) == {"A": 4, "B": 4}
    with pytest.raises(ValueError):
        gate.touches_at(-0.9)


def test_rotor_posterior_matches_known_geometry(gate, posterior):
    """r1-diagnose: after exact A readings the posterior std of C is ~0.25 mm (one null direction);
    exact A and B fix C (C is a linear function of A and B), noisy ones leave ~ noise-level spread."""
    rng = np.random.default_rng(1)
    truths = rng.choice(len(posterior.offsets["C"]), 40, replace=False)
    after_a, after_ab, noisy_ab, errors = [], [], [], []
    for t in truths:
        obs = {h: posterior.offsets[h][t] for h in "ABC"}
        mean, std, ess = posterior(obs, {"A": 4}, 0.0)
        after_a.append(std)
        errors.append(np.linalg.norm(mean - obs["C"]))
        after_ab.append(posterior(obs, {"A": 4, "B": 4}, 0.0)[1])
        noisy_ab.append(posterior(obs, {"A": 4, "B": 4}, 0.15)[1])
        assert ess > 20
    assert 0.18 < np.mean(after_a) < 0.32
    assert np.mean(after_ab) < 0.05  # kernel floor 0.02 per hole
    assert np.mean(after_ab) < np.mean(noisy_ab) < np.mean(after_a)
    assert np.mean(errors) < 0.35


def _row(frac, q1_shift, follow, true=(0.0, 0.0), spread=0.0):
    """Synthetic record: own hypothesis at 0, donor 1 mm along x, q1 moves `follow` of the way."""
    hyp = [[spread * np.cos(a), spread * np.sin(a)] for a in np.arange(8) * np.pi / 4]
    row = {"query_fraction": frac, "true_uv": list(true), "q0_uv": [0.0, 0.0], "q1_uv": [q1_shift, 0.0],
           "q0_base_m": [0.0, 0.0, 0.0], "q1_base_m": [q1_shift / 1000, 0.0, 0.0],
           "donor_q0_base_m": [0.001, 0.0, 0.0], "swap_q0_base_m": [0.0, 0.0, 0.0],
           "swap_q1_base_m": [(q1_shift + follow) / 1000, 0.0, 0.0], "swap_q1_uv": [q1_shift + follow, 0.0],
           "q0_weights": [1 / 8] * 8, "q0_hyp_uv": hyp, "delta_mm": 0.3}
    for name, d in {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}.items():
        row[f"pert{name}_q0_base_m"] = [0.0, 0.0, 0.0]
        row[f"pert{name}_q1_base_m"] = [(q1_shift + 0.5 * 0.3 * d[0]) / 1000, 0.5 * 0.3 * d[1] / 1000, 0.0]
    return row


def test_summary_and_gate(gate):
    ignoring = [_row(-0.5, 0.1, 0.0), _row(0.0, 0.05, 0.0)]
    s = gate.summarize_rows(ignoring, None, 0.15)
    assert s["-0.5"]["follow_mean"] == pytest.approx(0.0)
    assert s["-0.5"]["contraction_mean"] == pytest.approx(0.5)
    assert s["-0.5"]["pert_move_per_delta"] == pytest.approx(0.5)
    checks = s["gate"]["checks"]
    assert checks["① follow beta after A in [0.10, 1.00]"] is False
    assert not s["gate"]["passed"]
    using = [_row(-0.5, 0.0, 0.6, spread=0.2), _row(0.0, 0.0, 0.2, spread=0.2)]
    s = gate.summarize_rows(using, None, 0.15)
    assert s["-0.5"]["follow_mean"] == pytest.approx(0.6)
    assert s["-0.5"]["swap_harm_mm"] == pytest.approx(0.6)
    assert s["-0.5"]["spread_hyp_mm"] == pytest.approx(0.2)
    checks = s["gate"]["checks"]
    assert checks["① follow drops from A to C 0%"] is True
    assert checks["③ major-axis spread/posterior after A in [0.5, 2.5], |cos| >= 0.7"] is None  # no posterior: untested
    assert not s["gate"]["passed"]


def _k_rows(errors_by_k, second_pass="hypothesis", n=30, seed=0, jitter=0.02):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        row = _row(0.0, 0.0, 0.2)
        row.update({"system_id": f"s{i}", "episode_id": f"e{i}", "second_pass": second_pass})
        noise = rng.normal(0, jitter)
        row["k_q1_uv"] = {str(k): [v + noise, 0.0] for k, v in errors_by_k.items()}
        rows.append(row)
    return rows


def test_k_gate_needs_an_o4_control(gate):
    name = "④ K gain at C 0% minus O4's >= 0.05, 95% lower end > 0, monotone"
    model = _k_rows({1: 0.30, 3: 0.27, 9: 0.25})
    alone = gate.summarize_rows(model, None, 0.21)
    assert alone["gate"]["checks"][name] is None  # gain 17 % but no control: untested
    flat_o4 = _k_rows({1: 0.30, 3: 0.30, 9: 0.30}, "score", seed=1)
    s = gate.summarize_rows(model, None, 0.21, flat_o4)
    assert s["k_gain_c0"]["pairs"] == 30 and s["k_gain_c0"]["gain_difference_ci"][0] > 0
    assert s["gate"]["checks"][name] is True
    gate.print_table(s)  # the summary's non-fraction keys must not break the table
    averaging_o4 = _k_rows({1: 0.30, 3: 0.28, 9: 0.26}, "score", seed=1)
    assert gate.summarize_rows(model, None, 0.21, averaging_o4)["gate"]["checks"][name] is False
    # A flat learned-mode-prefix control is only a reference (A-3): still untested.
    prefix = _k_rows({1: 0.30, 3: 0.30, 9: 0.30}, "recurrent", seed=1)
    assert gate.summarize_rows(model, None, 0.21, prefix)["gate"]["checks"][name] is None


def test_k_monotone_tolerates_bootstrap_noise(gate):
    # A 0.003 mm rise at large K inside 0.05 mm per-record noise is not "non-monotone" (A-9) ...
    flat_end = _k_rows({1: 0.30, 9: 0.25, 17: 0.250, 33: 0.253}, jitter=0.05)
    for r, e in zip(flat_end, np.random.default_rng(5).normal(0, 0.05, len(flat_end))):
        r["k_q1_uv"]["33"][0] += e
    assert gate.paired_k_gain(flat_end, None, 400)["monotone"]
    # ... a clear rise is.
    rising = _k_rows({1: 0.20, 9: 0.30}, jitter=0.01)
    assert not gate.paired_k_gain(rising, None, 400)["monotone"]


def test_axis_metrics_check_direction(gate):
    cov = np.diag([0.3 ** 2, 0.02 ** 2])  # posterior: a line along u
    along = np.stack([np.linspace(-0.45, 0.45, 9), np.zeros(9)], 1)
    across = along[:, ::-1]
    ratio, cos = gate.axis_metrics(np.ones(9), along, cov)
    assert 0.9 < ratio < 1.2 and cos == pytest.approx(1.0)
    ratio, cos = gate.axis_metrics(np.ones(9), across, cov)  # same RMS size, wrong direction
    assert ratio < 0.1 and cos == pytest.approx(0.0, abs=1e-9)


def test_perturbation_reaches_the_forward_model_path(gate):
    """A-1: the hole shift must reach both hypothesis_state's input and the conditioner's arg 5."""
    torch = pytest.importorskip("torch")

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hypothesis_state = torch.nn.Identity()
            self.conditioner = Cond()

        def forward(self, explicit):
            hyp = self.hypothesis_state(explicit)
            return self.conditioner(hyp, None, None, None, None, explicit)

    class Cond(torch.nn.Module):
        def forward(self, hyp, context, actions, times, valid, explicit):
            return hyp, explicit  # a forward model reads arg 5

    edge = torch.tensor([[1, 0, 2], [0, 1, 1]])  # edge 0 starts at the hole, edges 1-2 end at it
    model = Toy()
    _, _, shift = gate.install_hooks(model, edge, hole_scale=0.001)
    x = torch.zeros(1, 2, 3, 12)
    base_h, base_e = model(x)
    shift["d"] = (0.3, -0.3)
    h, e = model(x)
    for out, base in ((h, base_h), (e, base_e)):
        moved = out - base
        assert torch.allclose(moved[:, :, 0, 0:2], torch.tensor([0.3, -0.3]))
        assert torch.allclose(moved[:, :, 1:, 6:8], torch.tensor([0.3, -0.3]))
        assert moved[:, :, 0, 6:8].abs().max() == 0 and moved[:, :, 1:, 0:2].abs().max() == 0


def test_k_curve(gate):
    flat = gate.k_curve_verdict({1: 0.20, 3: 0.20, 5: 0.201, 9: 0.20})
    assert flat["gain"] == pytest.approx(0.0)
    falling = gate.k_curve_verdict({1: 0.30, 5: 0.25, 17: 0.22, 33: 0.221})
    assert falling["gain"] > 0.2 and falling["max_rise_mm"] == pytest.approx(0.001)


def test_k_error_prefers_the_seed_average(gate):
    row = {"true_uv": [0.0, 0.0], "k_q1_uv": {"3": [0.3, 0.0]}}
    assert gate.k_error(row, 3) == pytest.approx(0.3)  # seed 0 only
    row["k_err_mm"] = {"3": 0.2}  # mean over candidate seeds 0..4
    assert gate.k_error(row, 3) == pytest.approx(0.2)


def test_clearance_response(gate):
    rows = []
    for frac in (-0.5, 0.0):
        row = _row(frac, 0.0, 0.2)
        row.update({"clearance_final_mm": 0.40, "clr_shift+0.10_q1_base_m": [0.00005, 0.0, 0.0],
                    "clr_shift+0.10_q1_uv": [0.05, 0.0], "clr_shift+0.10_final_clearance_mm": 0.43})
        rows.append(row)
    r = gate.summarize_rows(rows, None, 0.21)["-0.5"]["clearance_response"]["shift+0.10"]
    assert r["q1_move_mm"] == pytest.approx(0.05) and r["q1_err_change_mm"] == pytest.approx(0.05)
    assert r["clearance_follow"] == pytest.approx(0.3)


def test_clearance_hook_shifts_the_model_input(gate):
    torch = pytest.importorskip("torch")

    class Toy:
        def _explicit_state(self, poses, change, clearance, weights):
            return clearance

    toy = Toy()
    clr = gate.install_clearance_hook(toy)
    c = torch.tensor([[0.3, 0.5]])
    assert torch.equal(toy._explicit_state(None, None, c, None), c)
    clr["shift"] = 0.1
    assert torch.allclose(toy._explicit_state(None, None, c, None), c + 0.1)
    clr.clear()
    clr["value"] = 0.82
    assert torch.allclose(toy._explicit_state(None, None, c, None), torch.full_like(c, 0.82))
    assert torch.equal(c, torch.tensor([[0.3, 0.5]]))  # the caller's tensor is untouched


def _manifest(root, split, systems):
    import json as _json

    root.mkdir(parents=True, exist_ok=True)
    eps = [{"episode_id": f"e{i:02d}-q000", "split": split, "system_id": s} for i, s in enumerate(systems)]
    (root / "manifest.json").write_text(_json.dumps({"episodes": eps}))
    return root


def test_nstar_guard_refuses_the_v5_dev_set_before_nstar(gate, tmp_path):
    """Reviewer ruling 2026-12-13: gate 1 on the V5 out-of-range dev set only after sample-size.json."""
    log = tmp_path / "logs" / "mainline" / "v5"
    log.mkdir(parents=True)
    dev_root = _manifest(tmp_path / "data" / "mainline-v5dev-sim_force", "test_composition", ["v5-fam-F-d01"])
    renamed = _manifest(tmp_path / "data" / "renamed", "test_composition", ["v5-fam-G-d02", "v5-fam-F-d01"])
    # refused by the root name, and by a dev group in the split even when the root is renamed
    assert "before n*" in gate.nstar_guard(dev_root, "test_composition", log)
    assert "v5-fam-G-d02" in gate.nstar_guard(renamed, "test_composition", log)
    assert gate.nstar_guard(tmp_path / "data" / "mainline-v5aedev-x", "val", log) is not None  # name alone
    # allowed once n* exists
    (log / "sample-size.json").write_text('{"test_episodes": 180}')
    assert gate.nstar_guard(dev_root, "test_composition", log) is None
    assert gate.nstar_guard(renamed, "test_composition", log) is None


def test_nstar_guard_leaves_other_data_alone(gate, tmp_path):
    log = tmp_path / "v5log"  # no sample-size.json
    main_val = _manifest(tmp_path / "data" / "mainline-v5-sim_force", "val", ["v5-fam-A-g01", "v5-fam-B-g02"])
    smoke = _manifest(tmp_path / "data" / "v5smoke-20261212-210143", "val", ["v5-fam-A-g02"])
    v4 = _manifest(tmp_path / "data" / "mainline-v4comb-sim_force", "val", ["v4-fam-A-g09"])
    for root in (main_val, smoke, v4):
        assert gate.nstar_guard(root, "val", log) is None
    # a dev group in ANOTHER split of the same root does not block the requested split
    mixed = _manifest(tmp_path / "data" / "mixed", "val", ["v5-fam-A-g01"])
    import json as _json

    m = _json.loads((mixed / "manifest.json").read_text())
    m["episodes"].append({"episode_id": "e01-q000", "split": "test_composition", "system_id": "v5-fam-F-d01"})
    (mixed / "manifest.json").write_text(_json.dumps(m))
    assert gate.nstar_guard(mixed, "val", log) is None
    assert gate.nstar_guard(mixed, "test_composition", log) is not None


def test_run_refuses_before_loading_anything(gate, tmp_path):
    root = _manifest(tmp_path / "data" / "mainline-v5dev-sim_force", "test_composition", ["v5-fam-F-d01"])
    args = gate.argparse.Namespace(data=str(root), split="test_composition", v5_log=str(tmp_path / "nolog"),
                                   checkpoint=str(tmp_path / "missing.pt"))
    with pytest.raises(SystemExit, match="before n\\*"):
        gate.run(args)
