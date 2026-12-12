"""Second-pass hypotheses (team 2026-12-12): candidates along the first-pass covariance, a test-time
candidate count, and the equal-reads recurrent control that must not use any hypothesis."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from fixtures import REPO_ROOT, evidence_and_targets, smoke_config

from rch_pfn.config import config_from_dict, load_config
from rch_pfn.losses import ResearchLoss
from rch_pfn.model import RCHPFN, ab_segment_weights, draw_hypotheses
from rch_pfn.schema import JointBelief


def _config(**model):
    cfg = smoke_config()
    return replace(cfg, model=replace(cfg.model, vision=False, **model))


def _belief(std: float, modes: int = 8, slots: int = 3, rank: int = 2, spread: float = 0.0) -> JointBelief:
    """A collapsed first-pass belief: every mode has (nearly) the same mean, the uncertainty sits
    in each mode's covariance (hole x, slot 1: diagonal std**2/2 plus one factor carrying std**2/2)."""
    torch.manual_seed(0)
    dims = slots * 6
    mean = torch.zeros(1, modes, slots, 6)
    mean[0, :, 1, 0] = 1.0 + spread * torch.randn(modes)
    diagonal = torch.full((1, modes, dims), 1e-6)
    diagonal[..., 6] = std**2 / 2
    factor = torch.zeros(1, modes, dims, rank)
    factor[..., 6, 0] = (std**2 / 2) ** 0.5
    n = slots + 2
    return JointBelief(
        torch.zeros(1, modes), mean, diagonal, factor, torch.zeros(1, modes, n, 4),
        torch.zeros(1, modes, n * (n - 1), 4), torch.zeros(1, modes, n * (n - 1)), torch.zeros(1, modes, n * (n - 1), 3),
    )


def _spread(poses: torch.Tensor) -> float:
    """Standard deviation of the candidates' hole x (slot 1), equal weights."""
    return float(poses[0, :, 1, 0].std(unbiased=False))


def test_draws_pass_the_spread_gate_where_collapsed_modes_fail() -> None:
    """Unit form of the gate: candidate spread >= half the posterior. The first-pass modes that
    are copies of each other (v4: 0.01-0.02 mm against ~0.25 mm) fail it; draws meet it from the
    same belief, because their spread is the belief's own covariance."""
    std = 0.25
    belief = _belief(std, spread=0.015)
    assert _spread(belief.mean) < std / 2  # the old hypotheses: the mode means
    for count in (8, 16, 64):
        _, poses, _ = draw_hypotheses(belief, count, training=False)
        assert _spread(poses) >= std / 2
    _, many, _ = draw_hypotheses(belief, 256, training=False)
    assert _spread(many) == pytest.approx(std, rel=0.15)


def test_draws_are_centred_nested_and_fixed_at_evaluation() -> None:
    belief = _belief(0.25)
    parent8, poses8, _ = draw_hypotheses(belief, 8, training=False)
    parent3, poses3, _ = draw_hypotheses(belief, 3, training=False)
    again = draw_hypotheses(belief, 8, training=False)[1]
    torch.testing.assert_close(poses8, again, rtol=0, atol=0)
    torch.testing.assert_close(poses8[:, :3], poses3, rtol=0, atol=0)  # K=3 is a prefix of K=8
    assert torch.equal(parent8[:, :3], parent3)
    # Candidate 0 is its parent's mean; candidates 2j-1, 2j are mirror images about one mean.
    mean = belief.mean[0, parent8[0]]
    torch.testing.assert_close(poses8[0, 0], mean[0])
    torch.testing.assert_close(poses8[0, 1] + poses8[0, 2], 2 * mean[1])
    assert not torch.allclose(poses8[0, 1], poses8[0, 2])


def test_draws_follow_mode_weights() -> None:
    belief = _belief(0.01)
    belief.mean[0, 3, 1, 0] = 5.0
    belief.logits[0, 3] = 20.0  # all weight on mode 3
    parent, poses, _ = draw_hypotheses(belief, 9, training=False)
    assert (parent == 3).all()
    assert (poses[0, :, 1, 0] - 5.0).abs().max() < 0.1


def test_candidate_count_can_change_at_test_time_without_touching_the_first_pass() -> None:
    cfg = _config(hypothesis_source="draws", hypothesis_candidates=4)
    model = RCHPFN(cfg.model).eval()
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    with torch.no_grad():
        outputs = {k: model(evidence, targets.future_actions, candidates=k) for k in (None, 2, 16)}
    assert outputs[None].final.logits.shape == (1, 4)
    for k in (2, 16):
        out = outputs[k]
        assert out.final.logits.shape == (1, k) and out.final.mean.shape[1] == k
        assert out.hypotheses.shape == (1, k, cfg.model.slots, 6)
        assert out.prediction["mixture_logits"].shape[1] == k * cfg.model.predictive_samples
        torch.testing.assert_close(out.first.mean, outputs[None].first.mean, rtol=0, atol=0)
        torch.testing.assert_close(out.hypotheses[:, :2], outputs[2].hypotheses, rtol=0, atol=0)
    # Candidates are exchangeable: candidate 1 of K=2 decodes as candidate 1 of K=16.
    torch.testing.assert_close(outputs[16].final.mean[:, :2], outputs[2].final.mean, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="candidate_seed needs"):
        RCHPFN(_config().model).eval()(evidence, candidate_seed=1)


def test_draws_train_and_keep_the_first_pass_belief_out_of_the_second_pass_gradient() -> None:
    cfg = _config(hypothesis_source="draws", hypothesis_candidates=5)
    model = RCHPFN(cfg.model).train()
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    output = model(evidence, targets.future_actions)
    assert not output.hypotheses.requires_grad
    # The second pass cannot narrow the first-pass belief that sets the candidate spread.
    for name in ("mean", "diagonal", "factor", "logits"):
        grad = torch.autograd.grad(output.final.mean.sum(), getattr(output.first, name), retain_graph=True, allow_unused=True)[0]
        assert grad is None or not grad.abs().any(), name
    loss, metrics = ResearchLoss(cfg)(output, evidence, targets)
    assert torch.isfinite(loss)
    loss.backward()
    for module in (model.hypothesis_state, model.conditioner):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert model.candidate_mode.grad is not None and model.candidate_mode.grad.abs().sum() > 0


def _final_with_scrambled_first_belief(cfg) -> tuple[torch.Tensor, torch.Tensor]:
    """Final mean as is, and with every first-pass belief field replaced by noise."""
    model = RCHPFN(cfg.model).eval()
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    calls = {"n": 0}

    def scramble(_module, _inputs, belief):
        calls["n"] += 1
        if calls["n"] % 2 == 0:  # the second call is the second pass
            return belief
        generator = torch.Generator().manual_seed(calls["n"])
        noise = {name: None if v is None else torch.randn(v.shape, generator=generator) * 3 for name, v in vars(belief).items()}
        noise["diagonal"] = noise["diagonal"].abs() + 0.01
        return JointBelief(**noise)

    with torch.no_grad():
        plain = model(evidence, targets.future_actions).final.mean
        calls["n"] = 0
        handle = model.graph.register_forward_hook(scramble)
        try:
            scrambled = model(evidence, targets.future_actions).final.mean
        finally:
            handle.remove()
    return plain, scrambled


def test_recurrent_control_uses_no_first_pass_hypothesis() -> None:
    """The depth control must be blind to the first-pass belief; the two-pass model is not."""
    plain, scrambled = _final_with_scrambled_first_belief(_config(second_pass="recurrent"))
    torch.testing.assert_close(plain, scrambled, rtol=0, atol=0)
    plain, scrambled = _final_with_scrambled_first_belief(_config())
    assert not torch.allclose(plain, scrambled)


def test_recurrent_control_has_the_same_reads_and_nearly_the_same_parameters() -> None:
    base = RCHPFN(_config().model)
    control = RCHPFN(_config(second_pass="recurrent").model)
    evidence, targets = evidence_and_targets(base.cfg, cameras=False)
    reads = {}
    for name, model in (("base", base), ("control", control)):
        count = {"queries": 0}
        hook = model.core.register_forward_pre_hook(lambda _m, args, c=count: c.__setitem__("queries", c["queries"] + args[2].shape[0] * args[2].shape[1]))
        with torch.no_grad():
            model.eval()(evidence, targets.future_actions)
        hook.remove()
        reads[name] = count["queries"]
    assert reads["base"] == reads["control"]
    extra = sum(p.numel() for p in control.parameters()) - sum(p.numel() for p in base.parameters())
    assert extra == base.cfg.modes * base.cfg.dim * 2
    names = {n for n, _ in base.named_parameters()}
    assert names | {"blind_hypothesis"} == {n for n, _ in control.named_parameters()}


def test_new_switches_leave_the_initialization_of_existing_parameters_unchanged() -> None:
    """Default: no new parameter. Switched on: the new one is created last, so with the same seed
    every existing parameter starts from the same values (same RNG stream)."""
    torch.manual_seed(5)
    base = dict(RCHPFN(_config().model).named_parameters())
    assert not any(n.startswith(("blind_hypothesis", "candidate_mode")) for n in base)
    for switch, new in (({"hypothesis_source": "draws"}, "candidate_mode"), ({"second_pass": "recurrent"}, "blind_hypothesis")):
        torch.manual_seed(5)
        other = dict(RCHPFN(_config(**switch).model).named_parameters())
        assert set(other) == set(base) | {new}
        for name, value in base.items():
            assert torch.equal(other[name], value), name


@pytest.mark.parametrize(
    "model, message",
    [
        ({"hypothesis_source": "sigma"}, "hypothesis_source"),
        ({"second_pass": "loop"}, "second_pass"),
        ({"hypothesis_source": "draws", "rounds": 1}, "rounds=2"),
        ({"second_pass": "recurrent", "rounds": 1}, "rounds=2"),
        ({"second_pass": "recurrent", "hypothesis_source": "draws"}, "recurrent"),
        ({"second_pass": "recurrent", "reread_forward_model": True}, "recurrent"),
        ({"hypothesis_candidates": 4}, "hypothesis_source=draws"),
        ({"hypothesis_source": "draws", "hypothesis_candidates": -1}, "non-negative"),
        ({"reread_values": True, "second_pass": "recurrent"}, "reread_values"),
        ({"reread_values": True, "rounds": 1}, "rounds=2"),
        ({"second_pass": "score", "hypothesis_source": "draws"}, "second_pass=score"),
        ({"second_pass": "score", "reread_forward_model": True}, "second_pass=score"),
        ({"second_pass": "shared_read"}, "second_pass=shared_read"),
        ({"clearance_prior_mm": [0.9, 0.2]}, "clearance_prior_mm"),
        ({"clearance_prior_every": 3, "clearance_state": True}, "clearance_prior_every"),
    ],
)
def test_hypothesis_switches_are_validated(model, message) -> None:
    with pytest.raises(ValueError, match=message):
        config_from_dict({"model": model})


def test_values_channel_carries_the_hypothesis_into_the_reread() -> None:
    """Change A: with query and bias conditioning off, only the per-hypothesis values can make the
    second pass depend on the first-pass belief; without them it cannot."""
    off = _config(hypothesis_source="draws", condition_history=False)
    plain, scrambled = _final_with_scrambled_first_belief(off)
    torch.testing.assert_close(plain, scrambled, rtol=0, atol=0)
    on = _config(hypothesis_source="draws", condition_history=False, reread_values=True, reread_forward_model=True)
    torch.manual_seed(3)
    model = RCHPFN(on.model)
    with torch.no_grad():
        model.conditioner.values.weight.normal_(0, 0.1)
    evidence, targets = evidence_and_targets(on.model, cameras=False)
    model.eval()
    with torch.no_grad():
        base = model(evidence, targets.future_actions).final.mean
        handle = model.hypothesis_state.register_forward_pre_hook(lambda _m, args: (args[0] + 1.0,))
        unchanged = model(evidence, targets.future_actions).final.mean  # hyp embedding is not read
        handle.remove()
        handle = model.conditioner.register_forward_pre_hook(
            lambda _m, args: (*args[:5], args[5] + 0.5) if args[5] is not None else None
        )
        moved = model(evidence, targets.future_actions).final.mean  # explicit states feed the values
        handle.remove()
    torch.testing.assert_close(base, unchanged, rtol=0, atol=0)
    assert not torch.allclose(base, moved)


def test_values_channel_starts_closed() -> None:
    """At initialization change A reads exactly the plain history (zero map), so it starts from the
    model it extends and the values channel opens only through training."""
    torch.manual_seed(4)
    base = RCHPFN(_config(hypothesis_source="draws").model).eval()
    extended = RCHPFN(_config(hypothesis_source="draws", reread_values=True).model).eval()
    missing, unexpected = extended.load_state_dict(base.state_dict(), strict=False)
    assert set(missing) == {"conditioner.values.weight", "conditioner.values.bias"} and not unexpected
    evidence, targets = evidence_and_targets(base.cfg, cameras=False)
    with torch.no_grad():
        a, b = base(evidence, targets.future_actions, candidates=6), extended(evidence, targets.future_actions, candidates=6)
    torch.testing.assert_close(a.final.mean, b.final.mean, rtol=1e-5, atol=1e-6)
    # It trains: the values map gets a gradient.
    extended.train()
    out = extended(evidence, targets.future_actions)
    ResearchLoss(_config(hypothesis_source="draws", reread_values=True))(out, evidence, targets)[0].backward()
    assert extended.conditioner.values.weight.grad.abs().sum() > 0


def test_likelihood_scoring_ranks_candidates_by_how_well_they_predict_the_history() -> None:
    """Change B: with a strong fit scale the heaviest candidate is the one whose predicted evidence
    matches the history best, for any candidate count."""
    cfg = _config(hypothesis_source="draws", reread_forward_model=True)
    model = RCHPFN(cfg.model).eval()
    with torch.no_grad():
        model.fit_scale.fill_(1e6)
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    for k in (4, 16):
        with torch.no_grad():
            out = model(evidence, targets.future_actions, candidates=k)
        error = out.reconstruction_error.sum((-1, -2))[0]
        assert int(out.final.logits[0].argmax()) == int(error.argmin())


def test_v4hyp_configurations_load() -> None:
    folder = REPO_ROOT / "configs" / "labutopia" / "v4hyp"
    loaded = {path.stem: load_config(path).model for path in sorted(folder.glob("*.yaml"))}
    assert loaded["draws"].hypothesis_source == "draws" and loaded["draws"].rounds == 2
    assert loaded["recurrent"].second_pass == "recurrent"
    v4 = load_config(REPO_ROOT / "configs" / "labutopia" / "v4" / "sim_force.yaml").model
    deep = loaded.pop("O3deep")  # V5 O3 smoke: the one-pass model, 66 core layers, nothing else
    assert {f for f in vars(v4) if getattr(v4, f) != getattr(deep, f)} == {"rounds", "core_layers"}
    assert (deep.rounds, deep.core_layers) == (1, 66)
    for model in loaded.values():  # only the new switches differ from the v4 main model
        differ = {f for f in vars(v4) if getattr(v4, f) != getattr(model, f)}
        assert differ <= {"hypothesis_source", "hypothesis_candidates", "second_pass", "reread_values", "reread_forward_model"}
    assert loaded["draws"].hypothesis_candidates == 9  # Q-2: odd, centred on the mean


def test_train_system_ids_exclude_train_systems() -> None:
    with pytest.raises(ValueError, match="not both"):
        config_from_dict({"train": {"train_system_ids": ["a"], "train_systems": 6}})
    assert config_from_dict({"train": {"train_system_ids": ["a", "b"]}}).train.train_system_ids == ["a", "b"]


def _core_calls(model, evidence, targets, **kwargs) -> list[int]:
    """Queries per call of the shared context core in one forward pass."""
    calls = []
    hook = model.core.register_forward_pre_hook(lambda _m, args: calls.append(args[2].shape[0] * args[2].shape[1]))
    with torch.no_grad():
        model.eval()(evidence, targets.future_actions, **kwargs)
    hook.remove()
    return calls


def test_control_arms_have_the_stated_reads_and_parameters() -> None:
    """Accounting of the comparison arms (reviewer A-M4 / O2-O4): reads through the single shared core
    and parameter counts, asserted rather than described."""
    one = {"edge_chunk_size": 1024}  # every read in one core call
    arms = {
        "two_pass": _config(**one),
        "one_pass": _config(rounds=1, **one),
        "recurrent": _config(second_pass="recurrent", **one),  # O2
        "draws_fm": _config(hypothesis_source="draws", reread_forward_model=True, **one),
        "score": _config(hypothesis_source="draws", reread_forward_model=True, second_pass="score", **one),  # O4
    }
    models = {name: RCHPFN(cfg.model) for name, cfg in arms.items()}
    params = {name: sum(p.numel() for p in m.parameters()) for name, m in models.items()}
    evidence, targets = evidence_and_targets(models["two_pass"].cfg, cameras=False)
    calls = {name: _core_calls(m, evidence, targets) for name, m in models.items()}
    m, d, edges = arms["two_pass"].model.modes, arms["two_pass"].model.dim, models["two_pass"].edge_index.shape[1]
    # One core module serves every read (weights shared between the first and second read).
    assert all(sum(1 for mod in model.modules() if type(mod).__name__ == "SharedContextCore") == 1 for model in models.values())
    assert calls["two_pass"] == calls["recurrent"] == calls["draws_fm"] == [edges, m * edges]
    assert calls["one_pass"] == calls["score"] == [edges]  # O4 never reads again
    assert params["one_pass"] == params["two_pass"]
    assert params["recurrent"] == params["two_pass"] + m * 2 * d
    assert params["score"] == params["draws_fm"]


def test_score_control_selects_among_candidates_without_rereading() -> None:
    cfg = _config(hypothesis_source="draws", reread_forward_model=True, second_pass="score", hypothesis_candidates=6)
    model = RCHPFN(cfg.model).eval()
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    with torch.no_grad():
        model.fit_scale.fill_(1e6)
        out = model(evidence, targets.future_actions, candidates=12)
    torch.testing.assert_close(out.final.mean, out.hypotheses, rtol=0, atol=0)  # candidates kept as drawn
    error = out.reconstruction_error.sum((-1, -2))[0]
    assert int(out.final.logits[0].argmax()) == int(error.argmin())
    model.train()
    out = model(evidence, targets.future_actions)
    ResearchLoss(cfg)(out, evidence, targets)[0].backward()
    assert model.fit_scale.grad is not None and model.conditioner.observe[0].weight.grad.abs().sum() > 0


def _clearance_targets(cfg, value: float = 0.5):
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    return evidence, replace(targets, clearance=torch.tensor([value]), clearance_valid=torch.tensor([True]))


def test_clearance_candidates_vary_with_the_pose_and_reach_the_written_prior() -> None:
    """Q-1: candidates vary the clearance with their pose draw, and every n-th candidate takes a
    clearance from the written-down prior, also outside what the first pass believes."""
    belief = _belief(0.25)
    belief.clearance_mean = torch.full((1, 8), 0.4)  # a first pass sure the clearance is 0.4 mm
    belief.clearance_std = torch.full((1, 8), 0.02)
    parent, poses, clearance = draw_hypotheses(belief, 9, training=False, prior_mm=(0.2, 0.9), prior_every=3)
    prior = torch.tensor([k >= 3 and k % 3 == 0 for k in range(9)])
    drawn = clearance[0, ~prior]
    assert drawn[0] == pytest.approx(0.4) and (drawn - 0.4).abs().max() < 0.1
    torch.testing.assert_close(drawn[1] + drawn[2], torch.tensor(0.8))  # antithetic with the pose
    assert ((clearance[0, prior] >= 0.2) & (clearance[0, prior] <= 0.9)).all()
    assert (clearance[0, prior] - 0.4).abs().max() > 0.1  # outside the first pass's belief
    larger = draw_hypotheses(belief, 33, training=False, prior_mm=(0.2, 0.9), prior_every=3)[2]
    torch.testing.assert_close(larger[:, :9], clearance, rtol=0, atol=0)  # nested
    assert larger[0, 3::3].max() - larger[0, 3::3].min() > 0.4  # the prior grid spans the range
    grid = (larger[0, 3::3] - 0.2) / 0.7
    assert grid.tolist() == pytest.approx([0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625, 0.5625, 0.3125], abs=1e-5)


def test_clearance_state_is_supervised_and_read_by_the_forward_model() -> None:
    cfg = _config(hypothesis_source="draws", reread_forward_model=True, clearance_state=True, clearance_prior_every=3,
                  hypothesis_candidates=9)
    model = RCHPFN(cfg.model).train()
    evidence, targets = _clearance_targets(cfg)
    out = model(evidence, targets.future_actions)
    assert out.first.clearance_mean.shape == (1, cfg.model.modes) and out.hypothesis_clearance.shape == (1, 9)
    loss, metrics = ResearchLoss(cfg)(out, evidence, targets)
    assert metrics["clearance_labels"] == 1 and metrics["clearance_nll"] != 0
    loss.backward()
    assert model.graph.clearance.weight.grad.abs().sum() > 0
    # The clearance is an explicit-state input of the forward model (its last column before the weight).
    model.eval()
    with torch.no_grad():
        base = model(evidence, targets.future_actions).reconstruction_error
        hook = model.conditioner.register_forward_pre_hook(lambda _m, a: (*a[:5], torch.cat([a[5][..., :-1], a[5][..., -1:] + 1], -1)))
        moved = model(evidence, targets.future_actions).reconstruction_error
        hook.remove()
    assert not torch.allclose(base, moved)
    # The true-state score uses the true clearance: another label, another score.
    other = replace(targets, clearance=torch.tensor([0.85]))
    with torch.no_grad():
        again = model(evidence, targets.future_actions)
    assert ResearchLoss(cfg)(again, evidence, other)[1]["evidence_model"] != ResearchLoss(cfg)(again, evidence, targets)[1]["evidence_model"]
    # Not an input: the clearance label never changes the forward pass.
    with torch.no_grad():
        torch.testing.assert_close(model(evidence, other.future_actions).final.mean, again.final.mean, rtol=0, atol=0)


def test_evaluation_draw_seed_changes_candidates_not_the_first_pass() -> None:
    cfg = _config(hypothesis_source="draws", hypothesis_candidates=9)
    model = RCHPFN(cfg.model).eval()
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    with torch.no_grad():
        default, zero, one = (model(evidence, targets.future_actions, **kw) for kw in ({}, {"candidate_seed": 0}, {"candidate_seed": 1}))
    torch.testing.assert_close(default.hypotheses, zero.hypotheses, rtol=0, atol=0)
    assert not torch.allclose(default.hypotheses[:, 1:], one.hypotheses[:, 1:])
    torch.testing.assert_close(default.first.mean, one.first.mean, rtol=0, atol=0)


def test_shared_read_control_reads_once_for_all_candidates() -> None:
    """Q-4 (O4b): the scorer's read is shared and hypothesis-free: other candidates leave it bitwise
    unchanged, while the candidate scores change."""
    cfg = _config(hypothesis_source="draws", second_pass="shared_read", hypothesis_candidates=9, edge_chunk_size=1024)
    model = RCHPFN(cfg.model).eval()
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    reads = []
    hook = model.core.register_forward_hook(lambda _m, _a, out: reads.append(out.clone()))
    with torch.no_grad():
        a = model(evidence, targets.future_actions)
        b = model(evidence, targets.future_actions, candidate_seed=1)
        c = model(evidence, targets.future_actions, candidates=17)
    hook.remove()
    assert len(reads) == 6 and reads[1].shape[1] == 1  # first read, then ONE shared read per forward
    torch.testing.assert_close(reads[1], reads[3], rtol=0, atol=0)
    torch.testing.assert_close(reads[1], reads[5], rtol=0, atol=0)
    assert not torch.allclose(a.final.logits, b.final.logits)
    torch.testing.assert_close(a.final.mean, a.hypotheses, rtol=0, atol=0)
    assert c.final.logits.shape == (1, 17)
    extra = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in RCHPFN(_config(hypothesis_source="draws").model).parameters())
    assert extra == sum(p.numel() for p in model.shared_scorer.parameters())


def test_first_pass_hole_offset_score_is_off_by_default() -> None:
    cfg = _config()
    model = RCHPFN(cfg.model).train()
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    out = model(evidence, targets.future_actions)
    base, metrics = ResearchLoss(cfg)(out, evidence, targets)
    assert "hole_offset_first_nll" not in metrics and "clearance_nll" not in metrics
    on = replace(cfg, train=replace(cfg.train, hole_offset_first_weight=1.0))
    loss, metrics_on = ResearchLoss(on)(out, evidence, targets)
    expected = base + on.train.round1_weight * metrics_on["hole_offset_first_nll"]
    assert float(loss.detach()) == pytest.approx(float(expected.detach()), rel=1e-6)


@pytest.mark.parametrize("switches", [{}, {"rounds": 1}, {"second_pass": "recurrent"}])
def test_control_models_accept_a_candidate_count_that_only_keeps_modes(switches) -> None:
    """K-curve controls (diagnose gate 4): without drawn candidates, K keeps the first K learned
    modes of the final belief. The first pass and each kept mode are exactly the full model's, so
    K changes only how many components are averaged, never what any component read."""
    cfg = _config(**switches)
    model = RCHPFN(cfg.model).eval()
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    m = cfg.model.modes
    with torch.no_grad():
        full = model(evidence, targets.future_actions)
        for k in range(1, m + 1):
            out = model(evidence, targets.future_actions, candidates=k)
            assert out.final.logits.shape == (1, k)
            torch.testing.assert_close(out.first.mean, full.first.mean, rtol=0, atol=0)
            torch.testing.assert_close(out.final.mean, full.final.mean[:, :k], rtol=0, atol=0)
            torch.testing.assert_close(out.final.logits, full.final.logits[:, :k], rtol=0, atol=0)
            assert out.prediction["mixture_logits"].shape[1] == k * cfg.model.predictive_samples
        with pytest.raises(ValueError, match="candidates must be in"):
            model(evidence, candidates=m + 1)


def _core_budget(model, evidence, targets, **kwargs) -> tuple[int, int, list[torch.Tensor]]:
    """Context rows and queries through the shared core in one forward, and every core output."""
    rows, queries, outputs = [0], [0], []

    def before(_m, args):
        rows[0] += args[0].shape[0]
        queries[0] += args[2].shape[0] * args[2].shape[1]

    hooks = [model.core.register_forward_pre_hook(before),
             model.core.register_forward_hook(lambda _m, _a, out: outputs.append(out.clone()))]
    with torch.no_grad():
        model.eval()(evidence, targets.future_actions, **kwargs)
    for hook in hooks:
        hook.remove()
    return rows[0], queries[0], outputs


def test_late_fusion_control_reads_blind_then_decodes_each_candidate() -> None:
    """Control "read, then combine" (reviewer, V5 prereg v2 2): it differs from the full model M
    (draws + B + A) only in WHEN the hypothesis enters. (1) No read sees a candidate. (2) Reads and
    parameters equal M's at the training K. (3) Any K is accepted; candidates are decoded, so the
    final means are refined, not the drawn candidates themselves."""
    common = {"hypothesis_source": "draws", "reread_forward_model": True, "hypothesis_candidates": 9}
    full = _config(reread_values=True, **common)
    late = _config(second_pass="late_fusion", **common)
    m_model, l_model = RCHPFN(full.model), RCHPFN(late.model)
    evidence, targets = evidence_and_targets(full.model, cameras=False)
    m_rows, m_queries, _ = _core_budget(m_model, evidence, targets)
    l_rows, l_queries, reads = _core_budget(l_model, evidence, targets)
    # Requirement 1: the control keeps change B (per-candidate forward model and likelihood fit).
    assert late.model.reread_forward_model and l_model.fit_scale is not None
    with torch.no_grad():
        scored = l_model.eval()(evidence, targets.future_actions)
    assert scored.evidence_model is not None and scored.reconstruction_error.shape[1] == 9
    # Requirement 3: read budget within +-10 % of M (exactly equal at the training K).
    assert abs(l_rows / m_rows - 1) <= 0.10 and abs(l_queries / m_queries - 1) <= 0.10
    assert (l_rows, l_queries) == (m_rows, m_queries)
    # Parameters: M's values map Linear(2d, d) vs this control's Linear(2d + 4, d) -> 4*d more.
    m_params = sum(p.numel() for p in m_model.parameters())
    assert sum(p.numel() for p in l_model.parameters()) - m_params == 4 * full.model.dim
    # (1) other candidates (another draw, another count) leave every read bitwise unchanged; the
    # read budget is fixed by the configuration, not by the test-time K.
    for kwargs in ({"candidate_seed": 1}, {"candidates": 17}, {"candidates": 1}):
        rows, queries, again = _core_budget(l_model, evidence, targets, **kwargs)
        assert (rows, queries) == (l_rows, l_queries) and len(again) == len(reads)
        for a, b in zip(reads, again):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    # (3) K is free and each candidate is decoded by the graph decoder.
    with torch.no_grad():
        out = l_model(evidence, targets.future_actions, candidates=17)
        other = l_model(evidence, targets.future_actions, candidate_seed=1)
    assert out.final.logits.shape == (1, 17) and out.final.mean.shape[1] == 17
    assert not torch.allclose(out.final.mean, out.hypotheses)
    assert not torch.allclose(out.final.mean[:, :9], other.final.mean)  # candidates do matter
    # It trains, and the candidate map gets a gradient.
    l_model.train()
    out = l_model(evidence, targets.future_actions)
    ResearchLoss(late)(out, evidence, targets)[0].backward()
    assert l_model.late_fuse.weight.grad.abs().sum() > 0


def test_late_fusion_switches_are_validated() -> None:
    with pytest.raises(ValueError, match="late_fusion needs"):
        config_from_dict({"model": {"second_pass": "late_fusion"}})
    with pytest.raises(ValueError, match="late_fusion needs"):
        config_from_dict({"model": {"second_pass": "late_fusion", "hypothesis_source": "draws", "reread_values": True}})
    with pytest.raises(ValueError, match="late_fusion needs"):  # requirement 1: change B is on
        config_from_dict({"model": {"second_pass": "late_fusion", "hypothesis_source": "draws"}})
    with pytest.raises(ValueError, match="late_fusion_loops needs"):
        config_from_dict({"model": {"hypothesis_source": "draws", "late_fusion_loops": 3}})



def test_hole_a_and_b_segments_follow_the_transfers() -> None:
    from types import SimpleNamespace

    from rch_pfn.data.labutopia import _PHASE_IDS

    t, dwell = _PHASE_IDS["transfer"], _PHASE_IDS["probe_dwell"]
    # frames: transfer(rack->A) dwell dwell | transfer(A->B) dwell dwell | transfer(B->C) insert
    phases = torch.tensor([[t, dwell, dwell, t, dwell, dwell, t, _PHASE_IDS["insert"]]])
    segments = torch.tensor([[0, 0, 1, 2, 2, 3, 4, 4]])
    evidence = SimpleNamespace(
        frame_valid=torch.ones(1, 8, dtype=torch.bool), segment_ids=segments,
        recorder=SimpleNamespace(phase_ids=phases, phase_valid=torch.ones(1, 8, dtype=torch.bool)),
    )
    w = ab_segment_weights(evidence, 6)  # 5 segments + the null token
    assert w[0, 0].tolist() == [1, 1, 0, 0, 0, 0]
    assert w[0, 1].tolist() == [0, 0, 1, 1, 0, 0]
    none = SimpleNamespace(frame_valid=evidence.frame_valid, segment_ids=segments, recorder=None)
    assert not ab_segment_weights(none, 6).any()


def test_late_fusion_residual_summary_enters_only_after_the_reads() -> None:
    """F-3: the 4-number residual summary is concatenated into the candidate embedding after every
    read; changing it changes the result but none of the reads."""
    cfg = _config(hypothesis_source="draws", reread_forward_model=True, hypothesis_candidates=5, second_pass="late_fusion")
    model = RCHPFN(cfg.model).eval()
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    order, seen = [], {}

    def fuse_hook(_m, args):
        order.append("fuse")
        seen["width"] = args[0].shape[-1]
        if seen.get("shift"):
            x = args[0].clone()
            x[..., -4:] += 1.0
            return (x,)
        return None

    hooks = [model.core.register_forward_hook(lambda _m, _a, out: order.append(out.clone())),
             model.late_fuse.register_forward_pre_hook(fuse_hook)]
    with torch.no_grad():
        base = model(evidence, targets.future_actions).final.mean
        reads = [o for o in order if not isinstance(o, str)]
        assert order[-1] == "fuse" and all(not isinstance(o, str) for o in order[:-1])  # after all reads
        assert seen["width"] == 2 * cfg.model.dim + 4
        order.clear()
        seen["shift"] = True
        moved = model(evidence, targets.future_actions).final.mean
    for hook in hooks:
        hook.remove()
    for a, b in zip(reads, [o for o in order if not isinstance(o, str)]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not torch.allclose(base, moved)


def test_recurrent_loops_add_blind_rereads_and_no_parameters() -> None:
    """O2 for V5: recurrent_loops rereads of the same core (compute matched to M); 1 is the v4 loop arm
    bitwise, no parameter is added, and the control stays blind to the first-pass belief."""
    one = _config(second_pass="recurrent", edge_chunk_size=1024)
    three = _config(second_pass="recurrent", recurrent_loops=3, edge_chunk_size=1024)
    torch.manual_seed(0)
    m1 = RCHPFN(one.model)
    torch.manual_seed(0)
    m3 = RCHPFN(three.model)
    assert sum(p.numel() for p in m1.parameters()) == sum(p.numel() for p in m3.parameters())
    evidence, targets = evidence_and_targets(one.model, cameras=False)
    rows1, queries1, _ = _core_budget(m1, evidence, targets)
    rows3, queries3, _ = _core_budget(m3, evidence, targets)
    edges = rows1 // 2  # one pass + one reread, each over E context rows
    assert (rows1, rows3) == (2 * edges, 4 * edges)
    assert queries3 - queries1 == 2 * (queries1 - edges)  # each extra loop = one more reread
    with torch.no_grad():
        default = RCHPFN(_config(second_pass="recurrent", edge_chunk_size=1024).model)
        default.load_state_dict(m1.state_dict())
        torch.testing.assert_close(default.eval()(evidence, targets.future_actions).final.mean,
                                   m1.eval()(evidence, targets.future_actions).final.mean, rtol=0, atol=0)
        assert not torch.allclose(m1(evidence, targets.future_actions).final.mean,
                                  m3.eval()(evidence, targets.future_actions).final.mean)
    plain, scrambled = _final_with_scrambled_first_belief(three)
    torch.testing.assert_close(plain, scrambled, rtol=0, atol=0)
    with pytest.raises(ValueError, match="recurrent_loops"):
        config_from_dict({"model": {"recurrent_loops": 2}})


def test_v5_base_arms_differ_from_m_only_where_pre_registered() -> None:
    """V5 arm base configs (method/v5-base, pre-registration sections 5 and 7): same training for every
    arm; the prior arms share M's candidates and prior; O1-O3 and O5 get no clearance state."""
    folder = REPO_ROOT / "configs" / "labutopia" / "v5base"
    if not folder.exists():
        pytest.skip("configs/labutopia/v5base not present")
    arms = {path.stem: load_config(path) for path in sorted(folder.glob("*.yaml")) if path.stem != "common"}
    assert set(arms) == {"M", "Mwide", "O1", "O2", "O3", "O4", "O4b", "O5", "shared_read", "Bonly"}
    m = arms["M"]
    for name, cfg in arms.items():
        training = {f for f in vars(m.train) if getattr(m.train, f) != getattr(cfg.train, f)}
        allowed = {"history_after_phase", "history_after_phase_occurrence"} if name == "Bonly" else set()
        allowed |= {"clearance_weight"} if not cfg.model.clearance_state else set()
        # Revision 4 (reviewer, O4 position supervision): arms whose final components are the detached
        # candidates move positions only through the first pass, which then gets weight 1.0.
        # They get M's final-pass position loss there: joint state 1.0 and hole offset 1.0 (corrected ruling).
        if cfg.model.second_pass in ("score", "shared_read"):
            allowed |= {"round1_weight", "hole_offset_first_weight"}
        assert training <= allowed, (name, training)
    assert m.train.hole_offset_weight == 1.0 and m.train.state_weight == 1.0  # inherited from r5/base.yaml
    for name in ("O4", "shared_read"):
        t = arms[name].train
        assert (t.round1_weight, t.hole_offset_first_weight) == (1.0, 1.0)
        assert (t.round1_weight * t.state_weight, t.round1_weight * t.hole_offset_first_weight) == (m.train.state_weight, m.train.hole_offset_weight)
    for name in ("M", "Mwide", "O4b", "O1", "O2", "O3", "O5", "Bonly"):
        t = arms[name].train
        assert (t.round1_weight, t.hole_offset_first_weight, t.hole_offset_weight) == (0.25, 0.0, 1.0)
    assert (m.model.hypothesis_source, m.model.hypothesis_candidates, m.model.reread_values) == ("draws", 9, True)
    assert m.model.reread_forward_model and m.model.clearance_state and m.model.clearance_prior_every == 3
    assert m.model.clearance_prior_mm == [0.17, 0.95] and arms["Mwide"].model.clearance_prior_mm == [0.17, 1.50]
    model_diff = {name: {f for f in vars(m.model) if getattr(m.model, f) != getattr(cfg.model, f)} for name, cfg in arms.items()}
    assert model_diff["Mwide"] == {"clearance_prior_mm"}
    for name, second in (("O4", "score"), ("O4b", "late_fusion"), ("shared_read", "shared_read")):
        assert model_diff[name] == {"reread_values", "second_pass"} and arms[name].model.second_pass == second
    for name in ("O1", "O2", "O3", "O5", "Bonly"):  # no prior, no clearance state (section 5)
        assert not arms[name].model.clearance_state and arms[name].model.hypothesis_source == "modes"
    assert arms["O2"].model.second_pass == "recurrent" and arms["O2"].model.recurrent_loops == 8
    assert (arms["O3"].model.rounds, arms["O3"].model.core_layers) == (1, 66)
    assert (arms["O5"].model.rounds, arms["O5"].model.dropout) == (1, 0.1)
    assert arms["O1"].model.rounds == 1 and arms["Bonly"].train.history_after_phase_occurrence == 2


@pytest.mark.parametrize("switches", [{"rounds": 1}, {"second_pass": "recurrent", "recurrent_loops": 3}, {}])
def test_clearance_readout_is_supervised_and_feeds_nothing(switches) -> None:
    """Prior-free clearance readout for the V5 controls (lead 2026-12-12): a clearance head normalized by
    the training range, supervised like M's, that changes no other output and needs no prior."""
    off = _config(**switches)
    on = _config(clearance_readout_mm=[0.245, 0.57], **switches)
    plain, readout = RCHPFN(off.model).eval(), RCHPFN(on.model).eval()
    missing = readout.load_state_dict(plain.state_dict(), strict=False)
    assert set(missing.missing_keys) == {"graph.clearance.weight", "graph.clearance.bias"} and not missing.unexpected_keys
    evidence, targets = _clearance_targets(on)
    with torch.no_grad():
        a, b = plain(evidence, targets.future_actions), readout(evidence, targets.future_actions)
    for side in ("first", "final"):  # every other output bitwise unchanged
        for name in ("logits", "mean", "diagonal", "factor", "change_logits", "contact_logits"):
            torch.testing.assert_close(getattr(getattr(a, side), name), getattr(getattr(b, side), name), rtol=0, atol=0)
    assert a.final.clearance_mean is None and b.final.clearance_mean.shape == b.final.logits.shape
    with torch.no_grad():  # the chart is the training range: a zero head reads its centre
        readout.graph.clearance.weight.zero_()
        readout.graph.clearance.bias.zero_()
        centred = readout(evidence, targets.future_actions).final.clearance_mean
    torch.testing.assert_close(centred, torch.full_like(centred, (0.245 + 0.57) / 2))
    with torch.no_grad():  # linear chart, no bound (reviewer ③): the readout extrapolates on both sides
        readout.graph.clearance.bias[0] = 2.0
        above = readout(evidence, targets.future_actions).final.clearance_mean
        readout.graph.clearance.bias[0] = -2.0
        below = readout(evidence, targets.future_actions).final.clearance_mean
    half = (0.57 - 0.245) / 2
    torch.testing.assert_close(above, torch.full_like(above, 0.57 + half))  # 0.7325 mm, above the range
    torch.testing.assert_close(below, torch.full_like(below, 0.245 - half))  # 0.0825 mm, below it
    readout.train()
    readout.graph.clearance.reset_parameters()
    loss, metrics = ResearchLoss(on)(readout(evidence, targets.future_actions), evidence, targets)
    assert metrics["clearance_labels"] == 1 and metrics["clearance_nll"] != 0
    loss.backward()
    assert readout.graph.clearance.weight.grad.abs().sum() > 0
    assert "clearance_nll" not in ResearchLoss(off)(plain.train()(evidence, targets.future_actions), evidence, targets)[1]


def test_clearance_readout_switch_is_validated() -> None:
    for bad, match in (([0.5, 0.2], "clearance_readout_mm must be"), ([0.2], "clearance_readout_mm must be")):
        with pytest.raises(ValueError, match=match):
            config_from_dict({"model": {"clearance_readout_mm": bad}})
    with pytest.raises(ValueError, match="without clearance_state"):
        config_from_dict({"model": {"clearance_readout_mm": [0.2, 0.5], "clearance_state": True,
                                    "hypothesis_source": "draws"}})
    with pytest.raises(ValueError, match="without clearance_state"):
        config_from_dict({"model": {"clearance_readout_mm": [0.2, 0.5], "hypothesis_source": "draws"}})


def test_o5_dropout_forwards_are_seeded_by_the_candidate_seed() -> None:
    """O5 evaluation (scripts/mainline_eval.py --k-mode forwards): the dropout masks of the K forwards
    are fixed by --candidate-seed, so a seed reproduces its result exactly; another seed differs; the
    model is back in evaluation mode afterwards."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("mainline_eval", REPO_ROOT / "scripts" / "mainline_eval.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    cfg = _config(rounds=1, dropout=0.1)
    model = RCHPFN(cfg.model).eval()
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    assert evaluator.k_settings(cfg, [1, 3], [0, 1], "forwards") == ("forwards", [0, 1], None)
    with torch.no_grad():
        runs = [evaluator._k_forward(model, evidence, targets, "forwards", 3, seed, None) for seed in (0, 0, 1)]
    assert not model.training
    for a, b in zip(runs[0], runs[1]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert runs[0][1].shape[0] == 3 * cfg.model.modes and not torch.allclose(runs[0][1], runs[2][1])
    with pytest.raises(ValueError, match="dropout"):
        evaluator.k_settings(_config(rounds=1), [3], [0], "forwards")


def _draws_ab(**model):
    return _config(hypothesis_source="draws", reread_forward_model=True, reread_values=True, hypothesis_candidates=5, **model)


def test_per_candidate_supervision_is_off_by_default_and_adds_one_term() -> None:
    """method 2026-12-12 (方案-第二遍不跟随候选.md change 2): off by default (no new term, the same total);
    on, the total grows by exactly weight * per_candidate_nll and the model still trains."""
    cfg = _draws_ab()
    assert cfg.train.per_candidate_weight == 0.0
    model = RCHPFN(cfg.model).train()
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    out = model(evidence, targets.future_actions)
    base, metrics = ResearchLoss(cfg)(out, evidence, targets)
    assert "per_candidate_nll" not in metrics
    on = replace(cfg, train=replace(cfg.train, per_candidate_weight=0.7))
    on.validate()
    loss, metrics_on = ResearchLoss(on)(out, evidence, targets)
    assert float(loss.detach()) == pytest.approx(float(base.detach()) + 0.7 * metrics_on["per_candidate_nll"], rel=1e-6)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    for module in (model.hypothesis_state, model.conditioner):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_per_candidate_supervision_sends_component_k_the_gradient_weighted_by_candidate_k() -> None:
    """The gradient on final component k is exactly a_k times the gradient of component k's own
    target score, a_k set by candidate k's distance to the truth; moving the near-truth candidate
    from slot j to slot j' moves the gradient from component j to j'. The mixture score's gradient
    does not depend on the candidates at all (the cause of the collapse)."""
    from rch_pfn.losses import (
        _component_log_prob,
        _target_alternatives,
        aligned_pose_targets,
        candidate_assignment,
        match_entities,
        per_candidate_nll,
        state_nll,
    )

    cfg = _draws_ab()
    model = RCHPFN(cfg.model).eval()
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    out = model(evidence, targets.future_actions)
    final, k = out.final, out.hypotheses.shape[1]
    matches = match_entities(out, evidence, targets, cfg.model)
    values, valid = aligned_pose_targets(targets, matches, cfg.model)
    count = valid[0].sum()
    alternatives = _target_alternatives(values, valid, 0, *matches[0], targets, cfg.model)
    component = _component_log_prob(final, 0, alternatives, valid[0])
    own = [torch.autograd.grad(-component[c] / count, final.mean, retain_graph=True)[0][0, c] for c in range(k)]
    mixture_grad = torch.autograd.grad(state_nll(final, targets, matches, cfg.model)[0], final.mean, retain_graph=True)[0]
    for j in (1, k - 1):
        hyp = out.hypotheses.clone()
        hyp[0, j] = torch.where(valid[0], values[0], hyp[0, j])  # candidate j sits on the truth
        for temperature in (0.5, 0.1):
            weight = candidate_assignment(hyp[0], alternatives, valid[0], temperature)
            assert int(weight.argmax()) == j
            grad = torch.autograd.grad(per_candidate_nll(final, hyp, targets, matches, cfg.model, temperature), final.mean,
                                       retain_graph=True)[0]
            for c in range(k):  # exact attribution: component c only hears candidate c's weight
                torch.testing.assert_close(grad[0, c], weight[c] * own[c], rtol=1e-5, atol=1e-7)
        # sharp assignment: the near-truth candidate's component gets the gradient
        norms = grad[0].flatten(1).norm(dim=1)
        assert int(norms.argmax()) == j
        assert norms[j] > 5 * torch.cat([norms[:j], norms[j + 1:]]).max()
        torch.testing.assert_close(
            torch.autograd.grad(state_nll(final, targets, matches, cfg.model)[0], final.mean, retain_graph=True)[0], mixture_grad,
            rtol=0, atol=0,
        )


def test_per_candidate_supervision_needs_one_decoded_candidate_per_component() -> None:
    def on(cfg, **train):
        return replace(cfg, train=replace(cfg.train, per_candidate_weight=1.0, **train))

    on(_draws_ab()).validate()
    on(_config(hypothesis_source="draws", reread_forward_model=True, second_pass="late_fusion")).validate()
    for bad in (_config(), _config(second_pass="recurrent")):
        with pytest.raises(ValueError, match="per_candidate_weight needs"):
            on(bad).validate()
    with pytest.raises(ValueError, match="per_candidate_temperature"):
        on(_draws_ab(), per_candidate_temperature=0.0).validate()


@pytest.mark.parametrize("switches", [
    dict(hypothesis_source="draws", reread_forward_model=True, reread_values=True, hypothesis_candidates=5),
    dict(hypothesis_source="draws", reread_forward_model=True, second_pass="late_fusion", hypothesis_candidates=5),
])
def test_anchored_second_pass_adds_the_decoder_output_to_each_candidate(switches) -> None:
    """method 2026-12-12 change 1 (M and, reviewer, O4b with the same decoding): with the same weights,
    the anchored model's component k pose is exactly candidate k + the plain model's decoded pose;
    weights, covariances and everything else are unchanged, no parameter is added, default off."""
    plain_cfg = _config(**switches)
    assert plain_cfg.model.second_pass_anchor is False
    anchor_cfg = _config(second_pass_anchor=True, **switches)
    anchor_cfg.validate()
    torch.manual_seed(0)
    plain = RCHPFN(plain_cfg.model).eval()
    anchored = RCHPFN(anchor_cfg.model).eval()
    anchored.load_state_dict(plain.state_dict())  # strict: the same parameters
    evidence, targets = evidence_and_targets(plain_cfg.model, cameras=False)
    for seed, k in ((0, None), (2, 9)):
        a = plain(evidence, targets.future_actions, candidates=k, candidate_seed=seed)
        b = anchored(evidence, targets.future_actions, candidates=k, candidate_seed=seed)
        torch.testing.assert_close(b.final.mean, a.hypotheses + a.final.mean, rtol=0, atol=0)
        torch.testing.assert_close(b.hypotheses, a.hypotheses, rtol=0, atol=0)
        for name in ("logits", "diagonal", "factor"):
            torch.testing.assert_close(getattr(b.final, name), getattr(a.final, name), rtol=0, atol=0)
        torch.testing.assert_close(b.first.mean, a.first.mean, rtol=0, atol=0)
    # training: the candidate is detached, the correction carries the gradient
    anchored.train()
    out = anchored(evidence, targets.future_actions)
    loss, _ = ResearchLoss(anchor_cfg)(out, evidence, targets)
    loss.backward()
    assert torch.isfinite(loss) and not out.hypotheses.requires_grad
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in anchored.graph.parameters())


def test_anchored_second_pass_needs_drawn_candidates_decoded_per_component() -> None:
    for bad in (dict(), dict(second_pass="recurrent"), dict(hypothesis_source="draws", hypothesis_candidates=5, rounds=1),
                dict(hypothesis_source="draws", reread_forward_model=True, second_pass="score")):
        with pytest.raises(ValueError, match="second_pass_anchor needs"):
            _config(second_pass_anchor=True, **bad).validate()


def test_per_candidate_switch_is_shared_by_every_arm_with_drawn_candidates() -> None:
    """Reviewer 2026-12-12: M, Mwide, O4b, shared_read, O4 share the switch; on O4/shared_read the
    components are the detached candidates, so the term is a constant without any gradient."""
    for second_pass in ("score", "shared_read"):
        cfg = _config(hypothesis_source="draws", reread_forward_model=True, second_pass=second_pass, hypothesis_candidates=5)
        on = replace(cfg, train=replace(cfg.train, per_candidate_weight=1.0))
        on.validate()
        model = RCHPFN(cfg.model).train()
        evidence, targets = evidence_and_targets(cfg.model, cameras=False)
        out = model(evidence, targets.future_actions)
        base, _ = ResearchLoss(cfg)(out, evidence, targets)
        loss, metrics = ResearchLoss(on)(out, evidence, targets)
        grads = [torch.autograd.grad(x, list(model.parameters()), retain_graph=True, allow_unused=True) for x in (base, loss)]
        for g0, g1 in zip(*grads):
            assert (g0 is None) == (g1 is None)
            if g0 is not None:
                torch.testing.assert_close(g0, g1, rtol=1e-5, atol=1e-7)
        assert "per_candidate_nll" in metrics


@pytest.mark.parametrize("second_pass,moves", [("score", False), ("shared_read", False), ("late_fusion", True), ("hypothesis", True)])
def test_which_arms_move_positions_in_the_final_pass(second_pass, moves) -> None:
    """Revision 4 rule (reviewer): the final pass of O4 (score) and shared_read cannot move a position
    (their final poses are the detached candidates), so their first pass carries the position loss
    at weight 1.0; O4b (late_fusion) and M (hypothesis) decode positions through the graph decoder.
    O5 has one pass, whose final IS its first (weight 1.0 already)."""
    switches = dict(hypothesis_source="draws", reread_forward_model=True, second_pass=second_pass, hypothesis_candidates=5)
    if second_pass == "hypothesis":
        switches["reread_values"] = True
    cfg = _config(**switches)
    model = RCHPFN(cfg.model).train()
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    out = model(evidence, targets.future_actions)
    assert out.final.mean.requires_grad is moves
    grads = torch.autograd.grad(out.final.mean.sum(), list(model.parameters()), allow_unused=True) if moves else []
    assert not moves or any(g is not None and g.abs().sum() > 0 for g in grads)
