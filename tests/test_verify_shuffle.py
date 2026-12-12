"""Revision 8 mechanism test (a): verification shuffle (scripts/p_layer_v3/verify_shuffle.py). Reviewer
ruling 裁定-检验a打乱什么.md: re-order the forward model's predicted evidence over the candidates by a
derangement; everything else is recomputed by the unchanged model code. Small synthetic models only."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from fixtures import evidence_and_targets, smoke_config

from rch_pfn.model import RCHPFN

REPO_ROOT = Path(__file__).resolve().parents[1]
PLV3 = REPO_ROOT / "scripts" / "p_layer_v3"
ARMS = {"M": {"reread_values": True}, "O4b": {"second_pass": "late_fusion"}, "O4": {"second_pass": "score"}}


@pytest.fixture(scope="module")
def vs():
    sys.path[:0] = [str(PLV3), str(PLV3.parent)]
    spec = importlib.util.spec_from_file_location("verify_shuffle", PLV3 / "verify_shuffle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(arm: str, k: int = 6):
    cfg = smoke_config()
    cfg = replace(cfg, model=replace(cfg.model, vision=False, hypothesis_source="draws", reread_forward_model=True,
                                     hypothesis_candidates=k, **ARMS[arm]))
    cfg.validate()
    torch.manual_seed(5)
    model = RCHPFN(cfg.model).eval()
    with torch.no_grad():
        model.fit_scale.fill_(1.0)
        if cfg.model.reread_values:
            model.conditioner.values.weight.normal_(0, 0.1)  # open the values channel (it starts closed)
    evidence, targets = evidence_and_targets(cfg.model, cameras=False)
    return model, evidence, targets, evidence.actions.shape[0], k


def _shift(b: int, k: int, s: int = 1) -> torch.Tensor:
    return ((torch.arange(k) + s) % k).expand(b, -1).clone()  # a derangement for 0 < s < k


def _mixture_mean(out) -> torch.Tensor:
    return (out.final.weights[..., None, None] * out.final.mean).sum(1)


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_identity_order_changes_nothing(vs, arm) -> None:
    model, ev, tg, b, k = _model(arm)
    with torch.no_grad():
        base = model(ev, tg.future_actions)
        hook = vs.VerificationShuffle(model)
        hook.perm = torch.arange(k).expand(b, -1).clone()
        same = model(ev, tg.future_actions)
        hook.remove()
        after = model(ev, tg.future_actions)
    for out in (same, after):
        for name in ("mean", "logits", "diagonal", "factor"):
            torch.testing.assert_close(getattr(out.final, name), getattr(base.final, name), rtol=0, atol=0)
    assert "predict_evidence" not in vars(model.conditioner)  # remove() restored the class method


def test_m_full_relabel_is_a_no_op_but_the_verification_shuffle_is_not(vs) -> None:
    """Permuting tokens, error (fit), delta and read_bias together only renumbers whole candidates: the
    mixture is unchanged (delta = 0). The hook keeps each candidate and swaps only its verification, so
    the answer moves (this is what makes test (a) able to fail or pass)."""
    model, ev, tg, b, k = _model("M")
    perm = _shift(b, k, 2)
    rows = torch.arange(b)[:, None]

    def relabel(_m, _args, out):
        delta, bias, error, tokens = out
        return delta[rows, perm], bias[rows, perm], error[rows, perm], tokens[rows, perm]

    with torch.no_grad():
        base = model(ev, tg.future_actions)
        handle = model.conditioner.register_forward_hook(relabel)
        relabelled = model(ev, tg.future_actions)
        handle.remove()
        hook = vs.VerificationShuffle(model)
        hook.perm = perm
        shuffled = model(ev, tg.future_actions)
        hook.remove()
    torch.testing.assert_close(_mixture_mean(relabelled), _mixture_mean(base), rtol=0, atol=1e-5)
    torch.testing.assert_close(relabelled.final.mean, base.final.mean[rows, perm], rtol=0, atol=1e-6)
    assert (_mixture_mean(shuffled) - _mixture_mean(base)).abs().max() > 1e-4
    torch.testing.assert_close(shuffled.hypotheses, base.hypotheses, rtol=0, atol=0)  # candidates stay
    torch.testing.assert_close(shuffled.first.mean, base.first.mean, rtol=0, atol=0)


def test_o4_weights_follow_the_swapped_fit_and_nothing_else_moves(vs) -> None:
    model, ev, tg, b, k = _model("O4")
    perm = _shift(b, k, 3)
    with torch.no_grad():
        base = model(ev, tg.future_actions)
        hook = vs.VerificationShuffle(model)
        hook.perm = perm
        shuffled = model(ev, tg.future_actions)
        hook.remove()
    torch.testing.assert_close(shuffled.final.logits, base.final.logits[torch.arange(b)[:, None], perm], rtol=0, atol=1e-6)
    for name in ("mean", "diagonal", "factor"):
        torch.testing.assert_close(getattr(shuffled.final, name), getattr(base.final, name), rtol=0, atol=0)


def test_o4b_reads_stay_blind_and_the_residual_summary_is_swapped(vs) -> None:
    model, ev, tg, b, k = _model("O4b")
    perm = _shift(b, k, 1)
    reads, fused = [], []
    hooks = [model.core.register_forward_hook(lambda _m, _a, out: reads.append(out.clone())),
             model.late_fuse.register_forward_pre_hook(lambda _m, args: fused.append(args[0][..., -4:].clone()))]
    with torch.no_grad():
        base = model(ev, tg.future_actions)
        hook = vs.VerificationShuffle(model)
        hook.perm = perm
        shuffled = model(ev, tg.future_actions)
        hook.remove()
    for h in hooks:
        h.remove()
    half = len(reads) // 2
    for a, c in zip(reads[:half], reads[half:]):
        torch.testing.assert_close(a, c, rtol=0, atol=0)  # every read identical
    torch.testing.assert_close(fused[1], fused[0][torch.arange(b)[:, None], perm], rtol=0, atol=1e-6)
    assert not torch.allclose(shuffled.final.logits, base.final.logits)


def test_hook_refuses_arms_without_verification_and_bad_orders(vs) -> None:
    for switches in ({"second_pass": "recurrent"}, {}, {"hypothesis_source": "draws"}):
        cfg = smoke_config()
        cfg = replace(cfg, model=replace(cfg.model, vision=False, **switches))
        with pytest.raises(ValueError, match="verification shuffle needs"):
            vs.VerificationShuffle(RCHPFN(cfg.model))
    model, ev, tg, b, k = _model("M")
    hook = vs.VerificationShuffle(model)
    with torch.no_grad():
        hook.perm = torch.zeros(b, k, dtype=torch.long)
        with pytest.raises(ValueError, match="permutation"):
            model(ev, tg.future_actions)
        hook.perm = _shift(b, k + 1)
        with pytest.raises(ValueError, match="shape"):
            model(ev, tg.future_actions)
    hook.remove()


def test_derangements_have_no_fixed_point_and_are_fixed_per_record(vs) -> None:
    assert (vs.RULE["perm_seed"], vs.RULE["repeats"]) == (20261213, 10)
    keys = ["sys-a/e01-q000@0.000", "sys-b/e01-q000@0.000", "sys-a/e02-q003@-0.500"]
    d = vs.derangements(keys, 9)
    assert d.shape == (10, 3, 9) and d.dtype == torch.long
    assert torch.equal(d.sort(-1).values, torch.arange(9).expand(10, 3, -1))
    assert not bool((d == torch.arange(9)).any())  # no candidate keeps its own verification
    torch.testing.assert_close(vs.derangements(keys[::-1], 9), d.flip(1), rtol=0, atol=0)
    torch.testing.assert_close(vs.derangements(keys[1:2], 9)[:, 0], d[:, 1], rtol=0, atol=0)
    assert not torch.equal(d[:, 0], d[:, 1])
    assert not torch.equal(vs.derangements(keys, 9, seed=1), d)


def test_guards_refuse_the_test_set_before_unblinding_and_any_second_run(vs, tmp_path) -> None:
    assert vs.unblind_guard("test-ood", tmp_path) is not None
    assert vs.unblind_guard("val", tmp_path) is None
    (tmp_path / "UNBLIND_TEST").write_text("")
    assert vs.unblind_guard("test-ood", tmp_path) is None
    out = tmp_path / "rows.jsonl"
    assert vs.once_guard(out) is None
    out.write_text("")
    assert "already exists" in vs.once_guard(out)


def _rows(n_sys: int, per_sys: int, rel: float, seeds=("s0", "s1"), fams=("f", "g")):
    rows = []
    for seed in seeds:
        for fam in fams:
            for s in range(n_sys):
                for e in range(per_sys):
                    e0 = 1.0 + 0.1 * e
                    rows.append({"seed_tag": seed, "family": fam, "system_id": f"v5-fam-{fam}-t{s:02d}",
                                 "episode_id": f"e{e:02d}", "query_fraction": 0.0, "error": e0,
                                 "error_shuffled": [e0 * (1 + rel + 0.01 * ((s + e) % 3 - 1))] * 10})
    return rows


@pytest.mark.parametrize("rel, episodes, expected", [(0.2, 120, "PASS"), (0.05, 120, "FAIL"), (0.2, 60, "CANNOT_JUDGE")])
def test_verdict_applies_the_ten_percent_rule(vs, rel, episodes, expected) -> None:
    table = vs.build_table(_rows(6, episodes // 12, rel), 0.0)
    out = vs.verdict(table, "judge", draws=500)
    assert out["episodes"] == episodes and out["verdict"] == expected
    assert out["delta_relative"] == pytest.approx(rel, abs=0.01)
    assert vs.verdict(table, "preview", draws=50)["verdict"] == "PREVIEW"


def test_seeds_must_cover_the_same_episodes(vs) -> None:
    rows = _rows(2, 2, 0.1)
    with pytest.raises(ValueError, match="same episodes"):
        vs.build_table(rows[:-1], 0.0)
