"""Revision 8 test (b) on the new M: scores read from the model's own per-candidate fit, synthetic data."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PLV3 = Path(__file__).resolve().parents[1] / "scripts" / "p_layer_v3"


def _load(name):
    sys.path[:0] = [str(PLV3), str(PLV3.parent)]
    spec = importlib.util.spec_from_file_location(name, PLV3 / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def nm():
    return _load("verify_score_check_newm")


@pytest.fixture(scope="module")
def vs():
    return _load("verify_score_check")


def test_scores_are_the_models_fit_negated(nm):
    s_w, s_min, r = nm.fit_scores([-1.0, -3.0, -2.0], [1.0, 0.0, 1.0])  # weights renormalised
    assert s_min == 1.0 and s_w == pytest.approx(1.5) and list(r) == [1.0, 3.0, 2.0]


def test_shift_of_fit_moves_the_score(nm):
    # unlike softmax scores, the fit is absolute: a record whose candidates all fit worse scores worse
    assert nm.fit_scores([-5.0, -6.0], [1, 1])[1] > nm.fit_scores([-1.0, -2.0], [1, 1])[1]


def test_bad_fit_is_refused(nm):
    with pytest.raises(ValueError, match="must both be"):
        nm.fit_scores([[-1.0, -2.0]], [1, 1])
    with pytest.raises(ValueError, match="non-finite"):
        nm.fit_scores([-1.0, float("nan")], [1, 1])


def test_output_without_the_field_is_refused(nm):
    with pytest.raises(SystemExit, match=nm.FIT_FIELD):
        nm.model_fit(SimpleNamespace(final=None))
    marker = object()
    assert nm.model_fit(SimpleNamespace(**{nm.FIT_FIELD: marker})) is marker


def test_guards_run_before_loading(nm, tmp_path):
    root = tmp_path / "mainline-v5dev-sim_force"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"episodes": [
        {"episode_id": "e01-q000", "split": "test_composition", "system_id": "v5-fam-f-d01"}]}))
    args = nm.argparse.Namespace(data=str(root), split="test_composition", v5_log=str(tmp_path / "nolog"),
                                 out=str(tmp_path / "o.jsonl"), checkpoint=str(tmp_path / "missing.pt"))
    with pytest.raises(SystemExit, match="before n\\*"):
        nm.run(args)
    log = tmp_path / "log"
    log.mkdir()
    (log / "UNBLIND_TEST").write_text("")
    done = tmp_path / "done.jsonl"
    done.write_text("x")
    args = nm.argparse.Namespace(data=str(tmp_path), split="test_composition", v5_log=str(log), out=str(done),
                                 checkpoint=str(tmp_path / "missing.pt"))
    with pytest.raises(SystemExit, match="evaluated once"):
        nm.run(args)
    assert done.read_text() == "x"


def test_rows_feed_the_unchanged_summary(nm, vs, tmp_path):
    # rows built from per-candidate fits go through verify_score_check.summarize unchanged
    rng = np.random.default_rng(3)
    rows = []
    for s in range(5):
        for fam in ("f", "g"):
            for e in range(60):
                err = 0.05 + 0.4 * ((e * 7919) % 60) / 60
                fit = -(err + rng.normal(0, 0.03) + rng.random(9) * 0.2)
                w = rng.random(9)
                s_w, s_min, r = nm.fit_scores(fit, w)
                rows.append({"seed_tag": f"N-s{s}", "system_id": f"v5-fam-{fam}-g{e % 6:02d}", "family": fam,
                             "episode_id": f"e{e:03d}", "query_fraction": 0.0, "error": err, "s_min": s_min,
                             "s_w": s_w, "s_base": float(rng.random())})
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "summary.json"
    vs.summarize(vs.argparse.Namespace(rows=[path], draws=200, output=out, unit="system", role="judge"))
    assert json.loads(out.read_text())["verdict"] == "PASS"
