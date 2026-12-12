"""V5 control B-only (configs/labutopia/v5base/Bonly.yaml): what a B-only model sees at each query of a rotor episode.

A synthetic rotor episode with the runner's phase order (transfer rack->A, four touches at A, transfer A->B,
four touches at B, transfer B->C, then the insertion at C) is cut at every query fraction with the importer's
own cutoff (_query_cutoff_indices), then passed through the evidence window of the B-only config.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_labutopia import _import

from rch_pfn.config import load_config
from rch_pfn.data.labutopia import _PHASE_IDS, _query_cutoff_indices
from rch_pfn.runner import evidence_window

REPO_ROOT = Path(__file__).resolve().parents[1]
BONLY = REPO_ROOT / "configs" / "labutopia" / "v5base" / "Bonly.yaml"  # method base config
TOUCH = ["probe_realign", "probe_descend", "probe_descend", "probe_dwell", "probe_dwell", "probe_retreat", "probe_retreat"]
CONTACT = {"probe_descend", "probe_dwell"}


def _rotor_phases() -> tuple[list[str], list[str]]:
    """Phase per frame and the hole each frame belongs to (rack, A, AB, B, BC, C)."""
    phases, hole = ["hold"] * 2, ["rack"] * 2
    for name, seg in (("transfer", "rack"), (None, "A"), ("transfer", "AB"), (None, "B"), ("transfer", "BC")):
        rows = ["transfer"] * 3 if name else TOUCH * 4
        phases += rows
        hole += [seg] * len(rows)
    phases += ["approach"] * 2 + ["insert"] * 4 + ["seat"] * 2
    hole += ["C"] * 8
    return phases, hole


def _bonly_config(tmp_path: Path):
    """bonly.yaml on top of a stand-in O1 (v4 one pass) until the v5 O1 base exists: tests the overlay only."""
    (tmp_path / "O1.yaml").write_text(f"base: {REPO_ROOT / 'configs' / 'labutopia' / 'v4' / 'rounds1.yaml'}\n")
    (tmp_path / "bonly.yaml").write_text(BONLY.read_text())
    return load_config(tmp_path / "bonly.yaml")


def _query(evidence, phases: list[str], fraction: float):
    """The evidence an importer query at ``fraction`` (query phase insert) would give: visible frames only."""
    rows = [{"phase": p, "time": float(i)} for i, p in enumerate(phases)]
    visible, _ = _query_cutoff_indices(rows, "insert", fraction)
    n = len(visible)
    ev = evidence.select_time(torch.zeros(n, dtype=torch.long))
    rec = replace(ev.recorder, phase_ids=torch.tensor([[_PHASE_IDS[phases[i]] for i in visible]]),
                  phase_valid=torch.ones(1, n, dtype=torch.bool), trace_times=torch.zeros_like(ev.recorder.trace_times),
                  trace_valid=torch.zeros_like(ev.recorder.trace_valid))
    return replace(ev, timestamps=torch.as_tensor(np.asarray(visible)[None], dtype=ev.timestamps.dtype),
                   frame_valid=torch.ones(1, n, dtype=torch.bool), recorder=rec)


@pytest.fixture(scope="module")
def base_evidence(tmp_path_factory):
    _, dataset, _, _ = _import(tmp_path_factory.mktemp("ep"), "recorder_oracle")
    return dataset[0]


def test_config_is_o1_with_the_second_transfer_cut(tmp_path):
    cfg = _bonly_config(tmp_path)
    o1 = load_config(tmp_path / "O1.yaml")
    assert cfg.train.history_after_phase == "transfer" and cfg.train.history_after_phase_occurrence == 2
    a, b = cfg.to_dict(), o1.to_dict()
    for k in ("history_after_phase", "history_after_phase_occurrence"):
        a["train"].pop(k), b["train"].pop(k)
    assert a == b  # nothing else differs from O1


@pytest.mark.parametrize("fraction", [-0.5, -0.375, -0.25, -0.125, 0.0, 0.5, 1.0])
def test_bonly_never_sees_hole_a_and_sees_hole_b_after_it(tmp_path, base_evidence, fraction):
    cfg = _bonly_config(tmp_path)
    phases, hole = _rotor_phases()
    evidence, target = base_evidence
    query = _query(evidence, phases, fraction)
    kept = evidence_window((query, target), cfg)[0]
    frames = [int(t) for t in kept.timestamps[0].tolist()]   # timestamps = frame index in the episode
    seen_holes = [hole[i] for i in frames]
    visible = int(query.timestamps[0, -1])
    if fraction == -0.5:  # right after hole A: only the current frame, the end of A's last retreat (no contact)
        assert frames == [visible] and phases[visible] == "probe_retreat" and hole[visible] == "A"
        assert not any(phases[i] in CONTACT for i in frames)
        return
    # every later query: not one frame of the rack transfer or hole A, the A->B transfer on
    assert "A" not in seen_holes and "rack" not in seen_holes
    assert frames[0] == hole.index("AB") and frames == list(range(frames[0], visible + 1))
    b_touches = sum(1 for i in frames if hole[i] == "B" and phases[i] == "probe_dwell") // 2
    assert b_touches == {-0.375: 1, -0.25: 2, -0.125: 3}.get(fraction, 4)


def test_full_history_control_does_see_hole_a(tmp_path, base_evidence):
    """The same episode through O1 (no cut): hole A's contact frames are in, so the test above is not vacuous."""
    _bonly_config(tmp_path)
    o1 = load_config(tmp_path / "O1.yaml")
    phases, hole = _rotor_phases()
    evidence, target = base_evidence
    kept = evidence_window((_query(evidence, phases, 0.0), target), o1)[0]
    frames = [int(t) for t in kept.timestamps[0].tolist()]
    assert any(hole[i] == "A" and phases[i] in CONTACT for i in frames)
    assert np.isclose(len(frames), int(_query(evidence, phases, 0.0).frame_valid.sum()))
