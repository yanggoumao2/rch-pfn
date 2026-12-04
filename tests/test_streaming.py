from dataclasses import fields, replace

import pytest
import torch
from fixtures import evidence_and_targets, smoke_config

from rch_pfn.inference import StreamingSession
from rch_pfn.model import RCHPFN


def frame(cfg, source, segment, *, padding=0):
    evidence, _ = evidence_and_targets(cfg, frames=1)
    evidence = replace(
        evidence,
        timestamps=torch.tensor([[float(source)]]),
        arrival_times=torch.tensor([[float(source)]]),
        query_time=torch.tensor([float(source)]),
        segment_ids=torch.tensor([[segment]]),
        source_ids=torch.tensor([[source]]),
        reference_version=torch.zeros(1, dtype=torch.long),
    )
    return pad_time(evidence, padding) if padding else evidence


def pad_time(record, extra):
    """Append ``extra`` unobserved frames: every time-axis field gets zeros (frame_valid false)."""
    values = {}
    for f in fields(record):
        value = getattr(record, f.name)
        if value is None:
            continue
        if f.metadata.get("nested"):
            values[f.name] = pad_time(value, extra)
        elif f.metadata.get("time"):
            values[f.name] = torch.cat([value, value.new_zeros((value.shape[0], extra, *value.shape[2:]))], 1)
    return replace(record, **values)


@pytest.fixture
def cfg():
    model = smoke_config().model
    model.max_segments = 2
    return model


def test_stable_segment_identity_survives_eviction(cfg):
    session = StreamingSession(RCHPFN(cfg))
    for source, segment in [(1, 100), (2, 101), (3, 102), (4, 102)]:
        session.append(frame(cfg, source, segment))
    assert session.evidence.segment_ids.tolist() == [[0, 1, 1]]
    assert session.evidence.source_ids.tolist() == [[2, 3, 4]]
    assert session.evidence.cameras.images.shape[1] == 3
    assert session._external_segments.tolist() == [[101, 102, 102]]


def test_padding_is_not_a_segment_and_rejected_append_is_transactional(cfg):
    session = StreamingSession(RCHPFN(cfg))
    session.append(frame(cfg, 1, 100, padding=1))
    assert session.evidence.segment_ids.tolist() == [[0]]
    before, external = session.evidence, session._external_segments.clone()
    bad = replace(frame(cfg, 2, 101), reference_version=torch.ones(1, dtype=torch.long))
    with pytest.raises(ValueError, match="reference changed"):
        session.append(bad)
    assert session.evidence is before
    torch.testing.assert_close(session._external_segments, external)
    session.append(frame(cfg, 2, 101))
    session.append(frame(cfg, 3, 102))
    assert session.evidence.source_ids.tolist() == [[2, 3]]


def test_camera_presence_cannot_change_within_a_session(cfg):
    session = StreamingSession(RCHPFN(cfg))
    session.append(frame(cfg, 1, 100))
    camera_free = replace(frame(cfg, 2, 101), cameras=None)
    with pytest.raises(ValueError, match="cameras evidence must be present"):
        session.append(camera_free)
