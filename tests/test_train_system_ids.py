"""train.train_system_ids: an explicit training-system list (v4 scaling curve, 2026-12-12)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from rch_pfn.config import load_config
from rch_pfn.runner import subsample_training

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "labutopia" / "v4" / "sim_force.yaml"
RECORDS = [{"system_id": f"s{s}", "episode_id": f"e{r:02d}-q{q:03d}"} for s in range(4) for r in range(3) for q in (0, 50)]


def _with(**train):
    cfg = load_config(CONFIG)
    return replace(cfg, train=replace(cfg.train, **train))


def test_explicit_ids_keep_exactly_those_systems_with_all_their_runs():
    data = SimpleNamespace(records=list(RECORDS))
    chosen = subsample_training(data, _with(train_system_ids=["s3", "s1"]))
    assert sorted(chosen["selection"]) == ["s1", "s3"] and chosen["runs"] == 6
    assert {r["system_id"] for r in data.records} == {"s1", "s3"} and len(data.records) == 12


def test_unknown_id_is_an_error_and_ids_exclude_a_system_count():
    with pytest.raises(ValueError, match="not in the training split"):
        subsample_training(SimpleNamespace(records=list(RECORDS)), _with(train_system_ids=["s9"]))
    with pytest.raises(ValueError):
        _with(train_system_ids=["s1"], train_systems=2).validate()


def test_default_is_unchanged():
    cfg = load_config(CONFIG)
    assert cfg.train.train_system_ids == []
    assert subsample_training(SimpleNamespace(records=list(RECORDS)), cfg) is None
