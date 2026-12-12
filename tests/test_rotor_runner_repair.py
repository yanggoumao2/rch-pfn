"""Rotor runner repair mode (scripts/p_layer_v3/make_rotor_runner.py --repair-mode; V5 revision 2, closed loop).

Without the option the generated runners must stay byte-identical to the reviewed builds (v4 cb59044314f037b3,
v5 97614d12c6c8d2ad). Those two checks need the pinned LabUtopia source (workstation path below, or
RCH_ROTOR_SOURCE / RCH_NOMINAL_GRASP); elsewhere they are skipped and the template checks still run.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "p_layer_v3"))
import make_rotor_runner as r  # noqa: E402

X = Path("/home/yxy/data/projects/labutopia-20261021/artifacts/p-layer-v4ext-20261211")
SOURCE = Path(os.environ.get("RCH_ROTOR_SOURCE", X / "source" / "insertion_perturbation_pilot.py"))
GRASP = Path(os.environ.get("RCH_NOMINAL_GRASP", X / "bin" / "nominal_grasp.json"))
HOLES = {"A": -45.0, "B": 45.0}


def _build(touch_mm: float, prefixes=(), repair=False) -> str:
    touches = [[touch_mm / 1000, 0.0], [-touch_mm / 1000, 0.0], [0.0, touch_mm / 1000], [0.0, -touch_mm / 1000]]
    grasp = json.loads(GRASP.read_text())["hand_to_tube"]
    return r.build(SOURCE.read_text(encoding="utf-8"), touches, 0.003, 0.011, grasp, HOLES, tuple(prefixes), repair)


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


needs_source = pytest.mark.skipif(not (SOURCE.exists() and GRASP.exists()), reason="pinned LabUtopia source not here")


@needs_source
def test_without_repair_mode_the_reviewed_runners_are_unchanged():
    assert _sha16(_build(0.8)) == "cb59044314f037b3"
    assert _sha16(_build(1.2, ("v5-",))) == "97614d12c6c8d2ad"
    assert _build(1.2, ("v5-",), repair=False) == _build(1.2, ("v5-",))


@needs_source
def test_repair_mode_only_adds_the_repair_and_drops_the_refusal():
    plain, repaired = _build(1.2, ("v5-",)), _build(1.2, ("v5-",), repair=True)
    ast.parse(repaired)
    removed = [line for line in difflib.ndiff(plain.splitlines(), repaired.splitlines()) if line.startswith("- ")]
    assert removed == ["-     if args.repair is not None:", "-         raise RuntimeError('The rotor runner has no repair mode')"]
    # the repair plan comes after the whole rotor schedule (touches at A and B, the way back to C) is planned
    assert repaired.index("insert_start = t0") < repaired.index("repair = json.loads(args.repair") \
        < repaired.index("report('probe-planned', probe=probe)")
    # inside commanded(): the schedule loop first (unchanged up to insert_start), then the repair branch
    body = repaired[repaired.index("    def commanded(t):\n        if t < 4.5:"):]
    assert body.index("for segment in probe_schedule:") < body.index("if repair is not None:") \
        < body.index("index = nominal_clear_index+")
    assert "--repair" in repaired and "'true'" in repaired


def test_template_repair_insertion_is_exact_and_refuses_to_apply_twice():
    plan = r.ROTOR_PLAN
    once = r.with_repair(plan)
    assert r.REPAIR_REFUSE not in once and once.count("if repair is not None:") == 1
    assert once.replace(r.REPAIR_PLAN, "").replace(r.REPAIR_COMMAND, "") == plan.replace(r.REPAIR_REFUSE, "")
    with pytest.raises(SystemExit):
        r.with_repair(once)
    # hole C's real frame for "true" is the full rigid motion (station and rotor), as rigid_transform in the geometry
    assert "rigid_transform = rotor_motion @ rigid_transform" in r.ROTOR_GEOMETRY
    assert "correction = (rigid_transform.copy() if frame == 'true'" in r.REPAIR_PLAN
