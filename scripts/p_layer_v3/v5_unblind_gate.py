"""Unblinding gate for closed-loop planning on V5 test episodes (reviewer, red line 3, point 2; lead 2026-12-12).

Planning reads a checkpoint's beliefs on the episodes it selects. For a protocol-v5 manifest other than the
out-of-range development manifest, selecting a test split (test-system, test-composition) is allowed only
after unblinding, exactly as in scripts/mainline_v5.sh: logs/mainline/v5/UNBLIND_TEST exists and
reports/mainline/V5/预注册.md has the registered sha256. Otherwise the planner stops before it reads anything.

Fails closed: a manifest is treated as V5 if its meta says protocol v5 OR any group id starts with "v5-"; it
counts as the development manifest only if its meta says manifest out_of_range_dev AND every group id is a
dev group (v5-<family>-dNN, e.g. v5-fam-A-d01). Manifests of earlier protocols (v3, v4) are not affected.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

PREREG_SHA = "29c7aca16cfe583e7cc7c50812a692988f2a72a4286370e312fdd671730768c7"  # = scripts/mainline_v5.sh
UNBLIND = Path("logs/mainline/v5/UNBLIND_TEST")
PREREG = Path("reports/mainline/V5/预注册.md")
TEST_SPLITS = frozenset({"test-system", "test-composition"})
REPO_ROOT = Path(__file__).resolve().parents[2]
# scripts/make_system_groups_v5.py: f"v5-{family}-{'d' if dev else 'g'}{slot + 1:02d}", families "fam-<letter>"
_DEV_GROUP = re.compile(r"^v5-fam-[A-Za-z]+-d\d+$")


def needs_unblinding(manifest: dict, splits) -> bool:
    """True if planning these splits of this episodes.json reads blinded V5 test episodes."""
    selected = [e for e in manifest.get("episodes", []) if e.get("split") in TEST_SPLITS and e.get("split") in splits]
    if not selected:
        return False
    meta = manifest.get("meta") or {}
    groups = {e.get("system_group_id", "") for e in selected}
    v5 = meta.get("protocol") == "v5" or any(str(g).startswith("v5-") for g in groups)
    if not v5:
        return False
    dev = meta.get("manifest") == "out_of_range_dev" and all(_DEV_GROUP.match(str(g)) for g in groups)
    return not dev


def require_unblinded(manifest: dict, splits, root: Path | None = None) -> None:
    """Raise SystemExit unless the selection is outside the blind or the V5 test set is unblinded."""
    if not needs_unblinding(manifest, splits):
        return
    root = REPO_ROOT if root is None else root
    if not (root / UNBLIND).is_file():
        raise SystemExit(f"refusing: V5 test episodes are blinded ({root / UNBLIND} does not exist)")
    prereg = root / PREREG
    sha = hashlib.sha256(prereg.read_bytes()).hexdigest() if prereg.is_file() else "missing"
    if sha != PREREG_SHA:
        raise SystemExit(f"refusing: {prereg} sha256 is {sha[:16]}, registered {PREREG_SHA[:16]}")
