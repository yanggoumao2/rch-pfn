"""V5 revision 10, section 6: test whitelist and the automatic unblinding check (design2 2026-12-13; DRAFT).

Target place: scripts/p_layer_v3/v5_unblind_check.py, with configs/labutopia/v5/test_whitelist.txt.

  python scripts/p_layer_v3/v5_unblind_check.py [--root P]      # exit 0 = all conditions hold, else 3 + reasons

1. Whitelist (revision 10 section 1.1): only the 23 trained O-arm runs (O1/O2/O3/Bonly s0-s4, O5 s0-s2) may be
   scored on the test splits. require_whitelisted(checkpoint, split) is called by scripts/mainline_eval.py
   before it reads anything; a run outside the list is refused on test_system / test_composition (any spelling),
   val and the dev set are untouched. The whitelist file must equal the frozen list byte for byte.
2. Unblinding check (sections 1.3 and 5), fail closed, every reason reported:
   - O1 has >= 4 trained seeds (best.pt, summary.json and "train exit=0" in logs/mainline/v5/<run>.log);
     REGISTERED_MISSING can NOT make up for a missing O1 seed;
   - every other whitelisted run is trained or listed in REGISTERED_MISSING with a reason;
   - the 21 registered runs that are not trained in V5 (M, Mwide, O4, O4b, shared_read) are all listed in
     REGISTERED_MISSING with a reason; REGISTERED_MISSING names no unknown run;
   - logs/mainline/v5/sample-size.json exists (existence only: the file is never opened, information isolation);
   - on the workstation: 预注册.md sha256 29c7aca1..., 预注册-更正1-2.md 5c88b2a9..., revision 10 5525fab1...,
     revision 10 addendum 1 94b12773... (main 0155ab7), addendum 2 c3b45f91... (main b3b256d), and the b_hat
     files (addendum 1 item 5; main edf87a2: reports/mainline/V5/bhat/geometry-bias-prediction.json and
     scripts/newM/geometry_bias.py, geometry_bias_v1b.py, physics_forward.py); an entry whose sha is not
     registered yet (PENDING) always fails; and the friction-strata table (revision 10 section 5, 344d5bb1...); the b_hat effective-clearance sensitivity files (main f6bbb12: notes, rest-0.15 output, script; report only);
   - the whitelist file is the frozen list.
   It never creates UNBLIND_TEST and never evaluates; the added-groups condition stays in mainline_v5.sh
   (it reads sample-size.json, which this check does not).
Run directories must be real directories (never symlinks), as scripts/mainline_v5.sh requires.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ARMS_5 = ("O1", "O2", "O3", "Bonly")
WHITELIST = tuple([f"V5-{a}-s{s}" for a in ARMS_5 for s in range(5)] + [f"V5-O5-s{s}" for s in range(3)])
NOT_TRAINED = tuple([f"V5-{a}-s{s}" for a in ("M", "O4", "O4b") for s in range(5)]
                    + [f"V5-{a}-s{s}" for a in ("Mwide", "shared_read") for s in range(3)])
O1_MIN_SEEDS = 4
TEST_SPLITS = frozenset({"test_system", "test_composition", "test-system", "test-composition"})
PENDING = ""  # a registered file whose sha256 is not filled in yet: the check always fails on it
SHA = {  # revision 10 section 5 (workstation files)
    "reports/mainline/V5/预注册.md": "29c7aca16cfe583e7cc7c50812a692988f2a72a4286370e312fdd671730768c7",
    "reports/mainline/V5/预注册-更正1-2.md": "5c88b2a908aaa5ac75a46e72b274b24e3b9fc380203a2a5b4806731277d31db9",
    "reports/mainline/V5/修订10-O臂揭盲与范围外判据.md": "5525fab17ddbbf35e9ff268ffdda65d78e75ec99b4c9af5025d489fe3fcdf8d8",
    # method 2026-12-13 (addendum 1 section 4): the two addenda as committed on main, copied unchanged to the workstation
    "reports/mainline/V5/修订10-追加1-1b降为只报告.md": "94b12773dad25cca2b47be19fd9a96408f7f024e25e7d79ac2b03186a9874eb1",
    "reports/mainline/V5/修订10-追加2-O1矩与查询时刻.md": "c3b45f91acbf4e46b2678e7901d91f59fdf80e7df17a4e61f3d1a610b949c91a",
    # friction strata (revision 10 section 5 line 141; weights of criterion 1a). If n* asks for added groups,
    # the weights are recomputed per lines 61-62 (lead's ruling): set PENDING, then the new sha, before unblinding
    "logs/team-20261212/design/rev10/friction-strata.json": "344d5bb1844c356820b9cdf3e270fbf7e7449342364c12d22113870e0bc35a3f",
    # b_hat (revision 10 sections 1.3.4 and 5, addendum 1 item 5), main edf87a2: the 255-episode output, the code
    # that produced it, the added-groups version and the forward. If n* asks for added groups, the output line is
    # replaced by the combined file's sha before unblinding (reports/mainline/V5/bhat/说明.md section 6)
    "reports/mainline/V5/bhat/geometry-bias-prediction.json": "3f6d3d88d5b09812771d620296d521e60e1335075e7111d55c19361810cda21b",
    "scripts/newM/geometry_bias.py": "0bfef989c9cc26c5a3978c5ee190a4d14700f3e1828f50b082ba6c0b5dc6dc53",
    "scripts/newM/geometry_bias_v1b.py": "e7e20fe30cb3c0c40c6bc8a9415635bea3b3c03f4ef67e2af746b26612a43950",
    "scripts/newM/physics_forward.py": "16b730af6a1673c426cf79271768a8b008be69304169409cb1ff67515a80bbcd",
    # b_hat effective-clearance sensitivity (report only, no criterion; lead 12-13, main f6bbb12): only checks
    # that the registered files are unchanged
    "reports/mainline/V5/bhat/有效间隙敏感度.md": "1d8d2cd4709a7b3b06d08f541c673847f0f46e4c717befa2a10c04d67f7f0239",
    "reports/mainline/V5/bhat/sensitivity/bhat-eff-rest0.15.json": "bdbcd945d32374e0efd9c0cee732e8f36b529097c0af978f5fc010cba7b921b8",
    "scripts/newM/bhat_eff_sens.py": "c61475ed454d40ad927aa2524fd7188ed1f7cb649130cb584cc4accae351b2c3",
}
WHITELIST_FILE = "configs/labutopia/v5/test_whitelist.txt"
RUNS, LOG = "runs/mainline", "logs/mainline/v5"
_RUN = re.compile(r"^V5-[A-Za-z_0-9]+-s\d+$")
assert len(WHITELIST) == 23 and len(NOT_TRAINED) == 21 and not set(WHITELIST) & set(NOT_TRAINED)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"


def whitelist_text() -> str:
    return "".join(r + "\n" for r in WHITELIST)


def whitelist_problems(root: Path) -> list[str]:
    f = root / WHITELIST_FILE
    if not f.is_file():
        return [f"{WHITELIST_FILE} missing"]
    if f.read_text(encoding="utf-8") != whitelist_text():
        return [f"{WHITELIST_FILE} differs from the frozen 23-run list"]
    return []


def require_whitelisted(checkpoint: Path, split: str, root: Path | None = None) -> None:
    """Raise SystemExit unless split is not a test split or the checkpoint's run is whitelisted."""
    if split not in TEST_SPLITS:
        return
    root = REPO_ROOT if root is None else root
    bad = whitelist_problems(root)
    if bad:
        raise SystemExit("refusing test evaluation: " + "; ".join(bad))
    run_dir = Path(checkpoint).parent
    name = run_dir.name
    if run_dir.is_symlink() or Path(checkpoint).is_symlink():
        raise SystemExit(f"refusing test evaluation: {run_dir} or its checkpoint is a symlink")
    if name not in WHITELIST or run_dir.resolve().name != name:
        raise SystemExit(f"refusing test evaluation: run {name!r} is not in the revision-10 whitelist")


def registered_missing(root: Path) -> tuple[dict[str, str], list[str]]:
    """REGISTERED_MISSING lines: '<run> <reason>' (blank lines and '#' comments ignored)."""
    f = root / LOG / "REGISTERED_MISSING"
    entries, problems = {}, []
    if not f.is_file():
        return entries, problems
    for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        run, _, reason = line.partition(" ")
        if not _RUN.match(run) or run not in WHITELIST + NOT_TRAINED:
            problems.append(f"REGISTERED_MISSING line {n}: unknown run {run!r}")
        elif not reason.strip():
            problems.append(f"REGISTERED_MISSING line {n}: {run} has no reason")
        else:
            entries[run] = reason.strip()
    return entries, problems


def trained(root: Path, run: str) -> bool:
    d = root / RUNS / run
    log = root / LOG / f"{run}.log"
    if not d.is_dir() or d.is_symlink():
        return False
    return ((d / "best.pt").is_file() and (d / "summary.json").is_file() and log.is_file()
            and "train exit=0" in log.read_text(encoding="utf-8", errors="replace"))


def check(root: Path | None = None) -> list[str]:
    """All reasons the test set may NOT be unblinded; empty list = every condition holds."""
    root = REPO_ROOT if root is None else Path(root)
    problems = whitelist_problems(root)
    missing, bad = registered_missing(root)
    problems += bad
    o1 = [r for r in WHITELIST if r.startswith("V5-O1-") and trained(root, r)]
    if len(o1) < O1_MIN_SEEDS:
        problems.append(f"O1 has {len(o1)} trained seeds, needs >= {O1_MIN_SEEDS} (REGISTERED_MISSING does not count)")
    for r in WHITELIST:
        if r.startswith("V5-O1-"):
            continue
        if not trained(root, r) and r not in missing:
            problems.append(f"{r} neither trained nor in REGISTERED_MISSING with a reason")
    for r in NOT_TRAINED:
        if r not in missing:
            problems.append(f"{r} (not trained in V5) is not listed in REGISTERED_MISSING with a reason")
    if not (root / LOG / "sample-size.json").is_file():  # existence only; never opened
        problems.append("sample-size.json (n*) does not exist")
    for rel, want in SHA.items():
        if want == PENDING:
            problems.append(f"{rel} sha256 not registered yet (PENDING)")
            continue
        got = _sha(root / rel)
        if got != want:
            problems.append(f"{rel} sha256 {got[:16]}, registered {want[:16]}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    a = ap.parse_args()
    problems = check(a.root)
    for p in problems:
        print("NOT UNBLINDED:", p)
    if problems:
        sys.exit(3)
    print("unblinding conditions of revision 10 hold (UNBLIND_TEST is created by the lead, not here)")


if __name__ == "__main__":
    main()
