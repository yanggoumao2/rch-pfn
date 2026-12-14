"""Touch extraction for baselines B1 / B1b (baseline role, team-20261213). Runs on HP, CPU only, read-only on
simulator logs; writes one JSON.

  python b1_extract.py --role main --layer LAYER --manifest data/system-groups-v5ae-20261213 --out main.json
  python b1_extract.py --role dev  --layer DEVLAYER --manifest data/system-groups-v5aedev-20261213 \
      --main-manifest data/system-groups-v5ae-20261213 --out dev.json
  python b1_extract.py --role test --layer LAYER --manifest data/system-groups-v5ae-20261213 \
      --frozen b1_geom.py=SHA --frozen main.json=SHA ... --out test.json        (only after unblinding)

Per episode it reuses scripts/p_layer_v3/v5_pilot_check.extract_run (the same 90-number touch reading as the
premise check and the gap sweep) and adds hole C's recorded offset (rotor_probe_analyze.load ->
mouth_offset_uv_mm["C"], the quantity mainline_eval scores), the manifest's C offset (cross-check only) and the
clearance in label units exactly as the manifest has it (radial_clearance_mm; nothing added: reviewer must-fix 1).

Split guard (decided before any data is read):
  role main  only "train" and "validation" episodes are selected; every other split (test-system,
             test-composition) is dropped from the task list before any run directory is resolved, and only
             their count is written.
  role dev   the manifest must be the out-of-range dev manifest: none of its system groups may appear in
             --main-manifest (so no main test group can come in); its rows are relabelled split "dev".
  role test  only "test-system" and "test-composition" episodes. Refused (exit before any file is read) unless
             <repo>/logs/mainline/v5/UNBLIND_TEST exists and every --frozen PATH=SHA matches (sha256 prefix); at
             least one --frozen is required. Added for the external-baseline seal (append 2), 12-14.
The gap-sweep sealed layer is never a valid --layer (refused by name).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

ALLOWED_MAIN = ("train", "validation")
ALLOWED_TEST = ("test-system", "test-composition")
UNBLIND = Path("logs/mainline/v5/UNBLIND_TEST")


def require_unblinded(repo: Path) -> None:
    """Test roles run only after the lead created the unblinding file; never created here."""
    if not (repo / UNBLIND).is_file():
        raise SystemExit(f"refused: {repo / UNBLIND} does not exist (test role runs only after unblinding)")


def check_frozen(pairs: list[str]) -> None:
    """Each PATH=SHA (sha256 prefix, >= 8 hex) must match before any test data is read."""
    if not pairs:
        raise SystemExit("refused: test role needs at least one --frozen PATH=SHA")
    for item in pairs:
        path, _, want = item.rpartition("=")
        if not path or len(want) < 8:
            raise SystemExit(f"refused: bad --frozen {item!r}")
        got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if not got.startswith(want.lower()):
            raise SystemExit(f"refused: frozen file {path} has sha {got[:16]}, sealed {want}")


def select(episodes: list[dict], role: str, main_groups: set[str] | None = None) -> tuple[list[dict], dict]:
    """Pure: which manifest episodes may be extracted. Returns (selected, counts of dropped splits)."""
    if role == "main":
        keep = [e for e in episodes if e["split"] in ALLOWED_MAIN]
        dropped = Counter(e["split"] for e in episodes if e["split"] not in ALLOWED_MAIN)
        return keep, dict(dropped)
    if role == "test":
        keep = [e for e in episodes if e["split"] in ALLOWED_TEST]
        dropped = Counter(e["split"] for e in episodes if e["split"] not in ALLOWED_TEST)
        return keep, dict(dropped)
    if role == "dev":
        if main_groups is None:
            raise ValueError("role dev needs the main manifest's system groups")
        overlap = sorted({e["system_group_id"] for e in episodes} & main_groups)
        if overlap:
            raise ValueError(f"dev manifest shares {len(overlap)} system groups with the main manifest; refusing")
        return list(episodes), {}
    raise ValueError(f"unknown role {role}")


def clearance_of(ep: dict) -> float | None:
    """Label-unit clearance, the manifest value unchanged."""
    return ep.get("radial_clearance_mm")


def check_layer(layer: Path) -> None:
    if "sealed" in str(layer).lower():
        raise ValueError("sealed layers are never read")


def task(ep: dict, layer: Path):  # pragma: no cover - HP only
    from rotor_layer_summary import resolve
    case = ep["episode_id"].lower()
    run = resolve(layer, case)
    return None if run is None else (case, str(run), ep["system_group_id"], ep["split"], ep.get("family"),
                                      ep.get("radial_clearance_mm"))


def extract_one(args: tuple) -> dict:  # pragma: no cover - HP only
    t, ep, role = args
    from rotor_probe_analyze import load
    from v5_pilot_check import extract_run, family_of, normalize_family
    try:
        row = extract_run(t)
    except Exception as exc:  # one broken run must not take the pool down (reviewer 补记 4); scored as missing
        row = {"episode": t[0], "error": f"{type(exc).__name__}: {exc}"}
    if "error" in row:  # error rows carry the keys b1_geom reads before its usable() check; normal rows untouched
        row.setdefault("split", ep["split"])
        row.setdefault("family", normalize_family(ep.get("family") or family_of(ep["system_group_id"])))
    if "error" not in row:
        base = load(Path(t[1]))
        row["c_offset_mm"] = base["mouth_offset_uv_mm"]["C"]
        row["rotor_turn_deg"] = base.get("rotor_turn_deg")
    row["manifest_c_offset_mm"] = ep["latent"]["hole_offset_uv_mm"]["C"]
    row["system_id"] = ep["system_group_id"]
    row["clearance_mm"] = clearance_of(ep)
    row.pop("finished_at", None)
    for k in ("residual_mrad", "grip_n"):  # keep floats compact
        for tt in row.get("touches", []):
            tt[k] = [round(x, 5) for x in tt[k]]
    if role == "dev":
        row["split"] = "dev"
        row["manifest_split"] = ep["split"]
    return row


def main() -> None:  # pragma: no cover - HP only
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--role", choices=("main", "dev", "test"), required=True)
    p.add_argument("--layer", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--main-manifest", type=Path)
    p.add_argument("--repo", type=Path, default=Path("/home/yxy/data/projects/rch-pfn"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frozen", action="append", default=[], help="PATH=SHA, test role only (repeatable)")
    a = p.parse_args()
    if a.role == "test":  # before anything is read
        require_unblinded(a.repo)
        check_frozen(a.frozen)
        if a.limit:
            raise SystemExit("refused: --limit is not allowed for the test role (each test episode is scored once)")
    check_layer(a.layer)
    sys.path[:0] = [str(a.repo / "scripts" / "p_layer_v3"), str(a.repo / "scripts"), str(a.repo / "src")]
    episodes = json.loads((a.manifest / "episodes.json").read_text())["episodes"]
    main_groups = None
    if a.role == "dev":
        main_groups = {e["system_group_id"] for e in json.loads((a.main_manifest / "episodes.json").read_text())["episodes"]}
    chosen, dropped = select(episodes, a.role, main_groups)
    del episodes
    if a.limit:
        chosen = chosen[: a.limit]
    tasks, missing = [], []
    for ep in chosen:
        t = task(ep, a.layer)
        (tasks.append((t, ep, a.role)) if t else missing.append(ep["episode_id"]))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(extract_one, tasks, chunksize=2))
    out = {"role": a.role, "layer": str(a.layer), "manifest": str(a.manifest), "dropped_split_counts": dropped,
           "missing": missing, "episodes": rows,
           "split_counts": dict(Counter(r.get("split") for r in rows)),
           "errors": sum("error" in r for r in rows), "pid": os.getpid()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out) + "\n")
    print(json.dumps({k: out[k] for k in ("role", "dropped_split_counts", "split_counts", "errors")}), "missing", len(missing))


if __name__ == "__main__":
    main()
