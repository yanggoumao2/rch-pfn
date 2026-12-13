"""C straightening comparison: draw the episode list (pre-registration 9fb83063 section 1 with amendment 2, 10.1-10.3,
10.7 and 10.10).

  python scripts/make_c_align_cases.py --output <cases dir> [--manifest data/system-groups-v5ae-20261213] \
      --avoid-manifest data/system-groups-v5aedev-20261213 data/gap-sweep-v5-main-open-20261213 \
          data/gap-sweep-v5-touch09-open-20261213 data/gap-sweep-v5-touch06-open-20261213 \
      --avoid-cases <E5, E5pre and V6 smoke layer dirs holding cases/*.json>

Rules (fixed before any episode is generated):
  pool     the TRAINING groups (split == train) of families A-E of the V5 main manifest; nothing else of it is read
           except the seeds of its train / validation episodes (to avoid reusing one)
  liner    every case uses the 0.20 mm label-clearance sweep asset (gap sweep family sw0200, prepared.usda); the
           V5 families differ only in the bore (make_system_groups_v5.py), and the case file carries no bore, so
           the group's own friction and tube mass stay as in V5
  seed     amendment 10.1: the first 8 hex digits of SHA-256("rch-pfn C tip-vs-upright 6014eff") = 2548737385 (fixed
           here and checked; not a command-line choice)
  draws    one new stream numpy default_rng(seed); families in order A..E, per_family episodes each; within a family
           the groups in id order, in rotation; per episode rotor shift and turn and friction scale as the V5 / v4
           episode distribution (disk shift, uniform turn and friction scale, valid(), outside the held-out turn x
           friction region; the v5 config's "episodes"), then initial_pose_seed
  dedupe   amendment 10.2 / 10.7: a drawn episode whose initial_pose_seed equals one already run (the key
           (group, hole offset, seed) can only coincide when the seed does) is discarded and the SAME stream draws on
           until the family's count is full; every discard is recorded. Compared with: the V5 main manifest's train
           and validation episodes only (its test entries are skipped unread), every episode of each
           --avoid-manifest (V5 dev, the gap sweep's open parts) and every case of each --avoid-cases layer (E5, E5pre,
           V6 smoke). No sealed path is accepted (V5 test layers, gap sweep main-sealed).
  never    no selection by in-hand pose (unknown before the run) or by any outcome
Writes OUTPUT/cases/<case>.json, OUTPUT/runlist.txt ("<case> <prepared stage>"), OUTPUT/episodes.json and
OUTPUT/sha256.txt. Case ids start with v5- (the runner's accepted prefix). Refuses to overwrite.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(__import__("os").environ.get("RCH_REPO", HERE.parents[0]))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "p_layer_v3"))
from make_system_groups_v2 import canonical_hash  # noqa: E402
from make_system_groups_v4 import disk, hole_offsets, in_heldout, runner_case, valid  # noqa: E402
from rotor_probe import rotor_geometry  # noqa: E402

FAMILIES = ("fam-A", "fam-B", "fam-C", "fam-D", "fam-E")
SWEEP_FAMILY = "sw0200"
REFUSE = ("sealed", "test", "dev", "v6pre", "twin")  # output and the pool manifest
REFUSE_AVOID = ("sealed",)  # dedupe sources: dev, E5pre and V6 smoke layers are wanted, sealed ones never
SEED_TEXT = "rch-pfn C tip-vs-upright 6014eff"
SEED = 2548737385
HOLES = ("A", "B", "C")


def draw_episode(rng, geo: dict, dist: dict) -> dict:
    region, (f_lo, f_hi) = dist["heldout_composition"], dist["friction_scale"]
    for _ in range(200000):
        shift = disk(rng, dist["shift_max_mm"])
        turn, f_scale = float(rng.uniform(-dist["turn_max_deg"], dist["turn_max_deg"])), float(rng.uniform(f_lo, f_hi))
        if not valid(geo, shift, turn, dist) or in_heldout(turn, f_scale, region):
            continue
        offsets = hole_offsets(geo, shift, turn)
        return {"initial_pose_seed": int(rng.integers(0, 2**31)),
                "latent": {"rotor_turn_deg": round(turn, 6), "rotor_shift_mm": [round(float(x), 6) for x in shift],
                           "friction_scale": f_scale,
                           "hole_offset_uv_mm": {h: [round(float(offsets[h] @ geo["holes"][h]["u"]), 6),
                                                     round(float(offsets[h] @ geo["holes"][h]["v"]), 6)] for h in HOLES}}}
    raise RuntimeError("no valid episode in 200000 draws")


def used_seeds(manifest: Path, avoid_manifests: list[Path], avoid_cases: list[Path]) -> tuple[dict[int, str], list[dict]]:
    """{seed: first source} and a per-source count."""
    seeds, sources = {}, []

    def add(source: str, values, files: list[Path]) -> None:
        values = [int(v) for v in values]
        for v in values:
            seeds.setdefault(v, source)
        digest = hashlib.sha256()  # over the files read, in sorted order: one sha per source
        for f in files:
            digest.update(f.name.encode() + b"\0" + f.read_bytes())
        sources.append({"source": source, "seeds": len(values), "files": len(files), "sha256": digest.hexdigest()})

    add(f"{manifest} (train, validation)", [e["initial_pose_seed"] for e in json.loads((manifest / "episodes.json").read_text())
                                            ["episodes"] if e["split"] in ("train", "validation")], [manifest / "episodes.json"])
    for path in avoid_manifests:
        add(str(path), [e["initial_pose_seed"] for e in json.loads((path / "episodes.json").read_text())["episodes"]],
            [path / "episodes.json"])
    for path in avoid_cases:
        files = sorted(f for f in (path / "cases").glob("*.json") if not f.name.endswith(".repair.json"))
        if not files:
            raise SystemExit(f"no cases in {path}/cases")
        add(str(path), [json.loads(f.read_text())["initial_pose_seed"] for f in files], files)
    return seeds, sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=REPO / "data" / "system-groups-v5ae-20261213")
    parser.add_argument("--sweep-config", type=Path, default=REPO / "configs" / "labutopia" / "v5" / "gap_sweep_v5.json")
    parser.add_argument("--v5-config", type=Path, default=REPO / "configs" / "labutopia" / "v5" / "system_groups_v5.json")
    parser.add_argument("--avoid-manifest", type=Path, nargs="*", default=[], help="manifest dirs (episodes.json), all episodes")
    parser.add_argument("--avoid-cases", type=Path, nargs="*", default=[], help="layer dirs (cases/*.json), all cases")
    parser.add_argument("--per-family", type=int, default=6)
    args = parser.parse_args()
    if int(hashlib.sha256(SEED_TEXT.encode("utf-8")).hexdigest()[:8], 16) != SEED:
        raise SystemExit("seed derivation differs from amendment 10.1")
    for path in (args.output, args.manifest):
        if any(bad in str(path.resolve()).lower() for bad in REFUSE):
            raise SystemExit(f"refusing path {path}")
    for path in (*args.avoid_manifest, *args.avoid_cases):
        if any(bad in str(path.resolve()).lower() for bad in REFUSE_AVOID):
            raise SystemExit(f"refusing sealed dedupe source {path}")
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    sweep = json.loads(args.sweep_config.read_text())
    stage = f"{sweep['asset_root']}/{sweep['families'][SWEEP_FAMILY]['asset']}/prepared.usda"
    bore = sweep["families"][SWEEP_FAMILY]["liner_inner_diameter_m"]
    dist = json.loads(args.v5_config.read_text())["episodes"]
    groups = [g for g in json.loads((args.manifest / "system_groups.json").read_text())["groups"]
              if g["split"] == "train" and g["system_family_id"] in FAMILIES]
    taken, sources = used_seeds(args.manifest, args.avoid_manifest, args.avoid_cases)
    geo, rng = rotor_geometry(), np.random.default_rng(SEED)
    episodes, cases, discarded, draws = [], [], [], 0
    for family in FAMILIES:
        pool = sorted((g for g in groups if g["system_family_id"] == family), key=lambda g: g["system_group_id"])
        if not pool:
            raise SystemExit(f"no training group of {family}")
        for k in range(args.per_family):
            group = pool[k % len(pool)]
            assert group["split"] == "train"
            while True:  # amendment 10.2: discard a collision, the same stream draws on
                draw = draw_episode(rng, geo, dist)
                draws += 1
                seed = draw["initial_pose_seed"]
                if seed not in taken:
                    break
                discarded.append({"draw": draws, "family": family, "group": group["system_group_id"], "seed": seed,
                                  "already_in": taken[seed]})
            taken[seed] = "this list"
            episode_id = f"v5-c-{group['system_group_id'][3:]}-c{k + 1:02d}"  # v5-c-fam-A-g01-c01
            ep = {"episode_id": episode_id, "system_group_id": group["system_group_id"], "split": "c-align",
                  "layer": "c_align", "family": family, "liner_family": SWEEP_FAMILY, "liner_inner_diameter_m": bore,
                  "radial_clearance_label_mm": 0.20, "pair_ids": [], **draw}
            case = runner_case(ep, group["params"])
            ep["case_sha256"] = canonical_hash(case)
            episodes.append(ep)
            cases.append(case)
    args.output.mkdir(parents=True)
    (args.output / "cases").mkdir()
    for case in cases:
        (args.output / "cases" / f"{case['case_id']}.json").write_text(json.dumps(case, indent=2) + "\n")
    (args.output / "runlist.txt").write_text("".join(f"{c['case_id']} {stage}\n" for c in cases))
    meta = {"preregistration": "reports/mainline/C摆正对比/预登记-20261213 (9fb83063), section 1; seed by amendment 2",
            "seed": SEED, "seed_text": SEED_TEXT, "per_family": args.per_family, "prepared_stage": stage,
            "manifest": str(args.manifest), "dedupe_sources": sources, "draws": draws, "discarded": discarded}
    (args.output / "episodes.json").write_text(json.dumps({"meta": meta, "episodes": episodes}, indent=2) + "\n")
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(args.output)}"
             for p in sorted(args.output.rglob("*")) if p.is_file()]
    (args.output / "sha256.txt").write_text("\n".join(lines) + "\n")
    print(json.dumps({"episodes": len(episodes), "stage": stage, "seed": SEED, "draws": draws, "discarded": len(discarded),
                      "dedupe_sources": sources}))


if __name__ == "__main__":
    main()
