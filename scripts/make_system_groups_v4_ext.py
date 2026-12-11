"""Test-only prefix-pair extension of the protocol-v4 manifest (C2 rotor, pre-registration option A).

  python scripts/make_system_groups_v4_ext.py --base data/system-groups-v4-20261210 \
      --config configs/system_groups_v4_ext.json --output EXT_DIR --combined COMBINED_DIR

reports/mainline/C2rotor/预注册.md section 5: the base manifest has 6 test-system prefix pairs, too few for
hypothesis H2. Every test-system group gets more prefix pairs drawn with the base generator's own draw
(make_system_groups_v4.draw_prefix_pair) and the base manifest's config, so they pool with the base
pairs. These episodes are scored only; they never enter training or model selection.

Each group draws from its own random stream keyed by the base seed, the group and a block number the
base manifest does not use; episode ids are <group>-pNN so they never collide with the base eNN ids.
--output gets the extension alone (system_groups.json, episodes.json, cases/, runlist.txt) for a
P-layer directory; runlist.txt goes round-robin over groups and keeps pair partners together.
--combined gets the base validation and test episodes with the extension, no training episodes, for
mainline_eval.py --groups.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from make_system_groups_v2 import canonical_hash, name_hash
from make_system_groups_v4 import draw_prefix_pair, hole_offsets, runner_case

sys.path.insert(0, str(Path(__file__).resolve().parent / "p_layer_v3"))
from rotor_probe import rotor_geometry  # noqa: E402  (scripts/p_layer_v3)


def pair_block(rng, geo: dict, group: dict, base_config: dict, spec: dict) -> list[dict]:
    gid, block, out = group["system_group_id"], spec["stream_block"], []
    for k in range(spec["prefix_pairs"]):
        shift1, turn1, shift2, turn2, f_scale = draw_prefix_pair(rng, geo, base_config)
        seed, pair_id = int(rng.integers(0, 2**31)), f"{gid}-b{block}-p{k + 1}-pair-prefix"
        for shift, turn in ((shift1, turn1), (shift2, turn2)):
            offsets = hole_offsets(geo, shift, turn)
            out.append({
                "episode_id": f"{gid}-p{len(out) + 1:02d}", "system_group_id": gid, "split": group["split"],
                "layer": "prefix_pair_ext", "block": block, "pair_ids": [pair_id], "initial_pose_seed": seed,
                "latent": {"rotor_turn_deg": round(turn, 6), "rotor_shift_mm": [round(float(x), 6) for x in shift],
                           "friction_scale": f_scale,
                           "hole_offset_uv_mm": {h: [round(float(offsets[h] @ geo["holes"][h]["u"]), 6),
                                                     round(float(offsets[h] @ geo["holes"][h]["v"]), 6)]
                                                 for h in ("A", "B", "C")}}})
        out[-1]["pair_divergence"] = "touches 1-4 (hole A) meet the same mouth; touches 5-8 (hole B) differ"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, required=True, help="base protocol-v4 manifest directory")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--combined", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.output, args.combined):
        if path.exists():
            raise SystemExit(f"refusing to overwrite {path}")
    config = json.loads(args.config.read_text())
    base_groups = json.loads((args.base / "system_groups.json").read_text())
    base_eps = json.loads((args.base / "episodes.json").read_text())
    base_config = base_eps["meta"]["config"]
    if base_config.get("protocol") != "v4":
        raise SystemExit("the base manifest is not protocol v4")
    spec = config["pairs"]
    if spec["stream_block"] in {ep["block"] for ep in base_eps["episodes"]}:
        raise SystemExit(f"stream block {spec['stream_block']} is used by the base manifest")
    geo = rotor_geometry()

    per_group = []
    for group in base_groups["groups"]:
        if group["split"] not in spec["splits"]:
            continue
        rng = np.random.default_rng([base_config["seed"], name_hash(group["system_group_id"]), spec["stream_block"]])
        per_group.append((group, pair_block(rng, geo, group, base_config, spec)))
    episodes = [ep for _, eps in per_group for ep in eps]
    ids = [ep["episode_id"] for ep in episodes]
    if len(set(ids)) != len(ids) or {ep["episode_id"] for ep in base_eps["episodes"]} & set(ids):
        raise AssertionError("episode ids collide")

    group_by_id = {g["system_group_id"]: g for g in base_groups["groups"]}
    args.output.mkdir(parents=True)
    (args.output / "cases").mkdir()
    for ep in episodes:
        case = runner_case(ep, group_by_id[ep["system_group_id"]]["params"])
        ep["case_sha256"] = canonical_hash(case)
        (args.output / "cases" / f"{case['case_id']}.json").write_text(json.dumps(case, indent=2) + "\n")
    order = sorted(((index, group["system_group_id"], ep) for group, eps in per_group for index, ep in enumerate(eps)),
                   key=lambda item: (item[0], item[1]))
    (args.output / "runlist.txt").write_text("".join(
        f"{ep['episode_id'].lower()} {group_by_id[ep['system_group_id']]['prepared_stage']}\n" for _, _, ep in order))
    meta = {"protocol": "v4-ext", "config": config, "base": str(args.base), "base_config": base_config,
            "base_episodes_sha256": canonical_hash(base_eps), "group_count": len(per_group), "episode_count": len(episodes)}
    (args.output / "system_groups.json").write_text(json.dumps({"meta": meta, "groups": base_groups["groups"]}, indent=2) + "\n")
    (args.output / "episodes.json").write_text(json.dumps({"meta": meta, "episodes": episodes}, indent=2) + "\n")

    kept = [ep for ep in base_eps["episodes"] if ep["split"] != "train"] + episodes
    combined_meta = {**meta, "protocol": "v4-combined", "episode_count": len(kept),
                     "note": "base validation/test episodes plus the test-only extension; no training episodes"}
    args.combined.mkdir(parents=True)
    (args.combined / "system_groups.json").write_text(json.dumps({"meta": combined_meta, "groups": base_groups["groups"]}, indent=2) + "\n")
    (args.combined / "episodes.json").write_text(json.dumps({"meta": combined_meta, "episodes": kept}, indent=2) + "\n")

    print(json.dumps({key: meta[key] for key in ("protocol", "group_count", "episode_count")}))
    for split in ("validation", "test-system", "test-composition"):
        both = [ep for ep in kept if ep["split"] == split]
        pairs = {kind: len({p for ep in both for p in ep["pair_ids"] if p.endswith(f"-pair-{kind}")})
                 for kind in ("direction", "prefix")}
        print(f"{split}: +{sum(ep['split'] == split for ep in episodes)} episodes, combined {len(both)}, pairs {pairs}")
    c_diff = [math.dist(a["latent"]["hole_offset_uv_mm"]["C"], b["latent"]["hole_offset_uv_mm"]["C"])
              for a, b in zip(episodes[::2], episodes[1::2])]
    a_diff = [math.dist(a["latent"]["hole_offset_uv_mm"]["A"], b["latent"]["hole_offset_uv_mm"]["A"])
              for a, b in zip(episodes[::2], episodes[1::2])]
    print(f"extension pairs {len(c_diff)}: A offset difference max {max(a_diff):.2e} mm, "
          f"C difference median {np.median(c_diff):.2f} [{min(c_diff):.2f}-{max(c_diff):.2f}] mm")


if __name__ == "__main__":
    main()
