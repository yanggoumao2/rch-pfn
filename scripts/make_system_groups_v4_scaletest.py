"""Fresh test episodes for the v4 scaling curve (configs/labutopia/v4scale/scaletest.json).

  python scripts/make_system_groups_v4_scaletest.py --base data/system-groups-v4-20261210 \
      --config configs/labutopia/v4scale/scaletest.json --output data/system-groups-v4scaletest-20261212

The v4 test episodes are scored once by the pre-registered v4 pipeline; the scaling-curve runs are
scored on these instead. Every test group of the base manifest (test-system and test-composition)
gets one block of 15 episodes drawn by make_system_groups_v4.sample_block with the base manifest's
own config, so layers, pair structure, offsets and the held-out combination follow the v4 test
distribution exactly; only the random stream differs: default_rng([seed, name_hash(group), stream
block]) with the new seed. Before writing, the same code path with the v4 seed must reproduce the
base manifest's test episodes exactly (ids, latents, seeds, case hashes), else nothing is written.
Episode ids are <group>-tNN (base: -eNN, extension: -pNN); pair ids <group>-t<block>-....
Writes system_groups.json (all base groups), episodes.json (the new episodes only), cases/ and
runlist.txt (block-major as in v4: episode index, then group) for a P-layer directory and for
mainline_eval.py --groups.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from make_system_groups_v2 import canonical_hash, name_hash
from make_system_groups_v4 import runner_case, sample_block

sys.path.insert(0, str(Path(__file__).resolve().parent / "p_layer_v3"))
from rotor_probe import rotor_geometry  # noqa: E402  (scripts/p_layer_v3)


def draw(geo: dict, group: dict, base_config: dict, seed: int, block: int) -> list[dict]:
    """One v4 block for ``group`` from the stream (seed, group, block), with case hashes."""
    rng = np.random.default_rng([seed, name_hash(group["system_group_id"]), block])
    episodes = sample_block(rng, geo, group_id=group["system_group_id"], split=group["split"], block=1, config=base_config)
    for ep in episodes:
        ep["case_sha256"] = canonical_hash(runner_case(ep, group["params"]))
    return episodes


def renamed(ep: dict, block: int) -> dict:
    """v4 ids (-eNN, -b1-) to scale-test ids (-tNN, -t<block>-); case hash recomputed by the caller."""
    gid = ep["system_group_id"]
    out = {**ep, "episode_id": gid + "-t" + ep["episode_id"].rsplit("-e", 1)[1], "block": block,
           "pair_ids": [p.replace(f"{gid}-b1-", f"{gid}-t{block}-") for p in ep["pair_ids"]]}
    out.pop("case_sha256", None)
    return out


def check_reproduces_base(geo: dict, groups: list[dict], base_eps: dict) -> int:
    """The draw with the base seed must equal the base manifest's episodes of these groups."""
    config = base_eps["meta"]["config"]
    if config["blocks"] != 1:
        raise SystemExit("the base manifest has more than one block per group")
    count = 0
    for group in groups:
        mine = draw(geo, group, config, config["seed"], 1)
        theirs = [ep for ep in base_eps["episodes"] if ep["system_group_id"] == group["system_group_id"]]
        if mine != theirs:
            raise SystemExit(f"the v4 draw does not reproduce the base manifest for {group['system_group_id']}")
        count += len(mine)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, required=True, help="protocol-v4 manifest directory")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    config = json.loads(args.config.read_text())
    base_groups = json.loads((args.base / "system_groups.json").read_text())
    base_eps = json.loads((args.base / "episodes.json").read_text())
    base_config = base_eps["meta"]["config"]
    if base_config.get("protocol") != "v4":
        raise SystemExit("the base manifest is not protocol v4")
    if config["seed"] == base_config["seed"]:
        raise SystemExit("the scale-test seed must differ from the v4 seed")
    geo = rotor_geometry()
    groups = [g for g in base_groups["groups"] if g["split"] in config["splits"]]
    reproduced = check_reproduces_base(geo, groups, base_eps)

    block = config["stream_block"]
    episodes = []
    for group in groups:
        for ep in draw(geo, group, base_config, config["seed"], block):
            ep = renamed(ep, block)
            ep["case_sha256"] = canonical_hash(runner_case(ep, group["params"]))
            episodes.append(ep)
    ids = [ep["episode_id"] for ep in episodes]
    if len(set(ids)) != len(ids) or set(ids) & {ep["episode_id"] for ep in base_eps["episodes"]}:
        raise AssertionError("episode ids collide")
    starts = {ep["initial_pose_seed"] for ep in base_eps["episodes"]}
    reused = sum(ep["initial_pose_seed"] in starts for ep in episodes)

    group_by_id = {g["system_group_id"]: g for g in base_groups["groups"]}
    args.output.mkdir(parents=True)
    (args.output / "cases").mkdir()
    for ep in episodes:
        case = runner_case(ep, group_by_id[ep["system_group_id"]]["params"])
        (args.output / "cases" / f"{case['case_id']}.json").write_text(json.dumps(case, indent=2) + "\n")
    order = sorted(episodes, key=lambda ep: (ep["episode_id"].rsplit("-t", 1)[1], ep["episode_id"]))
    (args.output / "runlist.txt").write_text("".join(
        f"{ep['episode_id'].lower()} {group_by_id[ep['system_group_id']]['prepared_stage']}\n" for ep in order))
    meta = {"protocol": "v4-scaletest", "config": config, "base": str(args.base), "base_config": base_config,
            "base_episodes_sha256": canonical_hash(base_eps), "group_count": len(groups),
            "episode_count": len(episodes), "base_test_episodes_reproduced": reproduced}
    (args.output / "system_groups.json").write_text(json.dumps({"meta": meta, "groups": base_groups["groups"]}, indent=2) + "\n")
    (args.output / "episodes.json").write_text(json.dumps({"meta": meta, "episodes": episodes}, indent=2) + "\n")

    print(json.dumps({k: meta[k] for k in ("protocol", "group_count", "episode_count", "base_test_episodes_reproduced")}))
    for split in config["splits"]:
        for name, eps in (("new", [e for e in episodes if e["split"] == split]),
                          ("v4", [e for e in base_eps["episodes"] if e["split"] == split])):
            c = [math.hypot(*e["latent"]["hole_offset_uv_mm"]["C"]) for e in eps]
            print(f"{split:17s} {name:3s} {len(eps):3d} episodes, layers {dict(sorted(Counter(e['layer'] for e in eps).items()))}, "
                  f"C offset mm median {np.median(c):.2f} max {max(c):.2f}, "
                  f"turn deg mean {np.mean([e['latent']['rotor_turn_deg'] for e in eps]):+.2f}")
    print(f"start seeds shared with the v4 manifest: {reused}")


if __name__ == "__main__":
    main()
