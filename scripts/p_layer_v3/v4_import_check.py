"""Post-import checks of the C2 v4 pre-registration (reports/mainline/C2rotor/预注册.md, section 8 step 2).

  python scripts/p_layer_v3/v4_import_check.py --data data/mainline-v4-sim_force \
      --config configs/labutopia/v4/sim_force.yaml --v3-data data/mainline-r4-v3-sim_force \
      --v3-config configs/labutopia/r5/sim_force.yaml --output CHECK.json

1. label: the hole target (true mouth, base frame) equals the recorded rotor truth of hole C, as an offset
   in the station u/v axes (tolerance 1e-6 m);
2. queries: at the after-A query (-0.5) only the first transfer (rack to hole A) is visible, not the
   A-to-B transfer; at -0.375 both are (counted as contiguous transfer segments; the first version
   of this check counted any transfer frame and so rejected every record, 2026-12-11);
3. frames: evidence frames kept in each touch's dwell at the 0 % query, against protocol v3 (the gate:
   the v4 median is at least half of v3's).
Training and validation splits only (no test record is opened).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rch_pfn.config import load_config
from rch_pfn.data import EpisodeDataset
from rch_pfn.data.labutopia import _PHASE_IDS, split_query_episode_id

SPLITS = ("train", "val")


def dwell_counts(evidence) -> list[int]:
    """Kept evidence frames per contiguous probe_dwell segment."""
    phases = evidence.recorder.phase_ids[0][evidence.frame_valid[0]].tolist()
    counts, run = [], 0
    for phase in phases + [-1]:
        if phase == _PHASE_IDS["probe_dwell"]:
            run += 1
        elif run:
            counts.append(run)
            run = 0
    return counts


def transfer_segments(evidence) -> int:
    """Contiguous transfer segments among the kept evidence frames."""
    phases = evidence.recorder.phase_ids[0][evidence.frame_valid[0]].tolist()
    t = _PHASE_IDS["transfer"]
    return sum(1 for i, p in enumerate(phases) if p == t and (i == 0 or phases[i - 1] != t))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--v3-data", type=Path, required=True)
    parser.add_argument("--v3-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg, cfg3 = load_config(args.config), load_config(args.v3_config)
    label_errors, transfer_at_a, no_transfer_b1, dwell4, records = [], 0, 0, [], 0
    for split in SPLITS:
        dataset = EpisodeDataset(args.data, split, cfg)
        for index, record in enumerate(dataset.records):
            _, fraction = split_query_episode_id(record["episode_id"])
            reference = json.loads(str(dataset.arrays(index, archives=True).archives["diagnosis_reference_json"]))
            evidence, target = dataset[index]
            records += 1
            axes = reference["station_axes_base"]
            label = target.poses[0, 1, :3].double().numpy() - np.asarray(reference["nominal_mouth_base_m"])
            label_uv = [float(label @ np.asarray(axes[a])) for a in ("u", "v")]
            label_errors.append(float(np.linalg.norm(np.subtract(label_uv, reference["rotor_hole_offsets_uv_m"]["C"]))))
            if fraction == -0.5 and transfer_segments(evidence) != 1:
                transfer_at_a += 1
            if fraction == -0.375 and transfer_segments(evidence) != 2:
                no_transfer_b1 += 1
            if fraction == 0.0:
                dwell4 += dwell_counts(evidence)
    dwell3 = []
    for split in SPLITS:
        dataset = EpisodeDataset(args.v3_data, split, cfg3)
        for index, record in enumerate(dataset.records):
            if split_query_episode_id(record["episode_id"])[1] == 0.0:
                dwell3 += dwell_counts(dataset[index][0])
    result = {
        "records": records,
        "label_vs_rotor_c_max_m": max(label_errors), "label_ok": max(label_errors) < 1e-6,
        "after_a_records_with_transfer": transfer_at_a, "after_b1_records_without_transfer": no_transfer_b1,
        "query_ok": transfer_at_a == 0 and no_transfer_b1 == 0,
        "dwell_frames_v4": {"median": float(np.median(dwell4)), "min": int(min(dwell4)), "touches": len(dwell4)},
        "dwell_frames_v3": {"median": float(np.median(dwell3)), "min": int(min(dwell3)), "touches": len(dwell3)},
    }
    result["frames_ok"] = result["dwell_frames_v4"]["median"] >= 0.5 * result["dwell_frames_v3"]["median"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
