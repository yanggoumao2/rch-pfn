"""B2/B5 input cache: the EvidenceBatch O1 is trained and scored on, reduced to per-frame numbers (baseline group).

Runs on HP inside the project .venv (imports rch_pfn read-only). For every record of the train and val splits of
the V5 sim_force dataset it builds the sample exactly as O1 does (runner.evaluation_sample, cameras=False, with
O1's own config) and stores

  inputs (model-visible):  per frame [256, F] float32 numbers (see FEATURES), phase id, segment id, frame valid,
                           the task vector [16]
  truth  (training/scoring only, kept under keys starting with "truth_"):  hole C offset u/v (mm, the quantity
                           mainline_eval scores), holes A/B offsets (mm), rotor shift x/y (mm), rotor turn (deg)
  meta:                    split, system id, run episode id, query fraction

By default only the splits "train" and "val" are opened (asserted); no sealed layer. The test splits
("test_system", "test_composition"; --splits) are refused, before anything is read, unless
<repo>/logs/mainline/v5/UNBLIND_TEST exists and every --frozen PATH=SHA matches; they are written to a new
--out directory (added for the external-baseline seal, append 2, 12-14). Normalisation is never recomputed from
test data: the scorer uses the "normalizer" stored in each sealed run json.
The 128 contact points per finger are summarised per frame (valid-weighted mean point and normal, minimum
separation, count): a featurisation choice of the baselines, recorded in the pre-registration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SPLITS = ("train", "val")
TEST_SPLITS = ("test_system", "test_composition")
UNBLIND = Path("logs/mainline/v5/UNBLIND_TEST")


def require_unblinded(repo: Path) -> None:
    if not (repo / UNBLIND).is_file():
        raise SystemExit(f"refused: {repo / UNBLIND} does not exist (test splits only after unblinding)")


def check_frozen(pairs: list[str]) -> None:
    if not pairs:
        raise SystemExit("refused: test splits need at least one --frozen PATH=SHA")
    for item in pairs:
        path, _, want = item.rpartition("=")
        if not path or len(want) < 8:
            raise SystemExit(f"refused: bad --frozen {item!r}")
        got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if not got.startswith(want.lower()):
            raise SystemExit(f"refused: frozen file {path} has sha {got[:16]}, sealed {want}")


def plan_splits(splits: tuple[str, ...], repo: Path, frozen: list[str]) -> tuple[str, ...]:
    """Which splits build() may open. Train/val and test splits are never mixed in one cache."""
    bad = [s for s in splits if s not in SPLITS + TEST_SPLITS]
    if bad or not splits:
        raise SystemExit(f"refused: unknown splits {bad or splits}")
    test = [s for s in splits if s in TEST_SPLITS]
    if test:
        if len(test) != len(splits):
            raise SystemExit("refused: test splits go to their own cache, never together with train/val")
        require_unblinded(repo)
        check_frozen(frozen)
    return tuple(splits)
FEATURES = (["t_minus_query_s"] + [f"action{i}" for i in range(9)] + [f"robot{i}" for i in range(18)]
            + [f"anchor{s}_{k}" for s in range(2) for k in ("px", "py", "pz", "r00", "r10", "r20", "r01", "r11", "r21")]
            + [f"finger{f}_{k}" for f in range(2) for k in ("fx", "fy", "fz", "normal_force", "log1p_count", "valid",
                                                          "px", "py", "pz", "nx", "ny", "nz", "min_sep")])


def frame_features(ev) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """EvidenceBatch (batch 1) -> features [T, F], phase [T], segment [T], valid [T], task [16]."""
    valid = ev.frame_valid[0].numpy()
    t = (ev.timestamps[0] - ev.query_time[0]).numpy()[:, None]
    act = ev.actions[0].numpy()
    rob = ev.robots[0].numpy()
    anc = ev.anchor_poses[0].numpy()                                   # [T, 2, 4, 4]
    anchor = np.concatenate([anc[:, :, :3, 3], anc[:, :, :3, 0], anc[:, :, :3, 1]], -1).reshape(len(t), -1)
    rec = ev.recorder
    fingers = []
    for f in range(2):
        cv = rec.contact_valid[0, :, f].numpy().astype(np.float32)
        pv = rec.contact_point_valid[0, :, f].numpy().astype(np.float32)          # [T, 128]
        w = pv / np.maximum(pv.sum(1, keepdims=True), 1)
        pts = (w[..., None] * rec.contact_points_base[0, :, f].numpy()).sum(1)
        nrm = (w[..., None] * rec.contact_normals_base[0, :, f].numpy()).sum(1)
        sep = np.where(pv > 0, rec.contact_separations[0, :, f].numpy(), np.inf).min(1)
        sep = np.where(np.isfinite(sep), sep, 0.0)
        fingers.append(np.concatenate([
            rec.contact_force_base[0, :, f].numpy(), rec.contact_normal_force[0, :, f].numpy()[:, None],
            np.log1p(rec.contact_count[0, :, f].numpy().astype(np.float32))[:, None], cv[:, None],
            pts, nrm, sep[:, None]], 1))
    x = np.concatenate([t, act, rob, anchor, *fingers], 1).astype(np.float32)
    assert x.shape[1] == len(FEATURES), (x.shape, len(FEATURES))
    x[~valid] = 0
    phase = np.where(rec.phase_valid[0].numpy() & valid, rec.phase_ids[0].numpy(), -1)
    return x, phase.astype(np.int16), ev.segment_ids[0].numpy().astype(np.int16), valid, ev.task[0].numpy()


def truth_of(reference: dict) -> dict:
    rot = reference["rotor_hole_offsets_uv_m"]
    return {"truth_c_mm": np.asarray(rot["C"], float) * 1000, "truth_a_mm": np.asarray(rot["A"], float) * 1000,
            "truth_b_mm": np.asarray(rot["B"], float) * 1000,
            "truth_shift_mm": np.asarray(reference["rotor_shift_xy_m"], float) * 1000,
            "truth_turn_deg": float(reference["rotor_turn_deg"])}


def build(repo: Path, config: Path, data: Path, out: Path, splits: tuple[str, ...] = SPLITS) -> dict:
    import torch
    from rch_pfn.config import config_from_dict
    from rch_pfn.data import EpisodeDataset
    from rch_pfn.data.labutopia import split_query_episode_id
    from rch_pfn.runner import evaluation_sample
    torch.set_num_threads(4)
    if "seal" in str(data).lower():
        raise ValueError("sealed layer refused")
    cfg = config_from_dict(json.loads(config.read_text()))
    info = {}
    assert set(splits) <= set(SPLITS) or set(splits) <= set(TEST_SPLITS), splits
    for split in splits:
        ds = EpisodeDataset(data, split, cfg)
        assert all(r["split"] == split for r in ds.records)
        cols = {k: [] for k in ("x", "phase", "segment", "valid", "task", "system_id", "episode", "query_fraction",
                                "truth_c_mm", "truth_a_mm", "truth_b_mm", "truth_shift_mm", "truth_turn_deg")}
        for i in range(len(ds)):
            ev, _ = evaluation_sample(ds, i, cfg, cameras=False)
            if ev.frame_valid.dim() == 1:  # unbatched sample: add the batch axis the reader expects
                raise ValueError("expected a batch-one EvidenceBatch")
            x, ph, sg, va, task = frame_features(ev)
            rec = ds.records[i]
            run, frac = split_query_episode_id(rec["episode_id"])
            ref = json.loads(str(ds.arrays(i, archives=True).archives["diagnosis_reference_json"]))
            for k, v in zip(("x", "phase", "segment", "valid", "task"), (x, ph, sg, va, task)):
                cols[k].append(v)
            cols["system_id"].append(rec["system_id"])
            cols["episode"].append(run)
            cols["query_fraction"].append(frac if frac is not None else cfg.model.recorder_query_fractions[0])
            for k, v in truth_of(ref).items():
                cols[k].append(v)
        arrays = {k: np.asarray(v) for k, v in cols.items()}
        np.savez_compressed(out / f"{split}.npz", **arrays)
        info[split] = {"records": len(ds), "episodes": len(set(cols["episode"])),
                       "fractions": sorted(set(cols["query_fraction"]))}
    (out / "cache_info.json").write_text(json.dumps({"features": FEATURES, **info}, indent=1) + "\n")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True, help="O1 run config.json (read-only)")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    p.add_argument("--frozen", action="append", default=[], help="PATH=SHA, test splits only (repeatable)")
    a = p.parse_args()
    splits = plan_splits(tuple(a.splits), a.repo, a.frozen)   # before anything is read or created
    a.out.mkdir(parents=True, exist_ok=False)
    print(json.dumps(build(a.repo, a.config, a.data, a.out, splits)))
