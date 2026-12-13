"""Main-line diagnosis metrics of a checkpoint on one LabUtopia split.

For every episode and both passes (q0 = first, q1 = final belief) it reads:
  hole offset   the believed hole mouth minus the nominal one, in the station u/v axes (mm),
                against the true perturbation (the controller only knows the nominal hole);
  tube          the believed tube position error at the query (mm; hidden unless oracle);
  relations     P(tube presses the liner wall at the query), P(wall contact began by the query:
                the tube-hole change head, as slip), P(in-hand slip began in the evidence window);
  success       P(task success at the end of the episode).
Pairs from the system-group manifest are scored too: in a direction pair (same start, hole
offset +u vs -u) the +u episode should be believed further along +u. Datasets with several
query fractions are also summarized per fraction (how beliefs sharpen with more history).

  python scripts/mainline_eval.py --checkpoint RUN/best.pt --data DATA --split test_system \
      --groups data/system-groups-v2.1-20261108 --output reports/mainline/E1/<name>
Writes episodes.jsonl and summary.json (numbers only; interpretation goes in the report).

H-C2b K curve (method, 2026-12-12): --candidates 1,3,5,9,17,33 adds per episode k_err_mm (final hole
error in mm at each K, mean over --candidate-seed), k_best_err_mm (best single candidate), k_q1_uv
(first seed), k_mode/k_seeds/k_cap, as in scripts/p_layer_v3/hyp_mech_gate.py, and summary k_curve.
The default run (no --candidates) is unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from rch_pfn.config import config_from_dict
from rch_pfn.data import EpisodeDataset, collate_episodes
from rch_pfn.data.labutopia import CONTACT_YES, TUBE_HAND, TUBE_HOLE, split_query_episode_id
from rch_pfn.losses import scales
from rch_pfn.runner import binary_auroc, build_model, device_for, evaluation_sample, load_checkpoint

PASSES = {"q0": ("first", "first_prediction"), "q1": ("final", "prediction")}


def _edge(edge_index: torch.Tensor, pair: tuple[int, int]) -> list[int]:
    left, right = edge_index.tolist()
    return [e for e, (a, b) in enumerate(zip(left, right)) if {a, b} == set(pair)]


def _read(belief, prediction, edges: dict[str, list[int]], cfg) -> dict:
    """Mixture point estimates of one batch-one belief."""
    w = belief.weights[0]
    mean = (w[:, None, None] * belief.mean[0]).sum(0) * scales(cfg, w.device)
    contact = (w[:, None, None] * belief.contact_logits[0].softmax(-1)).sum(0)
    change = (w[:, None, None] * belief.change_logits[0].softmax(-1)).sum(0)
    success = (prediction["mixture_logits"][0].softmax(-1) * prediction["success_logits"][0].sigmoid()).sum()
    hypotheses = belief.mean[0][:, 1, :3] * scales(cfg, w.device)[1, :3]
    return {
        "hole_position_base_m": mean[1, :3].tolist(),
        "hole_hypotheses_base_m": hypotheses.tolist(),
        "hypothesis_weights": w.tolist(),
        "tube_position_base_m": mean[0, :3].tolist(),
        "p_wall_contact": float(contact[edges["tube_hole"], CONTACT_YES].mean()),
        "p_wall_began": float(1 - change[edges["tube_hole"], 0].mean()),
        "p_slip_in_window": float(1 - change[edges["tube_hand"], 0].mean()),
        "p_success": float(success),
    }


def _offset_mm(position, reference) -> list[float]:
    delta = np.asarray(position) - np.asarray(reference["nominal_mouth_base_m"])
    axes = reference["station_axes_base"]
    return [float(delta @ np.asarray(axes[name]) * 1000) for name in ("u", "v")]


def _family(system_id: str) -> str | None:
    """Hole-diameter family of a system group id such as v4-fam-A-g01 (None when absent)."""
    parts = system_id.split("-")
    return parts[parts.index("fam") + 1] if "fam" in parts[:-1] else None


def _true_offset_mm(reference: dict) -> list[float]:
    """True offset of the queried hole in its u/v axes (mm). Protocol v4 (C2 rotor) moves the whole rotor
    and leaves translation_uv_m at zero; the inserted hole C's offset is in rotor_hole_offsets_uv_m."""
    rotor = reference.get("rotor_hole_offsets_uv_m")
    offset = rotor["C"] if isinstance(rotor, dict) and rotor.get("C") is not None else reference["translation_uv_m"]
    return [x * 1000 for x in offset]


def k_settings(cfg, ks: list[int], seeds: list[int], mode: str) -> tuple[str, list[int], int | None]:
    """How a test-time K is realised (H-C2b; same fields as hyp_mech_gate's k_error rows).
    candidates: drawn candidates (hypothesis_source=draws), averaged over the candidate seeds;
    kept-modes: models with learned modes keep the first K (K > modes is evaluated at K = modes,
    recorded as k_cap); forwards: O5, K stochastic forwards with dropout active, the K final
    beliefs pooled as an equal-weight mixture (seeds seed the dropout masks)."""
    if mode == "auto":
        mode = "candidates" if cfg.model.rounds == 2 and cfg.model.hypothesis_source == "draws" else "kept-modes"
    if mode == "forwards" and not (cfg.model.dropout > 0 and cfg.model.rounds == 1):
        raise ValueError("--k-mode forwards (O5) needs a one-pass model trained with model.dropout > 0")
    if mode == "kept-modes":
        return mode, [0], cfg.model.modes  # candidate_seed is defined only for drawn candidates
    return mode, seeds, None


def _k_forward(model, evidence, target, mode: str, k: int, seed: int, cap: int | None):
    """(weights [M], hole means [M,3] of the final belief, candidate hole positions [C,3]) at K,
    in the model's normalized chart."""
    if mode == "candidates":
        output = model(evidence, target.future_actions, candidates=k, candidate_seed=seed)
        return output.final.weights[0], output.final.mean[0, :, 1, :3], output.hypotheses[0, :, 1, :3]
    if mode == "kept-modes":
        output = model(evidence, target.future_actions, candidates=min(k, cap))
        return output.final.weights[0], output.final.mean[0, :, 1, :3], output.final.mean[0, :, 1, :3]
    # forwards (O5, one pass): K forwards with dropout active (training mode; the prediction head's
    # sampling noise, the only other training-mode difference, is kept on its fixed evaluation draw),
    # pooled as an equal-weight mixture of the K final beliefs.
    torch.manual_seed(1_000_003 * seed + k)
    model.train()
    for module in model.modules():
        if hasattr(module, "_noise"):
            module.eval()
    try:
        outputs = [model(evidence, target.future_actions) for _ in range(k)]
    finally:
        model.eval()
    weights = torch.cat([o.final.weights[0] for o in outputs]) / k
    means = torch.cat([o.final.mean[0, :, 1, :3] for o in outputs])
    return weights, means, means


def evaluate(checkpoint: Path, data: Path, split: str, groups: Path | None, device: str,
             ks: list[int] | None = None, seeds: list[int] | None = None, k_mode: str = "auto") -> tuple[list[dict], dict]:
    state = load_checkpoint(checkpoint)
    cfg = config_from_dict(state["config"])
    torch.set_num_threads(cfg.train.cpu_threads)
    run_device = device_for(device)
    model, _ = build_model(cfg, state, run_device)
    model.eval()
    dataset = EpisodeDataset(data, split, cfg)
    if ks:
        k_mode, k_seeds, k_cap = k_settings(cfg, ks, seeds or [0], k_mode)
    scale = scales(cfg.model, run_device)
    specs = {}
    if groups is not None:
        for spec in json.loads((groups / "episodes.json").read_text())["episodes"]:
            specs[(spec["system_group_id"], spec["episode_id"].rsplit("-", 1)[-1])] = spec
    rows = []
    with torch.no_grad():
        for index in range(len(dataset)):
            evidence, target = collate_episodes([evaluation_sample(dataset, index, cfg)])
            evidence, target = evidence.to(run_device), target.to(run_device)
            output = model(evidence, target.future_actions)
            edges = {"tube_hole": _edge(output.edge_index, TUBE_HOLE), "tube_hand": _edge(output.edge_index, TUBE_HAND)}
            record = dataset.records[index]
            reference = json.loads(str(dataset.arrays(index, archives=True).archives["diagnosis_reference_json"]))
            run_id, fraction = split_query_episode_id(record["episode_id"])
            spec = specs.get((record["system_id"], run_id), {})
            row = {
                "system_id": record["system_id"],
                "episode_id": run_id,
                "query_fraction": fraction if fraction is not None else cfg.model.recorder_query_fractions[0],
                "query_time_s": reference["query_time_s"],
                "layer": spec.get("layer"),
                "pair_ids": spec.get("pair_ids", []),
                "family": _family(record["system_id"]),
                "true_offset_uv_mm": _true_offset_mm(reference),
                "true_tilt_uv_deg": reference["rotation_uv_deg"],
                "wall_contact": bool(target.contact_states[0, TUBE_HOLE[0], TUBE_HOLE[1]] == CONTACT_YES),
                "slip_in_window": bool(target.change_times[0, TUBE_HAND[0], TUBE_HAND[1]] != 0),
                "wall_began": bool(target.change_times[0, TUBE_HOLE[0], TUBE_HOLE[1]] != 0)
                if bool(target.change_valid[0, TUBE_HOLE[0], TUBE_HOLE[1]]) else None,
                "success": bool(target.future_success[0] > 0.5),
            }
            for name, (belief, prediction) in PASSES.items():
                values = _read(getattr(output, belief), getattr(output, prediction), edges, cfg.model)
                values["offset_uv_mm"] = _offset_mm(values.pop("hole_position_base_m"), reference)
                values["hypothesis_offsets_uv_mm"] = [_offset_mm(h, reference) for h in values.pop("hole_hypotheses_base_m")]
                tube = np.asarray(values.pop("tube_position_base_m")) - target.poses[0, 0, :3].cpu().numpy()
                values["tube_position_error_mm"] = float(np.linalg.norm(tube) * 1000)
                row[name] = values
            if ks:
                # H-C2b: final hole error at each test-time K (mean over the candidate seeds), and the
                # best single candidate's error; same keys as hyp_mech_gate.py's k_error rows.
                true = np.asarray(row["true_offset_uv_mm"])
                row["k_mode"], row["k_seeds"], row["k_cap"] = k_mode, k_seeds, k_cap
                row["k_q1_uv"], row["k_err_mm"], row["k_best_err_mm"] = {}, {}, {}
                for k in ks:
                    errors, best, first_uv = [], [], None
                    for seed in k_seeds:
                        weights, means, candidates = _k_forward(model, evidence, target, k_mode, k, seed, k_cap)
                        position = (weights[:, None] * means).sum(0) * scale[1, :3]
                        uv = _offset_mm(position.cpu().numpy(), reference)
                        first_uv = first_uv or uv
                        errors.append(float(np.linalg.norm(np.subtract(uv, true))))
                        best.append(min(float(np.linalg.norm(np.subtract(_offset_mm((c * scale[1, :3]).cpu().numpy(), reference), true)))
                                        for c in candidates))
                    row["k_q1_uv"][str(k)] = first_uv
                    row["k_err_mm"][str(k)] = float(np.mean(errors))
                    row["k_best_err_mm"][str(k)] = float(np.mean(best))
            rows.append(row)
    summary = summarize(rows)
    if ks:
        summary["k_curve"] = {"k_mode": k_mode, "k_seeds": k_seeds, "k_cap": k_cap, **k_summary(rows, ks)}
    fractions = sorted({r["query_fraction"] for r in rows})
    if len(fractions) > 1:
        summary["by_query_fraction"] = {f"{f:.2f}": summarize([r for r in rows if r["query_fraction"] == f]) for f in fractions}
    return rows, summary


def summarize(rows: list[dict]) -> dict:
    truth = np.asarray([r["true_offset_uv_mm"] for r in rows])
    summary: dict = {"episodes": len(rows), "nominal_hole_offset_mae_mm": float(np.abs(truth).mean()),
                     "nominal_hole_error_mm": float(np.linalg.norm(truth, axis=1).mean())}
    lateral = np.abs(truth[:, 0]) >= 0.3
    for name in PASSES:
        offset = np.asarray([r[name]["offset_uv_mm"] for r in rows])
        summary[name] = {
            "hole_offset_mae_mm": float(np.abs(offset - truth).mean()),
            "hole_error_mm": float(np.linalg.norm(offset - truth, axis=1).mean()),
            "tube_position_error_mm": float(np.mean([r[name]["tube_position_error_mm"] for r in rows])),
            "hole_offset_u_sign_accuracy": float((np.sign(offset[lateral, 0]) == np.sign(truth[lateral, 0])).mean()) if lateral.any() else None,
            "wall_contact_auroc": binary_auroc([r[name]["p_wall_contact"] for r in rows], [r["wall_contact"] for r in rows]),
            "slip_in_window_auroc": binary_auroc([r[name]["p_slip_in_window"] for r in rows], [r["slip_in_window"] for r in rows]),
            "wall_began_auroc": binary_auroc([r[name]["p_wall_began"] for r in rows if r.get("wall_began") is not None],
                                             [r["wall_began"] for r in rows if r.get("wall_began") is not None]),
            "success_auroc": binary_auroc([r[name]["p_success"] for r in rows], [r["success"] for r in rows]),
            "success_brier": float(np.mean([(r[name]["p_success"] - r["success"]) ** 2 for r in rows])),
        }
    # Pairs: the believed offsets of the two episodes should differ along the true difference.
    # v2.1 direction pairs differ in u only (+u vs -u), v3 ones are h vs -h in any direction,
    # v3 prefix pairs (u, v) vs (u, -v); pairs whose true offsets coincide are skipped.
    for kind in ("direction", "prefix"):
        pairs = defaultdict(list)
        for r in rows:
            for pair in r["pair_ids"]:
                if pair.endswith(f"-pair-{kind}"):
                    pairs[(pair, r["query_fraction"])].append(r)
        complete = []
        for members in pairs.values():
            if len(members) != 2:
                continue
            plus, minus = sorted(members, key=lambda r: (-r["true_offset_uv_mm"][0], -r["true_offset_uv_mm"][1]))
            delta = np.subtract(plus["true_offset_uv_mm"], minus["true_offset_uv_mm"])
            if np.linalg.norm(delta) >= 0.05:
                complete.append((plus, minus, delta / np.linalg.norm(delta)))
        summary[f"{kind}_pairs"] = len(complete)
        # Order accuracy saturates once beliefs follow the evidence, so the pair difference is
        # also scored against the true one (believed minus true, mm), on all pairs and on pairs
        # whose holes are close (true difference <= 1 mm), and the believed separation is
        # reported next to the true one: before the touch that tells a prefix pair apart
        # (queries between touches) the believed separation should be near zero.
        close = [item for item in complete
                 if np.linalg.norm(np.subtract(item[0]["true_offset_uv_mm"], item[1]["true_offset_uv_mm"])) <= 1.0]
        summary[f"{kind}_pairs_close"] = len(close)
        if complete:
            summary[f"{kind}_pair_true_separation_mm"] = float(np.mean(
                [np.linalg.norm(np.subtract(p["true_offset_uv_mm"], m["true_offset_uv_mm"])) for p, m, _ in complete]))
        for name in PASSES:
            if complete:
                gaps = [float(np.dot(np.subtract(plus[name]["offset_uv_mm"], minus[name]["offset_uv_mm"]), d))
                        for plus, minus, d in complete]
                summary[name][f"{kind}_pair_order_accuracy"] = float(np.mean([gap > 0 for gap in gaps]))
                summary[name][f"{kind}_pair_mean_gap_mm"] = float(np.mean(gaps))

                def diff_error(items):
                    return float(np.mean([np.linalg.norm(
                        np.subtract(p[name]["offset_uv_mm"], m[name]["offset_uv_mm"])
                        - np.subtract(p["true_offset_uv_mm"], m["true_offset_uv_mm"])) for p, m, _ in items]))
                summary[name][f"{kind}_pair_difference_error_mm"] = diff_error(complete)
                summary[name][f"{kind}_pair_believed_separation_mm"] = float(np.mean(
                    [np.linalg.norm(np.subtract(p[name]["offset_uv_mm"], m[name]["offset_uv_mm"])) for p, m, _ in complete]))
                if close:
                    summary[name][f"{kind}_pair_close_difference_error_mm"] = diff_error(close)
    summary["positive_rates"] = {key: float(np.mean([r[key] for r in rows])) for key in ("wall_contact", "slip_in_window", "success")}
    began = [r["wall_began"] for r in rows if r.get("wall_began") is not None]
    summary["positive_rates"]["wall_began"] = float(np.mean(began)) if began else None
    return summary


def k_summary(rows: list[dict], ks: list[int]) -> dict:
    """Mean final hole error and best-candidate error per K, overall and per query fraction."""
    def block(items):
        return {"k_err_mm": {str(k): float(np.mean([r["k_err_mm"][str(k)] for r in items])) for k in ks},
                "k_best_err_mm": {str(k): float(np.mean([r["k_best_err_mm"][str(k)] for r in items])) for k in ks},
                "episodes": len(items)}
    fractions = sorted({r["query_fraction"] for r in rows})
    return {**block(rows), "by_query_fraction": {f"{f:.2f}": block([r for r in rows if r["query_fraction"] == f]) for f in fractions}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--groups", type=Path, help="system-group manifest directory, for layers and pairs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", default="", help="test-time K list for the H-C2b curve, e.g. 1,3,5,9,17,33")
    parser.add_argument("--candidate-seed", default="0,1,2,3,4",
                        help="candidate (or dropout) seeds averaged at every K; drawn candidates and forwards only")
    parser.add_argument("--k-mode", default="auto", choices=["auto", "candidates", "kept-modes", "forwards"],
                        help="auto: drawn candidates for hypothesis_source=draws, else kept modes; forwards = O5")
    args = parser.parse_args()
    # V5 revision 10 section 6: only the 23 whitelisted O-arm runs may be scored on a test split
    sys.path.insert(0, str(Path(__file__).resolve().parent / "p_layer_v3"))
    from v5_unblind_check import require_whitelisted
    require_whitelisted(args.checkpoint, args.split)
    ks = [int(k) for k in args.candidates.split(",") if k]
    seeds = [int(s) for s in args.candidate_seed.split(",") if s]
    rows, summary = evaluate(args.checkpoint, args.data, args.split, args.groups, args.device, ks, seeds, args.k_mode)
    summary.update({"checkpoint": str(args.checkpoint), "data": str(args.data), "split": args.split})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
