"""Revision 8 test (b) on the new M (revision 9): read the model's own per-candidate fit (diagnose, 2026-12-13).

The new M rehearses the history in the raw physical signal space, normalised by per-channel noise,
and adds that fit to each candidate's score. The token-space recomputation in verify_score_check.py
(model.py lines 799-802 of the old M) does not apply, so this file reads the fit the model itself
outputs (ModelOutput.FIT_FIELD, [B,K], larger = better, no learned coefficient) and never recomputes it:

  r_k = -fit_k  (>= 0 for a chi-square-type fit; larger = worse)   s_min = min_k r_k (PRIMARY)   s_w = sum_k w_k r_k

The learned candidate scores s_k are NOT used: softmax is shift-invariant, so their level is not
comparable between episodes. Everything else - the error, the baseline s_base, the guards (n*, unblinding,
evaluated once) and the statistics - is verify_score_check.py unchanged: the rows written here have the
same fields, and `verify_score_check.py summarize` reads them as they are. verify_score_check.py itself
(committed cd7b16e) is not modified; the old M keeps its path bit for bit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]  # p_layer_v3, scripts

from verify_score_check import FAMILY, mixture_uv_std_mm, once_guard, unblind_guard  # noqa: E402

FIT_FIELD = "verification_fit"  # new M ModelOutput field, [B,K]; name fixed with method before the smoke


def fit_scores(fit, w) -> tuple[float, float, np.ndarray]:
    """(s_w, s_min, r) of one record from the model's per-candidate fit [K] and final weights w [K]."""
    fit, w = np.asarray(fit, float), np.asarray(w, float)
    if fit.ndim != 1 or fit.shape != w.shape:
        raise ValueError(f"fit {fit.shape} and weights {w.shape} must both be [K]")
    if not np.isfinite(fit).all():
        raise ValueError("non-finite per-candidate fit")
    r = -fit
    w = w / w.sum()
    return float((w * r).sum()), float(r.min()), r


def model_fit(out):
    """The per-candidate fit the model outputs, or a refusal: no field means no verification score."""
    fit = getattr(out, FIT_FIELD, None)
    if fit is None:
        raise SystemExit(f"model output has no {FIT_FIELD}: not a new-M checkpoint, use verify_score_check.py")
    return fit


def run(args) -> None:  # pragma: no cover - needs a checkpoint and data
    from hyp_mech_gate import nstar_guard

    for refusal in (nstar_guard(Path(args.data), args.split, Path(args.v5_log)), unblind_guard(args.split, Path(args.v5_log)),
                    once_guard(args.split, Path(args.out))):
        if refusal:
            raise SystemExit(refusal)
    import torch
    from mainline_eval import _offset_mm, _true_offset_mm

    from rch_pfn.config import config_from_dict
    from rch_pfn.data import EpisodeDataset, collate_episodes
    from rch_pfn.data.labutopia import split_query_episode_id
    from rch_pfn.losses import scales
    from rch_pfn.runner import build_model, evaluation_sample, load_checkpoint

    torch.set_num_threads(args.threads)
    state = load_checkpoint(Path(args.checkpoint))
    cfg = config_from_dict(state["config"])
    model, _ = build_model(cfg, state, torch.device("cpu"))
    model.eval()
    scale = scales(model.cfg, "cpu")
    ds = EpisodeDataset(Path(args.data), args.split, cfg)
    keep = {round(float(x), 3) for x in args.fractions.split(",")}
    with open(args.out, "w") as fh:
        for i in range(len(ds)):
            rec = ds.records[i]
            run_id, frac = split_query_episode_id(rec["episode_id"])
            if round(frac, 3) not in keep:
                continue
            ev, tg = collate_episodes([evaluation_sample(ds, i, cfg)])
            with torch.no_grad():
                out = model(ev, tg.future_actions)
            w = out.final.weights[0].numpy()
            s_w, s_min, r = fit_scores(model_fit(out)[0].numpy(), w)
            first = out.first  # first-pass self-reported uncertainty of node 1 (hole) xyz, as verify_score_check
            cov = torch.diag_embed(first.diagonal[0]) + first.factor[0] @ first.factor[0].transpose(-1, -2)
            sc = scale[1, :3]
            cov_m2 = (cov[:, 6:9, 6:9] * sc[:, None] * sc[None, :]).numpy()
            mean_m = (first.mean[0][:, 1, :3] * sc).numpy()
            ref = json.loads(str(ds.arrays(i, archives=True).archives["diagnosis_reference_json"]))
            if (ref.get("rotor_hole_offsets_uv_m") or {}).get("C") is None:
                raise SystemExit(f"no rotor hole C truth in {rec['system_id']}/{run_id}")
            q1 = ((out.final.weights[0][:, None] * out.final.mean[0][:, 1, :3] * scale[1, :3]).sum(0)).numpy()
            err = float(np.linalg.norm(np.subtract(_offset_mm(q1, ref), _true_offset_mm(ref))))
            axes = np.asarray([ref["station_axes_base"][a] for a in ("u", "v")], float)
            s_base = mixture_uv_std_mm(first.weights[0].numpy(), mean_m, cov_m2, axes)
            fam = FAMILY.search(rec["system_id"])
            fh.write(json.dumps({"seed_tag": args.seed_tag, "checkpoint": args.checkpoint, "system_id": rec["system_id"],
                                 "family": fam.group(1).lower() if fam else "?", "episode_id": run_id,
                                 "query_fraction": frac, "error": err, "s_min": s_min, "s_w": s_w, "s_base": s_base,
                                 "r": r.tolist(), "w": w.tolist(), "score_source": f"newM {FIT_FIELD}"}) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--seed-tag", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--fractions", default="0.0,-0.5")
    p.add_argument("--v5-log", default="logs/mainline/v5")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
