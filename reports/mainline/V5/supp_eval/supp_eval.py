"""V5 revision 10 section 3.2/3.3/3.6 supplementary evaluation: per-episode hole-C mean and covariance (method3, DRAFT).

Target place: scripts/p_layer_v3/v5_supp_eval.py (draft kept in CageArchives/rch-pfn/team-20261212/method/supp_eval/).
Read-only: imports src/rch_pfn and scripts/mainline_eval.py, changes neither. The validation and test splits go
through exactly the same code path; a test split first calls require_whitelisted() from
scripts/p_layer_v3/v5_unblind_check.py (main d428094) and refuses (fail closed) if that module is missing.

  python v5_supp_eval.py --checkpoint runs/mainline/V5-O1-s0/best.pt --data DATA --split val --mode single --output OUT
  python v5_supp_eval.py --checkpoint runs/mainline/V5-O5-s0/best.pt --data DATA --split val --mode forwards --output OUT

single (O1): mu, Sigma of hole C straight from the final JointBelief. The belief is a mixture of `modes` Gaussians
  sharing low-rank covariance; mu = sum_m w_m mu_m, Sigma = sum_m w_m Sigma_m + sum_m w_m (mu_m - mu)(mu_m - mu)^T
  (exact moments of the mixture; with one mode this is the component itself). Sigma_m = diag + F F^T restricted to
  slot 1 (hole) xyz, scaled to metres, projected on the station u/v axes, in mm.
forwards (O5): K = 9 stochastic forwards with dropout active, dropout seed 0, the same seeding and train/eval
  switching as scripts/mainline_eval.py _k_forward (torch.manual_seed(1_000_003 * seed + K)); every forward's
  (mu_k, Sigma_k) is kept (each collapsed over its modes as above) and the ensemble uses the law of total variance
  mu_ens = mean_k mu_k, Sigma_ens = mean_k Sigma_k + mean_k (mu_k - mu_ens)(mu_k - mu_ens)^T  (revision 10 section 3.2).
Per row: e = mu - true (hole C offset, mm, station u/v), m2 = e^T Sigma^-1 e, covered = m2 <= 5.991,
  det(Sigma)^(1/4) (mm). Also clearance mean/std when the model reads clearance (section 3.6, report only).
Clearance (v2, method team-20261213): the head is trained as a mode mixture of normals (losses.clearance_nll), so the
  reported mean/std are the mixture's exact moments (std includes the spread between modes; the old weighted average
  of the mode stds is kept as clearance_std_avg_mm). O5 reports the clearance of the equal-weight mixture of all K
  forwards' modes. With a valid clearance target the row also gets clearance_true_mm, clearance_pit (mixture CDF at
  the truth) and clearance_covered (central 95% interval of the mixture: 0.025 <= pit <= 0.975), the main measure
  (lead ruling 裁定-间隙覆盖口径.md). Report-only comparisons: clearance_covered_total_1p96 (|true - mean| <= 1.96 x
  the mixture's total std) and clearance_covered_avg_1p96 (same with the old weighted-average std).
Writes OUT/episodes.jsonl and OUT/summary.json (numbers only).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

CHI2_2_95 = 5.991
K_TRAIN = 9           # pre-registered K_train (revision 10 section 3.2)
DROPOUT_SEED = 0      # candidate (dropout) seed 0
HOLE_SLOT = 1
TEST_SPLITS = frozenset({"test_system", "test_composition", "test-system", "test-composition"})


def _repo_root(arg: Path | None) -> Path:
    if arg is not None:
        return arg.resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:  # deployed under scripts/p_layer_v3/ or scripts/
        if (parent / "scripts" / "mainline_eval.py").is_file() and (parent / "src" / "rch_pfn").is_dir():
            return parent
    raise SystemExit("cannot locate the repository root; pass --repo-root")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def guard_split(checkpoint: Path, split: str, root: Path) -> None:
    """Test splits: whitelist check before anything is read; fail closed when the check module is absent."""
    if split not in TEST_SPLITS:
        return
    check = root / "scripts" / "p_layer_v3" / "v5_unblind_check.py"
    if not check.is_file():
        raise SystemExit(f"refusing test evaluation: {check} missing (revision 10 section 6 not deployed)")
    _load("v5_unblind_check", check).require_whitelisted(checkpoint, split)


# ---------- pure numerics (unit-tested) ----------

def mixture_moments(weights: np.ndarray, means: np.ndarray, covs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of a Gaussian mixture (law of total variance). weights [M] (sum 1), means [M,d], covs [M,d,d]."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    mu = (w[:, None] * means).sum(0)
    d = means - mu
    return mu, (w[:, None, None] * covs).sum(0) + (w[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0)


def ensemble_moments(means: np.ndarray, covs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Revision 10 section 3.2: equal-weight total-variance ensemble of K forwards."""
    k = len(means)
    return mixture_moments(np.full(k, 1.0 / k), np.asarray(means, float), np.asarray(covs, float))


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    from math import erf, sqrt
    return np.array([0.5 * (1.0 + erf(v / sqrt(2.0))) for v in np.ravel(x)]).reshape(np.shape(x))


def clearance_mixture(weights, means, stds, true: float | None = None) -> dict:
    """Section 3.6 (report only): clearance of a 1-D normal mixture. Exact mixture mean and std (law of total
    variance), the old weighted average of the component stds for comparison, and with a truth the mixture CDF
    at it (pit) and whether it lies in the central 95% interval."""
    w = np.asarray(weights, float); w = w / w.sum()
    m = np.asarray(means, float); s = np.asarray(stds, float)
    mu = float((w * m).sum())
    out = {"clearance_mean_mm": mu, "clearance_std_mm": float(np.sqrt((w * (s ** 2 + (m - mu) ** 2)).sum())),
           "clearance_std_avg_mm": float((w * s).sum())}
    if true is not None:
        pit = float((w * _normal_cdf((float(true) - m) / s)).sum())
        z = abs(float(true) - mu)
        out.update({"clearance_true_mm": float(true), "clearance_pit": pit, "clearance_covered": bool(0.025 <= pit <= 0.975),
                    "clearance_covered_total_1p96": bool(z <= 1.96 * out["clearance_std_mm"]),      # report only
                    "clearance_covered_avg_1p96": bool(z <= 1.96 * out["clearance_std_avg_mm"])})   # report only
    return out


def coverage_stats(mu: np.ndarray, cov: np.ndarray, true: np.ndarray) -> dict:
    e = np.asarray(mu, float) - np.asarray(true, float)
    m2 = float(e @ np.linalg.solve(cov, e))
    det = float(np.linalg.det(cov))
    return {"error_uv_mm": e.tolist(), "mahalanobis2": m2, "covered": bool(m2 <= CHI2_2_95),
            "det_quarter_mm": det ** 0.25 if det > 0 else float("nan")}


def hole_uv_moments(belief, scale_xyz: torch.Tensor, axes_uv: np.ndarray, nominal: np.ndarray):
    """Per-mode hole-C mean offset [M,2] (mm, station u/v, minus the nominal mouth) and covariance [M,2,2] (mm^2),
    and the mode weights [M], of a batch-one JointBelief."""
    lo = HOLE_SLOT * 6
    w = belief.weights[0].double().cpu().numpy()
    mean = (belief.mean[0, :, HOLE_SLOT, :3] * scale_xyz).double().cpu().numpy()             # [M,3] metres
    diag = belief.diagonal[0, :, lo:lo + 3].double().cpu()                                   # [M,3]
    fac = belief.factor[0, :, lo:lo + 3, :].double().cpu()                                   # [M,3,R]
    cov_n = torch.diag_embed(diag) + fac @ fac.transpose(-1, -2)                              # normalized chart
    s = scale_xyz.double().cpu()
    cov = (s[None, :, None] * cov_n * s[None, None, :]).numpy()                               # metres^2
    a = np.asarray(axes_uv, float) * 1000.0                                                   # [2,3] m -> mm
    mu_uv = (mean - nominal[None]) @ a.T
    cov_uv = a[None] @ cov @ a.T[None]
    return w, mu_uv, cov_uv


# ---------- evaluation ----------

def evaluate(checkpoint: Path, data: Path, split: str, mode: str, device: str, root: Path,
             k: int = K_TRAIN, seed: int = DROPOUT_SEED, limit: int | None = None) -> tuple[list[dict], dict]:
    sys.path.insert(0, str(root / "src"))
    me = _load("mainline_eval", root / "scripts" / "mainline_eval.py")
    from rch_pfn.config import config_from_dict
    from rch_pfn.data import EpisodeDataset, collate_episodes
    from rch_pfn.data.labutopia import split_query_episode_id
    from rch_pfn.losses import scales
    from rch_pfn.runner import build_model, device_for, evaluation_sample, load_checkpoint

    state = load_checkpoint(checkpoint)
    cfg = config_from_dict(state["config"])
    torch.set_num_threads(cfg.train.cpu_threads)
    run_device = device_for(device)
    if mode == "forwards":
        me.k_settings(cfg, [k], [seed], "forwards")  # same refusal as mainline_eval: needs rounds 1 + dropout > 0
    model, _ = build_model(cfg, state, run_device)
    model.eval()
    dataset = EpisodeDataset(data, split, cfg)
    scale_xyz = scales(cfg.model, run_device)[HOLE_SLOT, :3]
    rows = []
    stop = len(dataset) if limit is None else min(limit, len(dataset))
    with torch.no_grad():
        for index in range(stop):
            evidence, target = collate_episodes([evaluation_sample(dataset, index, cfg)])
            evidence, target = evidence.to(run_device), target.to(run_device)
            record = dataset.records[index]
            reference = json.loads(str(dataset.arrays(index, archives=True).archives["diagnosis_reference_json"]))
            axes = np.asarray([reference["station_axes_base"][n] for n in ("u", "v")], float)
            nominal = np.asarray(reference["nominal_mouth_base_m"], float)
            true = np.asarray(me._true_offset_mm(reference), float)
            c_true = None
            if getattr(target, "clearance", None) is not None and target.clearance_valid is not None and bool(target.clearance_valid[0]):
                c_true = float(target.clearance[0])
            run_id, fraction = split_query_episode_id(record["episode_id"])
            row = {"system_id": record["system_id"], "episode_id": run_id,
                   "query_fraction": fraction if fraction is not None else cfg.model.recorder_query_fractions[0],
                   "family": me._family(record["system_id"]), "true_offset_uv_mm": true.tolist(), "mode": mode}
            if mode == "single":
                output = model(evidence, target.future_actions)
                w, mus, covs = hole_uv_moments(output.final, scale_xyz, axes, nominal)
                mu, cov = mixture_moments(w, mus, covs)
                row.update({"modes": len(w), "mode_weights": w.tolist()})
                belief = output.final
                clear = None if belief.clearance_mean is None else (
                    belief.weights[0], belief.clearance_mean[0], belief.clearance_std[0])
            else:
                # identical to mainline_eval._k_forward (forwards branch): seed, train mode, _noise modules in eval
                torch.manual_seed(1_000_003 * seed + k)
                model.train()
                for module in model.modules():
                    if hasattr(module, "_noise"):
                        module.eval()
                try:
                    outputs = [model(evidence, target.future_actions) for _ in range(k)]
                finally:
                    model.eval()
                per = []
                for o in outputs:
                    w, mus, covs = hole_uv_moments(o.final, scale_xyz, axes, nominal)
                    per.append((w, *mixture_moments(w, mus, covs)))
                mu, cov = ensemble_moments(np.stack([p[1] for p in per]), np.stack([p[2] for p in per]))
                row.update({"k": k, "dropout_seed": seed, "modes": len(per[0][0]),
                            "forwards": [{"mu_uv_mm": p[1].tolist(), "sigma_uv_mm2": p[2].tolist(),
                                          **{f"single_{key}": val for key, val in coverage_stats(p[1], p[2], true).items()
                                             if key != "error_uv_mm"}} for p in per]})
                belief = None
                clear = None if outputs[0].final.clearance_mean is None else (
                    torch.cat([o.final.weights[0] / k for o in outputs]),
                    torch.cat([o.final.clearance_mean[0] for o in outputs]),
                    torch.cat([o.final.clearance_std[0] for o in outputs]))
            row.update({"mu_uv_mm": mu.tolist(), "sigma_uv_mm2": cov.tolist(), **coverage_stats(mu, cov, true)})
            if clear is not None:
                row.update(clearance_mixture(*(t.double().cpu().numpy() for t in clear), true=c_true))
            rows.append(row)
    return rows, summarize(rows)


def summarize(rows: list[dict]) -> dict:
    out = {"rows": len(rows), "chi2_2_95": CHI2_2_95}
    if not rows:
        return out
    def block(items):
        out = {"rows": len(items), "coverage": float(np.mean([r["covered"] for r in items])),
               "median_det_quarter_mm": float(np.nanmedian([r["det_quarter_mm"] for r in items])),
               "median_error_mm": float(np.median([np.linalg.norm(r["error_uv_mm"]) for r in items]))}
        labelled = [r for r in items if "clearance_covered" in r]
        if labelled:  # section 3.6, report only
            out.update({"clearance_rows": len(labelled),
                        "clearance_coverage": float(np.mean([r["clearance_covered"] for r in labelled])),
                        "clearance_coverage_total_1p96": float(np.mean([r["clearance_covered_total_1p96"] for r in labelled])),
                        "clearance_coverage_avg_1p96": float(np.mean([r["clearance_covered_avg_1p96"] for r in labelled])),
                        "clearance_median_std_mm": float(np.median([r["clearance_std_mm"] for r in labelled]))})
        return out
    out["all"] = block(rows)
    out["by_family"] = {f: block([r for r in rows if r["family"] == f]) for f in sorted({str(r["family"]) for r in rows})}
    fr = sorted({r["query_fraction"] for r in rows})
    if len(fr) > 1:
        out["by_query_fraction"] = {f"{f:.2f}": block([r for r in rows if r["query_fraction"] == f]) for f in fr}
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--mode", required=True, choices=["single", "forwards"], help="single = O1, forwards = O5")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--repo-root", type=Path)
    p.add_argument("--limit", type=int, help="first N records only (smoke tests; never for the registered evaluation)")
    a = p.parse_args()
    root = _repo_root(a.repo_root)
    guard_split(a.checkpoint, a.split, root)  # before anything is read
    rows, summary = evaluate(a.checkpoint, a.data, a.split, a.mode, a.device, root, limit=a.limit)
    summary.update({"checkpoint": str(a.checkpoint), "checkpoint_sha256": _sha(a.checkpoint), "data": str(a.data),
                    "split": a.split, "mode": a.mode, "k": K_TRAIN if a.mode == "forwards" else None,
                    "dropout_seed": DROPOUT_SEED if a.mode == "forwards" else None, "limit": a.limit,
                    "script_sha256": _sha(Path(__file__))})
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
