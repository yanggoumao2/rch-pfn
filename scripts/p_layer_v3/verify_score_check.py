"""Revision 8 mechanism test (b): does the verification score predict the error? (diagnose, 2026-12-13)

"Guess, then verify": the first pass guesses K candidates, the forward model rehearses the history
under each one (reread_forward_model). If verification carries information, a record whose best
explanation still leaves a large rehearsal residual should be a record with a large error, and the
residual should predict the error better than the first pass's own reported uncertainty.

  run        one checkpoint on one split -> one JSONL row per record: system, family, query fraction,
             the C-hole error of the final mixture mean (mm, u/v; the main metric's quantity), the
             verification scores and the baseline. Read-only, CPU. Refuses the V5 dev set before n*
             (hyp_mech_gate.nstar_guard), any test split before logs/mainline/v5/UNBLIND_TEST, and a test
             split whose --out file already exists (evaluated once).
  summarize  the rows of the 5 seeds of one arm -> the pre-registered statistics and verdict.

Scores (code-verified copy of model.py lines 799-802, reread_forward_model):
  r_k   = sum_{e,l} reconstruction_error[k,e,l] / count / scale  (= -fit_k, >= 0, larger = worse)
          count = (#valid steps) * #edges,  scale = mean over valid steps and edges of |token|^2 / D
  s_min = min_k r_k            PRIMARY: the residual of the best explanation
  s_w   = sum_k w_k r_k        reported only (the final weights w are themselves set by fit)
  s_base = first-pass self-reported std of the hole position in u/v (mm): sqrt(trace) of the first
          belief's mixture covariance of node 1 xyz, projected on the station u/v axes. BASELINE.

Statistics (summarize) at the primary query fraction (0.0, insertion 0 %, after B):
  rho        Spearman(score, error) within each family, per seed; Fisher z pooled over families with
             weights n - 3; plain mean of z over seeds; back-transformed. rho_base: the same with s_base.
  interval   paired bootstrap (one draw shared by all seeds), within each family, B = 10000, seed
             20261213; unit = system (whole groups) for the verdict; one-sided 95 % lower end = 5th pct.
  judge      (out-of-range test set, at unblinding, once): PASS iff rho >= 0.30, lower end > 0 and
             rho - rho_base > 0 (point estimate); CANNOT_JUDGE (counts as not passed) below 100
             effective episodes; FAIL otherwise.
  preview    (V5 dev set, after n*): the same numbers, verdict "PREVIEW" - never a verdict; flagged
             underpowered below 100 effective episodes.
  reported   AUROC of the score for the top 20 % errors of the family; s_w; the other query fractions.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]  # p_layer_v3, scripts

RULE = {
    "fraction": 0.0,          # primary query time: insertion 0 % (after B), the main metric's time
    "score": "s_min",         # primary score: residual of the best candidate
    "baseline": "s_base",     # first-pass self-reported std
    "rho_min": 0.30,
    "min_episodes": 100,      # effective episodes for a verdict = max(100, power n_min 68)
    "power": 0.8,
    "alpha": 0.05,
    "top_share": 0.2,
    "bootstrap": 10000,
    "bootstrap_seed": 20261213,
    "judge_unit": "system",
}
SCORES = ("s_min", "s_w", "s_base")
FAMILY = re.compile(r"-fam-([a-z])-", re.IGNORECASE)


# ---------------------------------------------------------------- pure analysis (tested) ----

def verification_scores(rec_err: np.ndarray, context: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """[K,E,L] reconstruction error, [E,L,D] evidence tokens, [L] valid -> r_k [K] (model.py fit, sign flipped)."""
    v = valid.astype(float)
    edges = context.shape[0]
    count = max(v.sum() * edges, 1.0)
    scale = float((np.square(context).mean(-1) * v[None]).sum() / count)
    return rec_err.sum((-1, -2)) / count / max(scale, 1e-6)


def record_scores(r: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """(s_w, s_min) of one record from its candidate residuals r [K] and final weights w [K]."""
    w = np.asarray(w, float) / np.sum(w)
    return float((w * r).sum()), float(np.min(r))


def mixture_uv_std_mm(weights, mean_m, cov_m2, axes_uv) -> float:
    """First-pass self-reported std (mm): sqrt(trace) of the mixture covariance of a 3-d position,
    projected on the u/v axes. weights [K], mean_m [K,3], cov_m2 [K,3,3], axes_uv [2,3] unit vectors."""
    w = np.asarray(weights, float) / np.sum(weights)
    mean_m, cov_m2, a = np.asarray(mean_m, float), np.asarray(cov_m2, float), np.asarray(axes_uv, float)
    mu = (w[:, None] * mean_m).sum(0)
    d = mean_m - mu
    total = (w[:, None, None] * (cov_m2 + d[:, :, None] * d[:, None, :])).sum(0)
    return float(math.sqrt(max(np.trace(a @ total @ a.T), 0.0)) * 1000)


def rank(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share their mean rank), 0-based."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    start = np.r_[True, xs[1:] != xs[:-1]]          # first position of each run of equal values
    group = np.cumsum(start) - 1
    first = np.flatnonzero(start)
    last = np.r_[first[1:], len(x)] - 1
    ranks = np.empty(len(x))
    ranks[order] = ((first + last) / 2)[group]
    return ranks


def spearman(x, y) -> float:
    rx, ry = rank(x), rank(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 0 else 0.0


def auroc(score, positive) -> float:
    """P(score of a positive > score of a negative), ties count one half."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    if positive.all() or not positive.any():
        return float("nan")
    r = rank(score) + 1
    n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def top_errors(error, share: float = RULE["top_share"]) -> np.ndarray:
    """The ceil(share * n) largest errors of one family."""
    error = np.asarray(error, float)
    k = max(1, math.ceil(share * len(error)))
    out = np.zeros(len(error), bool)
    out[np.argsort(-error, kind="mergesort")[:k]] = True
    return out


def n_min(rho: float = RULE["rho_min"], alpha: float = RULE["alpha"], power: float = RULE["power"]) -> int:
    """Episodes needed to detect rank correlation rho (Fisher z, one-sided): ((z_a + z_b) / atanh rho)^2 + 3."""
    from statistics import NormalDist

    z = NormalDist().inv_cdf(1 - alpha) + NormalDist().inv_cdf(power)
    return math.ceil((z / math.atanh(rho)) ** 2 + 3)


def pooled_statistics(table: dict, score_key: str = RULE["score"]) -> dict:
    """table[seed][family] = {"episode": [...], "score": {...}, "error": [...]}, the same episodes per seed and family.
    Returns rho (Fisher-z pooled over families with weights n - 3, then averaged over seeds) and AUROC."""
    zs, aucs = [], []
    for fams in table.values():
        num = den = anum = 0.0
        for f in fams.values():
            n = len(f["error"])
            if n < 4:
                continue
            rho = max(min(spearman(f[score_key], f["error"]), 0.999999), -0.999999)
            num += (n - 3) * math.atanh(rho)
            den += n - 3
            a = auroc(f[score_key], top_errors(f["error"]))
            if not math.isnan(a):
                anum += (n - 3) * a
        if den:
            zs.append(num / den)
            aucs.append(anum / den)
    if not zs:
        return {"rho": float("nan"), "auroc": float("nan")}
    return {"rho": float(math.tanh(np.mean(zs))), "auroc": float(np.mean(aucs))}


def bootstrap(table: dict, score_key: str = RULE["score"], draws: int = RULE["bootstrap"],
              seed: int = RULE["bootstrap_seed"], unit: str = "episode") -> np.ndarray:
    """Paired bootstrap of pooled rho, the same draw for every seed, within each family. unit "episode"
    resamples episodes; unit "system" resamples whole systems (all their episodes), for sets with several
    systems per family (the out-of-range test set: 6 per family)."""
    rng = np.random.default_rng(seed)
    first = next(iter(table.values()))
    groups = {}
    for fam, f in first.items():
        keys = [e.split("/")[0] if unit == "system" else e for e in f["episode"]]
        uniq = sorted(set(keys))
        groups[fam] = [np.flatnonzero(np.asarray(keys) == u) for u in uniq]
    out = np.empty(draws)
    for b in range(draws):
        pick = {fam: np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]) for fam, g in groups.items()}
        sub = {s: {fam: {k: np.asarray(v)[pick[fam]] for k, v in f.items() if k in (score_key, "error")}
                   for fam, f in fams.items()} for s, fams in table.items()}
        out[b] = pooled_statistics(sub, score_key)["rho"]
    return out


def effective_episodes(table: dict) -> int:
    return sum(len(f["error"]) for f in next(iter(table.values())).values())


def verdict(table: dict, role: str, unit: str, score_key: str = RULE["score"], draws: int = RULE["bootstrap"]) -> dict:
    """role judge: PASS / FAIL / CANNOT_JUDGE; role preview: the same numbers, verdict PREVIEW."""
    if role not in ("judge", "preview"):
        raise ValueError(role)
    if role == "judge" and unit != RULE["judge_unit"]:
        raise ValueError("the verdict resamples whole systems (unit=system)")
    stats = pooled_statistics(table, score_key)
    base = pooled_statistics(table, RULE["baseline"])
    lower = float(np.nanpercentile(bootstrap(table, score_key, draws, unit=unit), 100 * RULE["alpha"]))
    episodes = effective_episodes(table)
    if role == "preview":
        decision = "PREVIEW"
    elif episodes < RULE["min_episodes"]:
        decision = "CANNOT_JUDGE"
    else:
        ok = stats["rho"] >= RULE["rho_min"] and lower > 0 and stats["rho"] - base["rho"] > 0
        decision = "PASS" if ok else "FAIL"
    return {"score": score_key, "rho": stats["rho"], "rho_lower_one_sided_95": lower, "rho_base": base["rho"],
            "rho_minus_base": stats["rho"] - base["rho"], "auroc_top20": stats["auroc"], "auroc_top20_base": base["auroc"],
            "episodes": episodes, "underpowered": episodes < RULE["min_episodes"], "seeds": len(table), "n_min_power": n_min(), "resample_unit": unit,
            "verdict": decision}


def build_table(rows: list[dict], fraction: float) -> dict:
    """JSONL rows (several seeds) -> table[seed][family]; checks every seed has the same episodes."""
    table: dict = {}
    for r in rows:
        if round(r["query_fraction"], 3) != round(fraction, 3):
            continue
        fam = table.setdefault(r["seed_tag"], {}).setdefault(r["family"], {"episode": [], "error": [], **{k: [] for k in SCORES}})
        if not all(math.isfinite(r[k]) for k in ("error", *SCORES)):
            raise ValueError(f"non-finite value in {r['system_id']}/{r['episode_id']}")
        fam["episode"].append(f"{r['system_id']}/{r['episode_id']}")
        for k in ("error", *SCORES):
            fam[k].append(r[k])
    for fams in table.values():  # one order per family, by episode
        for f in fams.values():
            order = np.argsort(f["episode"], kind="mergesort")
            for k in list(f):
                f[k] = [f[k][i] for i in order]
    seeds = list(table.values())
    for fams in seeds[1:]:
        if {k: v["episode"] for k, v in fams.items()} != {k: v["episode"] for k, v in seeds[0].items()}:
            raise ValueError("seeds do not cover the same episodes; the bootstrap is paired by episode")
    return table


def unblind_guard(split: str, v5_log: Path) -> str | None:
    """Test splits only after the lead's unblinding switch (pre-registration section 6)."""
    if split.startswith("test") and not (Path(v5_log) / "UNBLIND_TEST").is_file():
        return f"refusing split {split}: {Path(v5_log) / 'UNBLIND_TEST'} does not exist"
    return None


def once_guard(split: str, out: Path) -> str | None:
    """The out-of-range test set is evaluated once: refuse when the output file already exists."""
    if split.startswith("test") and Path(out).exists():
        return f"refusing split {split}: {out} already exists (the test set is evaluated once)"
    return None


# ---------------------------------------------------------------- model run (not unit-tested) ----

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
    if not cfg.model.reread_forward_model:
        raise SystemExit("this arm has no forward model (reread_forward_model false): no verification score")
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
            context, _, _, valid = out.evidence_targets
            r = verification_scores(out.reconstruction_error[0].numpy(), context[0].numpy(), valid[0].numpy())
            w = out.final.weights[0].numpy()
            s_w, s_min = record_scores(r, w)
            first = out.first  # first-pass self-reported uncertainty of node 1 (hole) xyz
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
                                 "r": r.tolist(), "w": w.tolist()}) + "\n")


def summarize(args) -> None:
    rows = [json.loads(line) for p in args.rows for line in open(p) if line.strip()]
    fractions = sorted({round(r["query_fraction"], 3) for r in rows})
    out = {"rule": RULE, "role": args.role, "files": [str(p) for p in args.rows], "by_fraction": {}}
    for f in fractions:
        table = build_table(rows, f)
        primary = round(f, 3) == round(RULE["fraction"], 3)
        role = args.role if primary else "preview"  # other query times are reported only
        out["by_fraction"][str(f)] = {"primary": primary,
                                      "s_min": verdict(table, role, args.unit, "s_min", args.draws),
                                      "s_w (reported only)": verdict(table, "preview", args.unit, "s_w", args.draws)}
    main = out["by_fraction"].get(str(round(RULE["fraction"], 3)))
    out["verdict"] = main["s_min"]["verdict"] if main else "CANNOT_JUDGE"
    text = json.dumps(out, indent=1)
    if args.output:
        Path(args.output).write_text(text)
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--seed-tag", required=True, help="e.g. V5-M-s0; rows of one seed share it")
    r.add_argument("--data", required=True)
    r.add_argument("--split", required=True)
    r.add_argument("--fractions", default="0.0,-0.5")
    r.add_argument("--v5-log", default="logs/mainline/v5")
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("rows", nargs="+", type=Path)
    s.add_argument("--draws", type=int, default=RULE["bootstrap"])
    s.add_argument("--role", choices=("judge", "preview"), required=True,
                   help="judge: out-of-range test set at unblinding; preview: V5 dev set after n*, no verdict")
    s.add_argument("--unit", choices=("episode", "system"), required=True,
                   help="bootstrap unit: system for the verdict; episode allowed for the dev preview (one system per family)")
    s.add_argument("--output", type=Path)
    a = p.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
