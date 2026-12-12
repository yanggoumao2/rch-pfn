"""Revision 8 mechanism test (a): does the final answer depend on verification? (method, 2026-12-13)

Intervention (reviewer ruling 裁定-检验a打乱什么.md, adopted by the lead): the candidates stay, only their
verification is swapped. The forward model's predicted evidence (conditioner.predict_evidence, [B,K,E,L,D])
is re-ordered over the K candidates by a derangement perm (perm[k] != k). Everything downstream is
recomputed by the unchanged model code from the re-ordered prediction: residual = context - expected,
the fit that moves the mode weights, M's reread values, M's query shift delta and attention bias
read_bias (computed from [hyp_k, residual_perm(k)]), O4b's residual summary. Candidate k keeps its own
embedding and pose and receives candidate perm[k]'s verification. One monkeypatch on the model instance,
src/rch_pfn untouched (V5 resumes need an unchanged source fingerprint). The same hook serves M, O4b and
O4 (O4: only its fit changes).

  run        one checkpoint on one split -> one JSONL row per record: system, family, query fraction, the
             C-hole error of the final mixture mean (mm, u/v; the main metric's quantity) unshuffled, and
             under each of the 10 derangements. CPU, read-only. Refuses: a test split before
             <v5-log>/UNBLIND_TEST; the V5 dev set before n* (hyp_mech_gate.nstar_guard); an existing
             --out (each run happens once).
  summarize  the rows of the 5 seeds of one arm -> statistics and verdict at the primary query time.

Statistics: per record, delta = mean over the 10 derangements of the error minus the unshuffled error;
per episode, the mean over seeds of delta and of the unshuffled error; then the mean over episodes.
PASS (role judge) iff delta_mean >= 0.10 x the unshuffled mean error and the one-sided 95 % lower end of a
bootstrap that resamples whole systems within each family (10000 draws, seed 20261213) is > 0;
CANNOT_JUDGE below 100 episodes; FAIL otherwise. Role preview: the same numbers, verdict PREVIEW.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]  # p_layer_v3, scripts

RULE = {
    "fraction": 0.0,          # primary query time: insertion 0 % (after B)
    "repeats": 10,            # derangements per record
    "perm_seed": 20261213,
    "min_relative": 0.10,     # delta >= 10 % of M's unshuffled error
    "min_episodes": 100,
    "alpha": 0.05,
    "bootstrap": 10000,
    "bootstrap_seed": 20261213,
    "judge_unit": "system",
}
ARMS = ("hypothesis", "late_fusion", "score")  # M, O4b, O4
FAMILY = re.compile(r"-fam-([a-z])-", re.IGNORECASE)


# ---------------------------------------------------------------- intervention (tested) ----


def derangements(keys: list[str], count: int, repeats: int = RULE["repeats"], seed: int = RULE["perm_seed"]):
    """[repeats, len(keys), count] torch long: uniform random derangements (no k with perm[k] == k) by
    rejection. A record's derangements depend only on (seed, key, count), never on batching or order;
    use "system/episode" keys (short episode ids repeat across systems)."""
    import torch

    if count < 2:
        raise ValueError("a derangement needs at least 2 candidates")
    out = torch.empty(repeats, len(keys), count, dtype=torch.long)
    identity = torch.arange(count)
    for j, key in enumerate(keys):
        digest = int(hashlib.sha256(f"{seed}:{count}:{key}".encode()).hexdigest()[:15], 16)
        generator = torch.Generator().manual_seed(digest)
        for r in range(repeats):
            while True:
                perm = torch.randperm(count, generator=generator)
                if not bool((perm == identity).any()):
                    break
            out[r, j] = perm
    return out


class VerificationShuffle:
    """Monkeypatch of model.conditioner.predict_evidence on one model instance. While ``perm`` ([B,K]
    long) is set, the predicted evidence of candidate k is replaced by that of candidate perm[k]; with
    perm None the original method's output is returned unchanged. ``remove()`` restores the method."""

    def __init__(self, model):
        cfg = model.cfg
        if not (cfg.rounds == 2 and cfg.hypothesis_source == "draws" and cfg.reread_forward_model
                and cfg.second_pass in ARMS):
            raise ValueError("verification shuffle needs drawn candidates, reread_forward_model and second_pass "
                             "hypothesis (M), late_fusion (O4b) or score (O4)")
        self.conditioner = model.conditioner
        self.original = model.conditioner.predict_evidence
        self.perm = None
        self.conditioner.predict_evidence = self._predict

    def _predict(self, explicit, actions, times):
        expected = self.original(explicit, actions, times)
        if self.perm is None:
            return expected
        import torch

        b, k = expected.shape[:2]
        perm = self.perm.to(expected.device)
        if perm.dtype != torch.long or tuple(perm.shape) != (b, k):
            raise ValueError(f"perm must be a long tensor of shape {(b, k)}")
        if not torch.equal(perm.sort(-1).values.cpu(), torch.arange(k).expand(b, -1)):
            raise ValueError("perm rows must each be a permutation of 0..K-1")
        return expected[torch.arange(b, device=expected.device)[:, None], perm]

    def remove(self) -> None:
        if self.conditioner.predict_evidence == self._predict:
            del self.conditioner.predict_evidence  # back to the class method


# ---------------------------------------------------------------- pure analysis (tested) ----


def build_table(rows: list[dict], fraction: float) -> dict:
    """JSONL rows (several seeds) -> {family: {"episode": [...], "e0": [...], "delta": [...]}}, each the
    mean over seeds; every seed must cover the same episodes."""
    per: dict = {}
    seeds: dict = {}
    for r in rows:
        if round(r["query_fraction"], 3) != round(fraction, 3):
            continue
        e0, shuffled = r["error"], r["error_shuffled"]
        if not (math.isfinite(e0) and shuffled and all(math.isfinite(x) for x in shuffled)):
            raise ValueError(f"non-finite or missing error in {r['system_id']}/{r['episode_id']}")
        key = (r["family"], f"{r['system_id']}/{r['episode_id']}")
        seeds.setdefault(r["seed_tag"], set()).add(key)
        per.setdefault(key, []).append((e0, float(np.mean(shuffled)) - e0))
    sets = list(seeds.values())
    if any(s != sets[0] for s in sets[1:]):
        raise ValueError("seeds do not cover the same episodes")
    table: dict = {}
    for (fam, episode), values in sorted(per.items()):
        f = table.setdefault(fam, {"episode": [], "e0": [], "delta": []})
        f["episode"].append(episode)
        f["e0"].append(float(np.mean([v[0] for v in values])))
        f["delta"].append(float(np.mean([v[1] for v in values])))
    return table


def means(table: dict, pick: dict | None = None) -> tuple[float, float]:
    """Mean delta and mean unshuffled error over episodes (all families pooled, every episode weight 1)."""
    d = np.concatenate([np.asarray(f["delta"])[pick[fam]] if pick else np.asarray(f["delta"]) for fam, f in table.items()])
    e = np.concatenate([np.asarray(f["e0"])[pick[fam]] if pick else np.asarray(f["e0"]) for fam, f in table.items()])
    return float(d.mean()), float(e.mean())


def bootstrap(table: dict, draws: int = RULE["bootstrap"], seed: int = RULE["bootstrap_seed"],
              unit: str = "system") -> np.ndarray:
    """Mean delta under resampling of whole systems (or episodes) within each family."""
    rng = np.random.default_rng(seed)
    groups = {}
    for fam, f in table.items():
        keys = [e.split("/")[0] if unit == "system" else e for e in f["episode"]]
        groups[fam] = [np.flatnonzero(np.asarray(keys) == u) for u in sorted(set(keys))]
    out = np.empty(draws)
    for b in range(draws):
        pick = {fam: np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]) for fam, g in groups.items()}
        out[b] = means(table, pick)[0]
    return out


def verdict(table: dict, role: str, unit: str = RULE["judge_unit"], draws: int = RULE["bootstrap"]) -> dict:
    if role not in ("judge", "preview"):
        raise ValueError(role)
    if role == "judge" and unit != RULE["judge_unit"]:
        raise ValueError("the verdict resamples whole systems (unit=system)")
    delta, e0 = means(table)
    lower = float(np.percentile(bootstrap(table, draws, unit=unit), 100 * RULE["alpha"]))
    episodes = sum(len(f["e0"]) for f in table.values())
    if role == "preview":
        decision = "PREVIEW"
    elif episodes < RULE["min_episodes"]:
        decision = "CANNOT_JUDGE"
    else:
        decision = "PASS" if delta >= RULE["min_relative"] * e0 and lower > 0 else "FAIL"
    return {"delta_mm": delta, "error_mm": e0, "delta_relative": delta / e0 if e0 else float("nan"),
            "delta_lower_one_sided_95": lower, "episodes": episodes, "resample_unit": unit, "verdict": decision}


# ---------------------------------------------------------------- guards (tested) ----


def unblind_guard(split: str, v5_log: Path) -> str | None:
    if split.startswith("test") and not (Path(v5_log) / "UNBLIND_TEST").is_file():
        return f"refusing split {split}: {Path(v5_log) / 'UNBLIND_TEST'} does not exist"
    return None


def once_guard(out: Path) -> str | None:
    if Path(out).exists():
        return f"refusing: {out} already exists (each run happens once; nothing is overwritten)"
    return None


# ---------------------------------------------------------------- model run (not unit-tested) ----


def run(args) -> None:  # pragma: no cover - needs a checkpoint and data
    from hyp_mech_gate import nstar_guard

    for refusal in (unblind_guard(args.split, Path(args.v5_log)), nstar_guard(Path(args.data), args.split, Path(args.v5_log)),
                    once_guard(Path(args.out))):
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
    shuffle = VerificationShuffle(model)
    k = cfg.model.hypothesis_candidates
    scale = scales(model.cfg, "cpu")
    ds = EpisodeDataset(Path(args.data), args.split, cfg)
    keep = {round(float(x), 3) for x in args.fractions.split(",")}

    def hole_error(out, ref) -> tuple[float, int]:
        w = out.final.weights[0]
        q1 = ((w[:, None] * out.final.mean[0][:, 1, :3] * scale[1, :3]).sum(0)).numpy()
        return float(np.linalg.norm(np.subtract(_offset_mm(q1, ref), _true_offset_mm(ref)))), int(w.argmax())

    with open(args.out, "x") as fh:
        for i in range(len(ds)):
            rec = ds.records[i]
            run_id, frac = split_query_episode_id(rec["episode_id"])
            if round(frac, 3) not in keep:
                continue
            ref = json.loads(str(ds.arrays(i, archives=True).archives["diagnosis_reference_json"]))
            if (ref.get("rotor_hole_offsets_uv_m") or {}).get("C") is None:
                raise SystemExit(f"no rotor hole C truth in {rec['system_id']}/{run_id}")
            ev, tg = collate_episodes([evaluation_sample(ds, i, cfg)])
            perms = derangements([f"{rec['system_id']}/{run_id}@{frac:.3f}"], k)[:, 0]
            with torch.no_grad():
                shuffle.perm = None
                e0, top0 = hole_error(model(ev, tg.future_actions), ref)
                shuffled, tops = [], []
                for perm in perms:
                    shuffle.perm = perm[None]
                    e, top = hole_error(model(ev, tg.future_actions), ref)
                    shuffled.append(e)
                    tops.append(top)
                shuffle.perm = None
            fam = FAMILY.search(rec["system_id"])
            fh.write(json.dumps({"seed_tag": args.seed_tag, "checkpoint": args.checkpoint, "arm": cfg.model.second_pass,
                                 "system_id": rec["system_id"], "family": fam.group(1).lower() if fam else "?",
                                 "episode_id": run_id, "query_fraction": frac, "error": e0, "error_shuffled": shuffled,
                                 "top_candidate": top0, "top_candidate_shuffled": tops,
                                 "perms": perms.tolist()}) + "\n")
    shuffle.remove()


def summarize(args) -> None:
    rows = [json.loads(line) for p in args.rows for line in open(p) if line.strip()]
    fractions = sorted({round(r["query_fraction"], 3) for r in rows})
    out = {"rule": RULE, "role": args.role, "files": [str(p) for p in args.rows], "by_fraction": {}}
    for f in fractions:
        primary = round(f, 3) == round(RULE["fraction"], 3)
        out["by_fraction"][str(f)] = {"primary": primary,
                                      **verdict(build_table(rows, f), args.role if primary else "preview", args.unit, args.draws)}
    main = out["by_fraction"].get(str(round(RULE["fraction"], 3)))
    out["verdict"] = main["verdict"] if main else "CANNOT_JUDGE"
    text = json.dumps(out, indent=1)
    if args.output:
        if once_guard(Path(args.output)):
            raise SystemExit(once_guard(Path(args.output)))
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
    s.add_argument("--role", choices=("judge", "preview"), required=True)
    s.add_argument("--unit", choices=("system", "episode"), default=RULE["judge_unit"])
    s.add_argument("--draws", type=int, default=RULE["bootstrap"])
    s.add_argument("--output")
    args = p.parse_args()
    run(args) if args.cmd == "run" else summarize(args)


if __name__ == "__main__":
    main()
