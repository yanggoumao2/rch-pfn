"""B2 (GRU) and B5 (learned-likelihood importance weighting = differentiable particle filter, static state) on the
cached O1 evidence (cache.py). CPU only. Baseline group, design: B2-B5-设计草稿-第2版.md (b7a34c83 + 补记 2 aec45bd3).

Inputs: per-frame numbers, phase, segment id, frame valid and task of the O1 window (batch_inputs() is the only
path into a model; truth keys are refused there). Supervision (补记 2): hole offsets only, no O1 contact-outcome
auxiliary targets, no clearance. Scored quantity: hole C offset u/v (mm) at query fraction 0 on val.

B2: phase embedding + frame numbers + task -> 2-layer GRU -> mean (2) and Cholesky factor of a full 2x2 covariance;
    Gaussian NLL of hole C.
B5: particles over (rotor shift x/y mm, rotor turn deg, clearance label mm) drawn once from the generator's prior
    (shift in a 1 mm disk, turn +-1 deg, clearance uniform [0.17, 0.95]), rejected where the learned map g gives any
    hole offset > 1.5 mm. g: (shift, turn) -> offsets of A, B, C (6), an MLP fitted to train truth and frozen
    (no hard-coded geometry). Each O1 evidence segment (segment id) is pooled into an embedding e_s; a one-hidden-layer
    likelihood net l(e_s, particle) adds log weights over the segments in the window. Loss: kernel NLL of the true
    hole C under the weighted particles' g_C, plus kernel NLL of the true shift/turn (same source as O1's hole-offset
    label; reviewer). Clearance gets no supervision (main setting).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_KEYS = ("x", "phase", "segment", "valid", "task")
TRUTH_PREFIX = "truth_"
CHI2_2_95 = 5.991
N_PHASES = 16
N_SEGMENTS = 64
G_PRIOR = (0.17, 0.95)
SHIFT_MAX_MM, TURN_MAX_DEG, HOLE_MAX_MM = 1.0, 1.0, 1.5


# ------------------------------------------------------------------------------------------------- data ----
def load_split(path: Path, split: str) -> dict:
    if split not in ("train", "val"):
        raise ValueError("B2/B5 read train and val only")
    z = np.load(path / f"{split}.npz", allow_pickle=False)
    d = {k: z[k] for k in z.files}
    # run episode ids repeat across system groups (run1: 15 distinct ids for 375 train episodes): key = group/episode
    d["episode"] = np.char.add(np.char.add(d["system_id"].astype(str), "/"), d["episode"].astype(str))
    return d


class Normalizer:
    def __init__(self, train: dict):
        v = train["valid"].astype(bool)
        xs = train["x"][v]
        self.mu, self.sd = xs.mean(0), xs.std(0)
        self.tmu, self.tsd = train["task"].mean(0), train["task"].std(0)
        self.sd[self.sd < 1e-6] = 1.0      # constant channels (e.g. a task entry shared by every episode) stay 0
        self.tsd[self.tsd < 1e-6] = 1.0

    def state(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("mu", "sd", "tmu", "tsd")}

    @classmethod
    def from_state(cls, st: dict) -> "Normalizer":
        """The train-only normalizer stored in a run json (never recomputed from test data)."""
        n = cls.__new__(cls)
        for k in ("mu", "sd", "tmu", "tsd"):
            setattr(n, k, np.asarray(st[k], dtype=np.float32))
        return n


def batch_inputs(d: dict, idx: np.ndarray, norm: Normalizer) -> dict:
    """The only path into a model: model-visible keys only."""
    x = (d["x"][idx] - norm.mu) / norm.sd
    v = d["valid"][idx].astype(bool)
    x[~v] = 0
    return {"x": torch.tensor(x, dtype=torch.float32), "valid": torch.tensor(v),
            "phase": torch.tensor(d["phase"][idx].astype(np.int64)).clamp(-1, N_PHASES - 1),
            "segment": torch.tensor(d["segment"][idx].astype(np.int64)).clamp(0, N_SEGMENTS - 1),
            "task": torch.tensor((d["task"][idx] - norm.tmu) / norm.tsd, dtype=torch.float32)}


def check_inputs(inp: dict) -> None:
    if set(inp) != set(INPUT_KEYS) or any(k.startswith(TRUTH_PREFIX) for k in inp):
        raise ValueError(f"model inputs must be exactly {INPUT_KEYS}; truth is not an input")


def frame_embed_in(inp: dict, phase_emb: nn.Embedding) -> torch.Tensor:
    ph = phase_emb(inp["phase"].clamp_min(0)) * (inp["phase"] >= 0).unsqueeze(-1)
    task = inp["task"].unsqueeze(1).expand(-1, inp["x"].shape[1], -1)
    return torch.cat([inp["x"], ph, task], -1)


def gauss2_from(params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, 5] -> mean [B, 2], lower Cholesky [B, 2, 2] (positive diagonal)."""
    mean = params[:, :2]
    l11 = F.softplus(params[:, 2]) + 1e-3
    l22 = F.softplus(params[:, 3]) + 1e-3
    tril = torch.zeros(len(params), 2, 2)
    tril[:, 0, 0], tril[:, 1, 1], tril[:, 1, 0] = l11, l22, params[:, 4]
    return mean, tril


# --------------------------------------------------------------------------------------------------- B2 ----
class B2(nn.Module):
    def __init__(self, n_in: int, n_task: int, hidden: int):
        super().__init__()
        self.phase = nn.Embedding(N_PHASES, 8)
        self.inp = nn.Linear(n_in + 8 + n_task, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden, 5)

    def forward(self, inp: dict) -> dict:
        check_inputs(inp)
        h, _ = self.gru(torch.relu(self.inp(frame_embed_in(inp, self.phase))))
        last = (inp["valid"].long() * torch.arange(inp["valid"].shape[1])).argmax(1)  # last valid frame
        mean, tril = gauss2_from(self.head(h[torch.arange(len(h)), last]))
        return {"c_mean": mean, "c_tril": tril}

    @staticmethod
    def loss(out: dict, d: dict, idx: np.ndarray) -> torch.Tensor:
        truth = torch.tensor(d["truth_c_mm"][idx], dtype=torch.float32)
        dist = torch.distributions.MultivariateNormal(out["c_mean"], scale_tril=out["c_tril"])
        return -dist.log_prob(truth).mean()

    @staticmethod
    def readout(out: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = out["c_tril"]
        return out["c_mean"].detach().numpy(), (t @ t.transpose(1, 2)).detach().numpy(), np.full(len(t), np.nan)


# --------------------------------------------------------------------------------------------------- B5 ----
class GMap(nn.Module):
    """(shift x, shift y mm, turn deg) -> hole offsets A, B, C (mm, 6); fitted on train truth, then frozen."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 6))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


def fit_gmap(train: dict, seed: int, steps: int = 4000) -> tuple[GMap, dict]:
    _, first = np.unique(train["episode"], return_index=True)               # one row per run episode
    s = torch.tensor(np.c_[train["truth_shift_mm"][first], train["truth_turn_deg"][first]], dtype=torch.float32)
    y = torch.tensor(np.c_[train["truth_a_mm"][first], train["truth_b_mm"][first], train["truth_c_mm"][first]],
                     dtype=torch.float32)
    torch.manual_seed(seed)
    g = GMap()
    opt = torch.optim.Adam(g.parameters(), 3e-3)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.mse_loss(g(s), y)
        loss.backward()
        opt.step()
    for p in g.parameters():
        p.requires_grad_(False)
    rmse = float(torch.sqrt(((g(s) - y) ** 2).mean()))
    return g, {"episodes": len(first), "train_rmse_mm": rmse}


def prior_particles(g: GMap, n: int, seed: int) -> tuple[torch.Tensor, dict]:
    rng = np.random.default_rng(seed)
    out, drawn = [], 0
    while sum(len(o) for o in out) < n:
        m = 4 * n
        r = SHIFT_MAX_MM * np.sqrt(rng.random(m))
        phi = rng.uniform(0, 2 * math.pi, m)
        s = np.c_[r * np.cos(phi), r * np.sin(phi), rng.uniform(-TURN_MAX_DEG, TURN_MAX_DEG, m), rng.uniform(*G_PRIOR, m)]
        off = g(torch.tensor(s[:, :3], dtype=torch.float32)).numpy().reshape(m, 3, 2)
        ok = (np.linalg.norm(off, axis=2) <= HOLE_MAX_MM).all(1)
        out.append(s[ok])
        drawn += m
    s = np.concatenate(out)[:n]
    return torch.tensor(s, dtype=torch.float32), {"particles": n, "acceptance": float(sum(len(o) for o in out) / drawn)}


class B5(nn.Module):
    def __init__(self, n_in: int, n_task: int, width: int, g: GMap, particles: torch.Tensor, emb: int = 64):
        super().__init__()
        self.phase = nn.Embedding(N_PHASES, 8)
        self.frame = nn.Sequential(nn.Linear(n_in + 8 + n_task, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.seg = nn.Sequential(nn.Linear(128 + 1, emb), nn.ReLU())
        self.lik_e = nn.Linear(emb, width)
        self.lik_s = nn.Linear(4, width, bias=False)
        self.lik_out = nn.Linear(width, 1)
        self.g = g
        self.register_buffer("particles", particles)
        self.register_buffer("s_scale", torch.tensor([SHIFT_MAX_MM, SHIFT_MAX_MM, TURN_MAX_DEG, G_PRIOR[1]]))
        self.log_kernel_c = nn.Parameter(torch.tensor(math.log(0.1)))
        self.log_kernel_s = nn.Parameter(torch.log(torch.tensor([0.1, 0.1, 0.1])))
        with torch.no_grad():
            self.register_buffer("particle_offsets", g(particles[:, :3]).reshape(-1, 3, 2))

    def forward(self, inp: dict) -> dict:
        check_inputs(inp)
        f = self.frame(frame_embed_in(inp, self.phase))                               # [B, T, 128]
        v = inp["valid"].float()
        onehot = F.one_hot(inp["segment"], N_SEGMENTS).float() * v.unsqueeze(-1)       # [B, T, S]
        count = onehot.sum(1)                                                          # [B, S]
        pooled = torch.einsum("bts,btd->bsd", onehot, f) / count.clamp_min(1).unsqueeze(-1)
        e = self.seg(torch.cat([pooled, torch.log1p(count).unsqueeze(-1)], -1))       # [B, S, emb]
        seg_valid = (count > 0).float()
        h = torch.relu(self.lik_e(e).unsqueeze(2) + self.lik_s(self.particles / self.s_scale)[None, None])  # [B,S,N,W]
        logw = (self.lik_out(h).squeeze(-1) * seg_valid.unsqueeze(-1)).sum(1)          # [B, N]
        return {"logw": logw, "w": torch.softmax(logw, 1)}

    def loss(self, out: dict, d: dict, idx: np.ndarray) -> torch.Tensor:
        logw = torch.log_softmax(out["logw"], 1)
        c = torch.tensor(d["truth_c_mm"][idx], dtype=torch.float32)
        kc = torch.exp(self.log_kernel_c)
        lc = torch.distributions.Normal(self.particle_offsets[None, :, 2], kc).log_prob(c[:, None]).sum(-1)
        nll_c = -torch.logsumexp(logw + lc, 1)
        st = torch.tensor(np.c_[d["truth_shift_mm"][idx], d["truth_turn_deg"][idx]], dtype=torch.float32)
        ks = torch.exp(self.log_kernel_s)
        ls = torch.distributions.Normal(self.particles[None, :, :3], ks).log_prob(st[:, None]).sum(-1)
        nll_s = -torch.logsumexp(logw + ls, 1)
        return (nll_c + nll_s).mean()

    def readout(self, out: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = out["w"].detach()
        pc = self.particle_offsets[:, 2]
        mean = w @ pc
        dev = pc[None] - mean[:, None]
        cov = torch.einsum("bn,bni,bnj->bij", w, dev, dev) + torch.exp(self.log_kernel_c).detach() ** 2 * torch.eye(2)
        ess = 1.0 / (w ** 2).sum(1)
        return mean.numpy(), cov.numpy(), ess.numpy()


# ------------------------------------------------------------------------------------------ train / score ----
def coverage(mu: np.ndarray, cov: np.ndarray, truth: np.ndarray) -> tuple[bool, float]:
    e = truth - mu
    m2 = float(e @ np.linalg.solve(cov, e))
    return m2 <= CHI2_2_95, float(np.linalg.det(cov) ** 0.25)


def score(model: nn.Module, d: dict, norm: Normalizer, batch: int = 8) -> tuple[float, list[dict]]:
    model.eval()
    rows, losses = [], []
    with torch.no_grad():
        for i in range(0, len(d["x"]), batch):
            idx = np.arange(i, min(i + batch, len(d["x"])))
            out = model(batch_inputs(d, idx, norm))
            losses.append(float(model.loss(out, d, idx)) * len(idx))
            mu, cov, ess = model.readout(out)
            for j, k in enumerate(idx):
                truth = d["truth_c_mm"][k]
                cov_ok, det4 = coverage(mu[j], cov[j], truth)
                rows.append({"episode": str(d["episode"][k]), "system_id": str(d["system_id"][k]),
                             "query_fraction": float(d["query_fraction"][k]), "c_mm": mu[j].tolist(),
                             "truth_c_mm": truth.tolist(), "error_mm": float(np.linalg.norm(mu[j] - truth)),
                             "covered": cov_ok, "det_quarter_mm": det4, "ess": float(ess[j])})
    model.train()
    return sum(losses) / len(d["x"]), rows


def val_loss(model: nn.Module, d: dict, norm: Normalizer, batch: int = 8) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(d["x"]), batch):
            idx = np.arange(i, min(i + batch, len(d["x"])))
            total += float(model.loss(model(batch_inputs(d, idx, norm)), d, idx)) * len(idx)
    model.train()
    return total / len(d["x"])


def summarize(rows: list[dict]) -> dict:
    out = {}
    for f in sorted({r["query_fraction"] for r in rows}):
        rs = [r for r in rows if r["query_fraction"] == f]
        ess = [r["ess"] for r in rs if not math.isnan(r["ess"])]
        out[f"{f:.2f}"] = {"records": len(rs), "error_mm_mean": float(np.mean([r["error_mm"] for r in rs])),
                           "coverage95": float(np.mean([r["covered"] for r in rs])),
                           "det_quarter_mm_median": float(np.median([r["det_quarter_mm"] for r in rs])),
                           **({"ess_median": float(np.median(ess)), "ess_p05": float(np.percentile(ess, 5))} if ess else {})}
    return out


def run(kind: str, cache: Path, out: Path, width: int, lr: float, seed: int, steps: int, particles: int,
        batch: int = 8, log_every: int = 500, val_every: int = 1000) -> dict:
    """Trains for ``steps``; every ``val_every`` steps the val loss is computed and the best state is kept (as the
    O arms keep best.pt by val loss); the kept state is scored. The best step is reported."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train, val = load_split(cache, "train"), load_split(cache, "val")
    norm = Normalizer(train)
    n_in, n_task = train["x"].shape[2], train["task"].shape[1]
    info = {"kind": kind, "width": width, "lr": lr, "seed": seed, "steps": steps, "batch": batch,
            "train_records": len(train["x"]), "val_records": len(val["x"])}
    if kind == "B2":
        model = B2(n_in, n_task, width)
    else:
        g, info["gmap"] = fit_gmap(train, seed)
        p, info["prior"] = prior_particles(g, particles, seed)
        model = B5(n_in, n_task, width, g, p)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr, weight_decay=0.01)
    t0, log = time.time(), out.with_suffix(".log")
    best = (math.inf, 0, None)
    with log.open("w") as fh:
        for step in range(1, steps + 1):
            idx = rng.integers(0, len(train["x"]), batch)
            loss = model.loss(model(batch_inputs(train, idx, norm)), train, idx)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % log_every == 0 or step == 1:
                fh.write(json.dumps({"step": step, "loss": float(loss), "s": round(time.time() - t0, 1)}) + "\n")
                fh.flush()
            if step % val_every == 0 or step == steps:
                vl = val_loss(model, val, norm)
                fh.write(json.dumps({"step": step, "val_loss": vl, "s": round(time.time() - t0, 1)}) + "\n")
                fh.flush()
                if vl < best[0]:
                    best = (vl, step, {k: v.detach().clone() for k, v in model.state_dict().items()})
    info["train_seconds"] = time.time() - t0
    model.load_state_dict(best[2])
    info["best_step"], info["best_val_loss_during_training"] = best[1], best[0]
    info["val_loss"], rows = score(model, val, norm)
    info["val_summary"] = summarize(rows)
    out.write_text(json.dumps({"info": info, "val_rows": rows, "normalizer": norm.state()}) + "\n")
    torch.save(model.state_dict(), out.with_suffix(".pt"))
    return info


# --------------------------------------------- test scoring (seal append 2, 12-14; only after unblinding) ----
TEST_SPLITS = ("test_system", "test_composition")
UNBLIND = Path("logs/mainline/v5/UNBLIND_TEST")


def require_unblinded(repo: Path) -> None:
    if not (repo / UNBLIND).is_file():
        raise SystemExit(f"refused: {repo / UNBLIND} does not exist (test scoring only after unblinding)")


def check_frozen(pairs: list[str]) -> None:
    if not pairs:
        raise SystemExit("refused: test scoring needs --frozen PATH=SHA")
    for item in pairs:
        path, _, want = item.rpartition("=")
        if not path or len(want) < 8:
            raise SystemExit(f"refused: bad --frozen {item!r}")
        got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if not got.startswith(want.lower()):
            raise SystemExit(f"refused: frozen file {path} has sha {got[:16]}, sealed {want}")


def load_test_split(path: Path, split: str) -> dict:
    """Test cache (cache.py --splits test_*); same episode key as load_split."""
    if split not in TEST_SPLITS:
        raise ValueError(f"not a test split: {split}")
    z = np.load(path / f"{split}.npz", allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["episode"] = np.char.add(np.char.add(d["system_id"].astype(str), "/"), d["episode"].astype(str))
    return d


def load_frozen(run_json: Path) -> tuple[nn.Module, Normalizer, dict]:
    """A sealed run as stored: the model from its .pt (strict, no training) and the train-only normalizer from its
    json. Used by score_frozen (test) and verify_frozen_val.py (val reproduction)."""
    run = json.loads(run_json.read_text())
    info, norm = run["info"], Normalizer.from_state(run["normalizer"])
    n_in, n_task = len(norm.mu), len(norm.tmu)
    state = torch.load(run_json.with_suffix(".pt"), map_location="cpu", weights_only=True)
    if info["kind"] == "B2":
        model = B2(n_in, n_task, info["width"])
    else:
        model = B5(n_in, n_task, info["width"], GMap(), torch.zeros_like(state["particles"]))
    model.load_state_dict(state, strict=True)
    for q in model.parameters():
        q.requires_grad_(False)
    return model, norm, info


def score_frozen(run_json: Path, cache: Path, split: str, out: Path, repo: Path, frozen: list[str]) -> dict:
    """Score one sealed run (its .json + .pt, never retrained) on one test split. Order: unblinding file, sha of
    every frozen file, and the run json, its .pt and the test cache must be among them; only then is anything read."""
    require_unblinded(repo)
    check_frozen(frozen)
    pt = run_json.with_suffix(".pt")
    sealed = {Path(x.rpartition("=")[0]).resolve() for x in frozen}
    need = [run_json, pt, cache / f"{split}.npz"]
    if any(f.resolve() not in sealed for f in need):
        raise SystemExit("refused: the run json, its .pt and the test cache file must all be --frozen")
    if out.exists():
        raise SystemExit(f"{out} exists (no overwrite)")
    model, norm, info = load_frozen(run_json)
    d = load_test_split(cache, split)
    assert d["x"].shape[2] == len(norm.mu) and d["task"].shape[1] == len(norm.tmu), d["x"].shape
    loss, rows = score(model, d, norm)
    for r in rows:
        r["split"] = split
    res = {"run": str(run_json), "kind": info["kind"], "width": info["width"], "lr": info["lr"], "seed": info["seed"],
           "split": split, "records": len(rows), "loss": loss, "summary": summarize(rows)}
    out.write_text(json.dumps({**res, "rows": rows}) + "\n")
    return res


def score_main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(description="score a sealed B2/B5 run on a test split (after unblinding)")
    p.add_argument("--run-json", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True, help="test cache directory (cache.py --splits test_*)")
    p.add_argument("--split", choices=TEST_SPLITS, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path("/home/yxy/data/projects/rch-pfn"))
    p.add_argument("--frozen", action="append", default=[])
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    print(json.dumps(score_frozen(a.run_json, a.cache, a.split, a.out, a.repo, a.frozen)))


if __name__ == "__main__" and sys.argv[1:2] == ["score-test"]:
    score_main(sys.argv[2:])
elif __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=("B2", "B5"), required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--particles", type=int, default=512)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists (no overwrite)")
    print(json.dumps(run(a.kind, a.cache, a.out, a.width, a.lr, a.seed, a.steps, a.particles)))
