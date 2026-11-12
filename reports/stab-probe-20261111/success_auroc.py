"""Per-example success probabilities (round 1 = q0, final = q1) and AUROC on a split (diagnostic, 2026-11-12)."""
import copy
import sys
from pathlib import Path

import torch

from rch_pfn.config import config_from_dict
from rch_pfn.data import EpisodeDataset, collate_episodes
from rch_pfn.model import RCHPFN
from rch_pfn.runner import load_checkpoint, load_model_state


def prob(pred):
    return float((pred["mixture_logits"].softmax(-1) * pred["success_logits"].sigmoid()).sum(-1))


def auroc(p, y):
    pos = [a for a, b in zip(p, y) if b == 1]
    neg = [a for a, b in zip(p, y) if b == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


data, split = Path(sys.argv[1]), sys.argv[2]
for ck in sys.argv[3:]:
    c = load_checkpoint(ck)
    cfg = config_from_dict(c["config"])
    model = RCHPFN(cfg.model).cuda()
    load_model_state(model, c["model"], c["format_version"])
    model.eval()
    ds = EpisodeDataset(data, split, cfg)
    p0, p1, y = [], [], []
    with torch.no_grad():
        for i in range(len(ds)):
            ev, tg = collate_episodes([ds[i]])
            ev, tg = ev.to("cuda"), tg.to("cuda")
            if not bool(tg.future_success_valid.any()):
                continue
            out = model(ev, tg.future_actions)
            p1.append(prob(out.prediction))
            p0.append(prob(out.first_prediction))
            y.append(int(tg.future_success.flatten()[0]))
    fails = [k for k, v in enumerate(y) if v == 0]
    print(f"{ck}: n={len(y)} failures={len(fails)} AUROC(success) q0 {auroc(p0, y):.3f} q1 {auroc(p1, y):.3f}")
    print("  p(success) on failures q1:", [round(p1[k], 2) for k in fails])
    print("  p(success) on successes q1: min %.2f median %.2f" % (min(p1[k] for k in range(len(y)) if y[k]),
          sorted(p1[k] for k in range(len(y)) if y[k])[sum(y) // 2]))
