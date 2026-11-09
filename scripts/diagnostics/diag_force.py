"""When do contact forces separate hard failures / easy failures from successes? (diagnostic)"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1])
G = {"succ": ["sweep-fric-070","sweep-fric-080","sweep-fric-090","sweep-grid-0100um-f070","sweep-grid-0100um-f080","sweep-grid-0100um-f090","sweep-grid-0300um-f090","sweep-grid-0400um-f070"],
     "hard": ["sweep-grid-0100um-f050","sweep-grid-0200um-f090","sweep-grid-0300um-f070","sweep-grid-0400um-f050"],
     "easy": ["sweep-fric-030","sweep-fric-040","sweep-grid-0200um-f060","sweep-grid-0400um-f060"]}
def load(n):
    d = np.load(ROOT/"episodes"/n/"e0.npz")
    return {k: d[f"recorder__{k}"] for k in ["contact_normal_force","contact_force_base","contact_count","contact_valid","sample_time","phase_ids","body_valid"]}
D = {g: [load(n) for n in ns] for g, ns in G.items()}
x = D["succ"][0]
print("contact_valid any per pair:", x["contact_valid"].any(0), " body_valid any:", x["body_valid"].any())
print("times", x["sample_time"][[0,-1]], "phases", np.unique(x["phase_ids"]))
nf = {g: np.stack([e["contact_normal_force"] for e in es]) for g, es in D.items()}  # (n,T,2)
cnt = {g: np.stack([e["contact_count"] for e in es]) for g, es in D.items()}
T = nf["succ"].shape[1]
def sep(a, b):  # per-time perfect separation on any pair, normal force
    return ((a.min(0) > b.max(0)) | (b.min(0) > a.max(0))).any(-1)
for other in ["hard", "easy"]:
    s = sep(nf["succ"], nf[other]); c = sep(cnt["succ"].astype(float), cnt[other].astype(float))
    first = int(np.argmax(s)) if s.any() else None
    print(f"succ vs {other}: normal-force separates at {int(s.sum())}/{T} steps, first step {first}"
          + (f" (t={x['sample_time'][first]:.3f}s, phase {x['phase_ids'][first]})" if first is not None else "")
          + f"; contact-count separates at {int(c.sum())} steps")
# coarse profile: mean normal force per group in 8 time blocks, per pair
for g in G:
    blocks = np.array_split(np.arange(T), 8)
    prof = [[round(float(nf[g][:, b, p].mean()), 2) for b in blocks] for p in range(2)]
    print(g, "pair0", prof[0]); print(g, "pair1", prof[1])
phase_change = np.flatnonzero(np.diff(x["phase_ids"])) + 1
print("phase change steps", phase_change.tolist(), "times", np.round(x["sample_time"][phase_change], 3).tolist())
