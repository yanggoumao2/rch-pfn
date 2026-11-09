"""Tangential force and contact-point drift (in hand frame) per group; diagnostic only."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(sys.argv[1])
G = {"succ": ["sweep-fric-070","sweep-fric-080","sweep-fric-090","sweep-grid-0100um-f070","sweep-grid-0100um-f080","sweep-grid-0100um-f090","sweep-grid-0300um-f090","sweep-grid-0400um-f070"],
     "hard": ["sweep-grid-0100um-f050","sweep-grid-0200um-f090","sweep-grid-0300um-f070","sweep-grid-0400um-f050"],
     "easy": ["sweep-fric-030","sweep-fric-040","sweep-grid-0200um-f060","sweep-grid-0400um-f060"]}
HAND, TUBE = 9, 12
def feats(n):
    d = np.load(ROOT/"episodes"/n/"e0.npz")
    F = d["recorder__contact_force_base"].astype(float)          # (T,2,3)
    N = d["recorder__contact_normals_base"].astype(float)        # (T,2,128,3)
    P = d["recorder__contact_points_base"].astype(float)
    V = np.linalg.norm(P, axis=-1) > 0   # deployable import zeroed the valid flags; use nonzero points
    cnt = np.maximum(V.sum(-1), 1)[..., None]
    nmean = (N * V[..., None]).sum(-2) / cnt
    nmean /= np.maximum(np.linalg.norm(nmean, axis=-1, keepdims=True), 1e-9)
    fn = (F * nmean).sum(-1)
    ft = np.linalg.norm(F - fn[..., None] * nmean, axis=-1)       # tangential magnitude
    cen = (P * V[..., None]).sum(-2) / cnt                         # (T,2,3) base frame
    hp = d["recorder__body_positions"][:, HAND].astype(float)
    hq = d["recorder__body_orientations_wxyz"][:, HAND].astype(float)
    R = Rotation.from_quat(hq[:, [1, 2, 3, 0]]).as_matrix()       # hand->base
    cen_h = np.einsum("tji,tpj->tpi", R, cen - hp[:, None])         # contact centroid in hand frame
    tp = d["recorder__body_positions"][:, TUBE].astype(float)
    tube_h = np.einsum("tji,tj->ti", R, tp - hp)                    # tube in hand frame (ground truth slip)
    has = V.any(-1)
    return dict(ft=ft, fn=fn, cen_h=cen_h, tube_h=tube_h, has=has, phase=d["recorder__phase_ids"])
D = {g: [feats(n) for n in ns] for g, ns in G.items()}
ph = D["succ"][0]["phase"]
held = np.isin(ph, [4, 5, 6, 7])   # phases between grasp and release (from earlier profile)
print("held steps", int(held.sum()))
def drift(e, key):
    x = e[key][held]
    m = e["has"][held].all(-1) if key == "cen_h" else np.ones(len(x), bool)
    x = x[m]
    if key == "cen_h": x = x.mean(1)
    return float(np.linalg.norm(x[-1] - x[0]) * 1000)   # mm
for g, es in D.items():
    print(g,
          "tube drift in hand (truth, mm):", [round(drift(e, "tube_h"), 2) for e in es],
          "\n     contact-centroid drift in hand (mm):", [round(drift(e, "cen_h"), 2) for e in es],
          "\n     mean tangential force held (N):", [round(float(e["ft"][held].mean()), 2) for e in es],
          "\n     max tangential force held (N):", [round(float(e["ft"][held].max()), 2) for e in es])
