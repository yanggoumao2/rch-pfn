"""Physics-led forward model (method 2026-12-13). Two modes sharing one code path:
  mode "linear"  (甲', the lead's first choice): analytic contact geometry -> LINEAR map -> 90 readings,
                 no network at all; with state_terms False (default) the readings depend on the clearance
                 and on r ONLY through the contact geometry;
  mode "bounded" (fallback, option B): the same plus a network remainder bounded by bound x s. No training is started by this module; it is code plus tests until the redone premise test's
rules are committed.

Why (premise test result, method/前提检验-结果.md): the learned forward and the hinge + MLP forward both
pulled family E's clearance back into the training range (every E episode's searched gap below the truth,
median -0.16 mm). The remainder network extrapolated freely. Here the only parts that see the clearance are
the contact geometry (exact physics, no fitted shape) and a linear map (extrapolates linearly); the network
cannot move a prediction by more than `bound` (in units of each reading's training residual s.d.).

Contact geometry (v5 assets, v5_config_chosen.json and make_system_groups_v5.py; nothing fitted on E):
  radial clearance c = (liner inner diameter - tube effective OD 21.91 mm) / 2;
  mouth chamfer 0.6 mm; touches commanded 1.2 mm off the hole axis (u or v);
  the tip, |r| from the axis before the descent, enters freely while |r| <= c; on the chamfer
  (c < |r| <= c + chamfer) the 45-degree chamfer slides it toward the axis by (|r| - c); beyond the chamfer
  it lands on the mouth face and is held at the rim, pushed by the hand's compliance only: push = 0 there
  plus a face-contact flag. Direction of every push: toward the axis (-r/|r|).
  The design knee of the v5 plan (knee_offset_mm 0.73 + c) is the same picture with an effective chamfer of
  0.73 mm; `chamfer_mm` is a parameter so the redone premise rules can fix 0.6 or 0.73 BEFORE results.
Features per touch: push vector (2), |push|, chamfer-contact flag, face-contact flag, command (2), hole one-hot
(2) [+ r (2), |r|, clearance with state_terms] -> linear (ridge) -> 90 readings; in mode "bounded" plus
bound * s * tanh(MLP(features)).
"""
from __future__ import annotations

import numpy as np

TUBE_EFFECTIVE_OD_MM = 21.91
CHAMFER_MM = 0.6
TOUCH_OFFSET_MM = 1.2
# Face width (revision 10, lead 2026-12-13): liner outer diameter fixed at 26 mm; with the PHYSICAL tube
# OD 21.62 mm (diagnose; physical clearance = label + 0.145) the tube rim's outermost point, at 10.81 + |r|
# from the hole axis, passes the liner's outer edge (13.0) when |r| > 2.19 mm, for every family. The face
# then spans c + chamfer < |r| <= 2.19, width w = 2.19 - chamfer - c (A ~1.2 mm, G ~0.625 mm). Use with
# PHYSICAL clearances.
LINER_OD_MM = 26.0
TUBE_PHYSICAL_OD_MM = 21.62
OUTER_EDGE_MM = (LINER_OD_MM - TUBE_PHYSICAL_OD_MM) / 2


def clearance_from_bore(inner_diameter_mm: float) -> float:
    return (inner_diameter_mm - TUBE_EFFECTIVE_OD_MM) / 2


def contact(r: np.ndarray, clearance, chamfer_mm: float = CHAMFER_MM) -> dict[str, np.ndarray]:
    """Per touch (r [..., 2] mm, clearance [...] mm): push vector toward the axis, and contact flags."""
    r = np.asarray(r, float)
    c = np.broadcast_to(np.asarray(clearance, float), r.shape[:-1])
    n = np.linalg.norm(r, axis=-1)
    unit = -r / np.maximum(n, 1e-9)[..., None]
    on_chamfer = (n > c) & (n <= c + chamfer_mm)
    on_face = n > c + chamfer_mm
    push = np.where(on_chamfer, n - c, 0.0)
    return {"push": push[..., None] * unit, "push_norm": push, "on_chamfer": on_chamfer.astype(float),
            "on_face": on_face.astype(float)}


def face_terms(r, clearance, chamfer_mm: float = CHAMFER_MM, outer_edge_mm: float = OUTER_EDGE_MM) -> np.ndarray:
    """[..., 3]: beyond-outer-edge flag (|r| > outer edge), position on the face as a fraction of its width
    s = (|r| - c - chamfer) / (outer edge - c - chamfer) clipped to [0, 1], overhang max(0, |r| - outer edge)."""
    r = np.asarray(r, float)
    c = np.broadcast_to(np.asarray(clearance, float), r.shape[:-1])
    n = np.linalg.norm(r, axis=-1)
    width = np.maximum(outer_edge_mm - c - chamfer_mm, 1e-6)
    s = np.clip((n - c - chamfer_mm) / width, 0.0, 1.0)
    return np.stack([(n > outer_edge_mm).astype(float), s, np.maximum(0.0, n - outer_edge_mm)], -1)


def features(r, clearance, cmd, hole, chamfer_mm: float = CHAMFER_MM, state_terms: bool = False,
             face_width: bool = False) -> np.ndarray:
    """Physics features: push (2), |push|, chamfer flag, face flag, command (2), hole one-hot (2) = 9; with
    state_terms also r (2), |r| and the clearance (13), which lets the linear map use them directly; with
    face_width also the three face terms of `face_terms` (appended last)."""
    r = np.asarray(r, float)
    c = np.broadcast_to(np.asarray(clearance, float), r.shape[:-1])
    k = contact(r, c, chamfer_mm)
    onehot = np.broadcast_to(np.eye(2)[np.asarray(hole)], r.shape[:-1] + (2,))
    parts = [k["push"], k["push_norm"][..., None], k["on_chamfer"][..., None], k["on_face"][..., None],
             np.broadcast_to(cmd, r.shape), onehot]
    if state_terms:
        parts += [r, np.linalg.norm(r, axis=-1, keepdims=True), c[..., None]]
    if face_width:
        parts.append(face_terms(r, c, chamfer_mm))
    return np.concatenate(parts, -1)


class PhysicsForward:
    """Linear (ridge) map from contact features to the readings; in mode "bounded" plus a remainder bounded
    by bound x (per-reading training residual s.d. of the linear part)."""

    def __init__(self, seed: int = 0, mode: str = "linear", bound: float = 0.5, ridge: float = 1.0,
                 chamfer_mm: float = CHAMFER_MM, state_terms: bool = False, face_width: bool = False,
                 width: int = 128, epochs: int = 300, lr: float = 1e-3, batch: int = 64):
        if mode not in ("linear", "bounded"):
            raise ValueError(mode)
        self.seed, self.mode, self.bound, self.ridge, self.chamfer_mm = seed, mode, bound, ridge, chamfer_mm
        self.state_terms, self.face_width = state_terms, face_width
        self.width, self.epochs, self.lr, self.batch = width, epochs, lr, batch

    def _x(self, r, clearance, cmd, hole):
        return features(r, clearance, cmd, hole, self.chamfer_mm, self.state_terms, self.face_width)

    def fit(self, r, clearance, cmd, hole, readings):
        x = self._x(r, clearance, cmd, hole)
        self.mx, self.sx = x.mean(0), x.std(0) + 1e-6
        xs = np.c_[(x - self.mx) / self.sx, np.ones(len(x))]
        self.w = np.linalg.solve(xs.T @ xs + self.ridge * np.eye(xs.shape[1]), xs.T @ readings)
        resid = readings - xs @ self.w
        self.s = resid.std(0) + 1e-6
        if self.mode == "linear":
            return self
        import torch

        torch.manual_seed(self.seed)
        X = torch.tensor((x - self.mx) / self.sx, dtype=torch.float32)
        Y = torch.tensor(resid / self.s, dtype=torch.float32)
        self.net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.width), torch.nn.SiLU(),
                                       torch.nn.Linear(self.width, self.width), torch.nn.SiLU(),
                                       torch.nn.Linear(self.width, Y.shape[1]))
        opt = torch.optim.AdamW(self.net.parameters(), self.lr, weight_decay=1e-4)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(X), generator=g).split(self.batch):
                loss = ((self.bound * torch.tanh(self.net(X[idx])) - Y[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def linear(self, r, clearance, cmd, hole) -> np.ndarray:
        x = self._x(r, clearance, cmd, hole)
        return np.concatenate([(x - self.mx) / self.sx, np.ones(x.shape[:-1] + (1,))], -1) @ self.w

    def __call__(self, r, clearance, cmd, hole) -> np.ndarray:
        if self.mode == "linear":
            return self.linear(r, clearance, cmd, hole)
        import torch

        x = self._x(r, clearance, cmd, hole)
        with torch.no_grad():
            flat = torch.tensor(((x - self.mx) / self.sx).reshape(-1, x.shape[-1]), dtype=torch.float32)
            rem = (self.bound * torch.tanh(self.net(flat))).numpy().reshape(x.shape[:-1] + (-1,))
        return self.linear(r, clearance, cmd, hole) + rem * self.s
