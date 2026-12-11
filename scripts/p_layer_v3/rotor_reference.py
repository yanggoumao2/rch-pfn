"""Known-rotor references for the C2 v4 pre-registration (reports/mainline/C2rotor/预注册.md, section 3).

  python scripts/p_layer_v3/rotor_reference.py --groups data/system-groups-v4comb-20261211 --output REF.json

These references know the rotor geometry and the true mouth offsets of holes A and B; the RCH-PFN models
know neither. Nothing is trained. Per episode (manifest latent; the evaluation checks it against the
recorded truth), all offsets in hole C's u/v axes, mm:

  bayes_a        posterior mean of C given A's true offset under the generator prior (t uniform on the
                 1 mm disk, turn uniform on +-1 deg, all three hole offsets <= 1.5 mm), Monte Carlo:
                 prior samples whose A offset lies within --tolerance-mm of the truth;
  ls_true        C from the least-squares rotor (shift, turn) fitted to the true A and B offsets;
  ls_noisy_error mean C error over --draws fits to A and B offsets with i.i.d. Gaussian noise of
                 --noise-mm per axis (0.133 = the v3 single-hole reading error 0.167 mm as a 2-D norm);
  demand         |bayes_a - ls_true|: how far hole B must move the estimate of C (reread demand, H3).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # p_layer_v3, scripts
from rotor_probe import rotor_geometry  # noqa: E402  (same directory)

PRIOR = {"shift_max_mm": 1.0, "turn_max_deg": 1.0, "hole_offset_max_mm": 1.5}


def offsets_uv(geo: dict, hole: str, shift_mm: np.ndarray, turn_deg: np.ndarray) -> np.ndarray:
    """[N, 2] mouth offsets (mm, hole u/v) of a rigid rotor motion: turn about the axis, then shift."""
    shift_mm, turn = np.atleast_2d(shift_mm), np.radians(np.atleast_1d(turn_deg))
    h = geo["holes"][hole]
    r = (h["mouth"] - geo["centre"])[:2] * 1000
    c, s = np.cos(turn), np.sin(turn)
    d = np.stack([c * r[0] - s * r[1] - r[0], s * r[0] + c * r[1] - r[1]], 1) + shift_mm
    return np.stack([d @ h["u"][:2], d @ h["v"][:2]], 1)


def prior_samples(geo: dict, rng, count: int) -> tuple[np.ndarray, np.ndarray]:
    radius = PRIOR["shift_max_mm"] * np.sqrt(rng.random(count))
    phi = rng.uniform(0, 2 * math.pi, count)
    shift = np.stack([radius * np.cos(phi), radius * np.sin(phi)], 1)
    turn = rng.uniform(-PRIOR["turn_max_deg"], PRIOR["turn_max_deg"], count)
    ok = np.ones(count, bool)
    for hole in ("A", "B", "C"):
        ok &= np.linalg.norm(offsets_uv(geo, hole, shift, turn), axis=1) <= PRIOR["hole_offset_max_mm"]
    return shift[ok], turn[ok]


def fit_rotor(geo: dict, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Least-squares (shift x, shift y, turn deg) per row of observed A and B offsets ([N, 2] each),
    Gauss-Newton from zero with a numeric Jacobian (the map is almost linear over +-1 deg)."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    x = np.zeros((len(a), 3))

    def residual(x):
        return np.concatenate([offsets_uv(geo, "A", x[:, :2], x[:, 2]) - a, offsets_uv(geo, "B", x[:, :2], x[:, 2]) - b], 1)

    for _ in range(4):
        r = residual(x)
        jac = np.stack([(residual(x + 1e-4 * e) - r) / 1e-4 for e in np.eye(3)], 2)  # [N, 4, 3]
        jt = jac.transpose(0, 2, 1)
        x = x - np.linalg.solve(jt @ jac, (jt @ r[..., None]))[..., 0]
    return x


def references(geo: dict, ep: dict, prior: tuple[np.ndarray, np.ndarray], prior_a: np.ndarray, rng, args) -> dict:
    z = ep["latent"]
    shift, turn = np.asarray(z["rotor_shift_mm"]), float(z["rotor_turn_deg"])
    true = {h: offsets_uv(geo, h, shift, turn)[0] for h in ("A", "B", "C")}
    tolerance, near = args.tolerance_mm, np.zeros(0, int)
    while tolerance <= 0.2:
        near = np.flatnonzero(np.linalg.norm(prior_a - true["A"], axis=1) <= tolerance)
        if len(near) >= args.min_samples:
            break
        tolerance *= 1.5
    bayes_a = offsets_uv(geo, "C", prior[0][near], prior[1][near]).mean(0)
    fit = fit_rotor(geo, true["A"], true["B"])[0]
    ls_true = offsets_uv(geo, "C", fit[:2], fit[2])[0]
    noisy = fit_rotor(geo, true["A"] + rng.normal(0, args.noise_mm, (args.draws, 2)),
                      true["B"] + rng.normal(0, args.noise_mm, (args.draws, 2)))
    noisy_c = offsets_uv(geo, "C", noisy[:, :2], noisy[:, 2])
    recorded_c = np.asarray(z["hole_offset_uv_mm"]["C"])
    return {
        "episode_id": ep["episode_id"], "split": ep["split"], "layer": ep["layer"],
        "true_c_uv_mm": true["C"].tolist(), "manifest_c_uv_mm": recorded_c.tolist(),
        "geometry_check_mm": float(np.linalg.norm(true["C"] - recorded_c)),
        "bayes_a_c_uv_mm": bayes_a.tolist(), "bayes_a_error_mm": float(np.linalg.norm(bayes_a - true["C"])),
        "bayes_a_samples": int(len(near)), "bayes_a_tolerance_mm": tolerance,
        "ls_true_c_uv_mm": ls_true.tolist(), "ls_true_error_mm": float(np.linalg.norm(ls_true - true["C"])),
        "ls_noisy_error_mm": float(np.linalg.norm(noisy_c - true["C"], axis=1).mean()),
        "demand_mm": float(np.linalg.norm(bayes_a - ls_true)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--groups", type=Path, required=True, help="v4 manifest directory (episodes.json)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1_000_000)
    parser.add_argument("--tolerance-mm", type=float, default=0.02)
    parser.add_argument("--min-samples", type=int, default=50)
    parser.add_argument("--noise-mm", type=float, default=0.133)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()
    geo = rotor_geometry()
    rng = np.random.default_rng(args.seed)
    prior = prior_samples(geo, rng, args.samples)
    prior_a = offsets_uv(geo, "A", *prior)
    episodes = json.loads((args.groups / "episodes.json").read_text())["episodes"]
    rows = [references(geo, ep, prior, prior_a, rng, args) for ep in episodes]
    meta = {"prior": PRIOR, "prior_samples_kept": int(len(prior[0])), **{k: v for k, v in vars(args).items() if k not in ("groups", "output")},
            "groups": str(args.groups)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"meta": meta, "episodes": rows}, indent=1) + "\n")
    for key in ("geometry_check_mm", "bayes_a_error_mm", "ls_true_error_mm", "ls_noisy_error_mm", "demand_mm", "bayes_a_samples"):
        values = np.asarray([r[key] for r in rows])
        print(f"{key:20s} mean {values.mean():.4f} median {np.median(values):.4f} max {values.max():.4f}")


if __name__ == "__main__":
    main()
