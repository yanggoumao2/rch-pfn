"""Offline tests for g_checks.py (design3; CPU, numpy only; no Isaac, no HP data).

  python test_g_checks.py [path/to/v6m1_judge.py]

Synthetic ding-uv episodes at 96 Hz with sigma 0.1 N noise: a line through the hole centre is free over the chord
2*sqrt(c^2 - d^2); touches outside it hit the wall (contact force ramps to ~1 N). Checks:
1. mirror on clean synthetic data: (a)(b)(c)(d) pass, width difference near the truth;
2. cross() agrees with diagnose2's v6m1_judge.py (if given) on the same extract -> G2 logic;
3. (c) needs >= 3 episodes per main level (R3): dropping one 0.55 episode fails (c);
4. (d) a late detector (truth onset shifted early by 0.3 s) fails the 0.10 s tolerance;
5. G3 geometry: offsets inside / outside the clearance;
6. summarize prints no widths or forces.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g_checks as G  # noqa: E402

CFG = json.loads((HERE / "judge-v6pre.json").read_text())
FS = 96.0


def stroke(off_mm, axis, hole, c_mm, d_perp, rng, late=0.0):
    """one descend+dwell window: 0.15 s pre (free lateral), 0.85 s descend/dwell; contact at 0.35 s if outside."""
    t = np.arange(0, 1.0, 1 / FS) + 7.0
    free = abs(off_mm) < math.sqrt(max(c_mm ** 2 - d_perp ** 2, 0.0))
    tf = np.zeros_like(t)
    f = np.zeros((len(t), 3))
    if not free:
        tc = t[0] + 0.35
        m = t >= tc
        tf[m] = 1.0
        ramp = np.clip((t - tc) / 0.05, 0, 1) * 1.0
        f[:, 0] = np.where(m, ramp, 0.0)
        f[:, 2] = np.where(m, 0.4 * ramp, 0.0)
        if late:
            tf[t >= tc - late] = 1.0   # truth onset earlier than the force rise -> detector looks late
    f = f + rng.normal(0, 0.1, f.shape)
    return {"axis": f"{hole}-{axis}", "side": int(np.sign(off_mm)) if off_mm else 1, "pass": 0,
            "dir": [0.0, 0.0, -1.0], "t": t.tolist(), "force": f.tolist(), "truth_force": tf.tolist(),
            "pos": [0.0] * len(t), "retreat_s": float(t[-1] + 1 / FS), "offset_mm": float(off_mm)}


def episode(name, label, rep, d_perp=0.05, late=0.0):
    rng = np.random.default_rng([20261213, zlib.crc32(name.encode()), 1])
    c = label + 0.145
    offs = [round(-2 + 0.25 * k, 2) for k in range(17)]
    st = []
    for hole in ("A", "B"):
        for ax in ("u", "v"):
            st += [stroke(o, ax, hole, c, d_perp, rng, late) for o in offs]
    return {"episode": name, "gap_mm": label, "hole_pos": "v5-fam-C-g03-e13", "strokes": st}


def eps12(**kw):
    return [episode(f"v5-sw-v6pre-ding-sw{int(l * 1000):04d}-xs{r}", l, r, **kw)
            for l in (0.2, 0.3, 0.45, 0.55) for r in (1, 2, 3)]


def load_judge(path):
    spec = importlib.util.spec_from_file_location("v6m1_judge", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    eps = eps12()
    mine = G.mirror(eps, CFG)
    assert mine["a"]["pass"] and mine["b"]["pass"] and mine["d"]["pass"], (mine["a"], mine["b"], mine["d"])
    assert mine["b"]["null_windows"] >= 64
    assert mine["c"]["pass"], mine["c"]
    assert abs(mine["c"]["diff_mm"] - 0.70) < 0.30, mine["c"]["diff_mm"]
    assert mine["c"]["monotonic_report_only"]["non_decreasing"]
    print("1 mirror ok: d'", round(mine["c"]["dprime"], 2), "diff", round(mine["c"]["diff_mm"], 3),
          "nulls", mine["b"]["null_windows"], "d", round(mine["d"]["rate"], 3))

    if len(sys.argv) > 1:
        J = load_judge(sys.argv[1])
        jcfg = dict(J.CONFIG); jcfg.update(CFG)
        jo = J.judge(eps, jcfg)
        x = G.cross(jo, mine)
        assert x["pass"], x["issues"]
        print("2 cross with v6m1_judge.py ok:", x["d"])
    else:
        print("2 skipped (no judge path)")

    short = [e for e in eps if e["episode"] != "v5-sw-v6pre-ding-sw0550-xs3"]
    r = G.mirror(short, CFG)
    assert not r["c"]["pass"] and r["c"]["n_hi"] == 2
    print("3 R3 ok: 2 episodes at 0.55 -> (c) fails")

    r = G.mirror(eps12(late=0.3), CFG)
    assert not r["d"]["pass"], r["d"]
    print("4 (d) tolerance ok: late detection fails, rate", round(r["d"]["rate"], 3))

    def fake_motion(off_uv_mm, tip_uv_mm):
        u = [1.0, 0.0, 0.0]; v = [0.0, 1.0, 0.0]
        holes = {h: {"u_world": u, "v_world": v, "mouth_offset_uv_m": [x / 1000 for x in off_uv_mm]} for h in ("A", "B")}
        holes["C"] = {"u_world": u, "v_world": v, "mouth_offset_uv_m": [0, 0]}
        return {"perturbation": {"rotor": {"holes": holes}}, "hand_error": {"tip_error_uv_m": [x / 1000 for x in tip_uv_mm]}}
    ok = G.g3_episode(fake_motion([0.06, 0.15], [0.0, 0.0]), 0.2)
    assert ok["A"]["measurable"], ok["A"]
    bad = G.g3_episode(fake_motion([0.93, -0.29], [0.0, 0.0]), 0.2)
    assert not bad["A"]["measurable"], bad["A"]
    print("5 G3 ok: small offset measurable, large offset not (c=0.345)")

    txt = G.summarize(dict(J.judge(eps, jcfg)) if len(sys.argv) > 1 else {**mine, "episodes": mine["episodes"],
                      "config": CFG, "a": {**mine["a"], "episodes": 12, "expected": 12},
                      "c": mine["c"]}, mine)
    assert "mm" not in txt.replace("（每档需 ≥3）", "") and " N" not in txt, txt
    print("6 summarize ok:\n" + txt)
    print("ALL OK")


if __name__ == "__main__":
    main()
