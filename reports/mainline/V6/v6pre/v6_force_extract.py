"""diagnose3 FINAL (successor of diagnose2's v6_force_extract.py 62ad5d2a / local 43c0054a; not committed):
per-stroke force from probe-layer runs -> v6m1_judge_final.py input. Read-only, CPU, numpy. Any path containing
"sealed" is refused. Values: design2 第2版 (4c858d6c) sec. 3/5 + 追加1 (dc6eeb7b) + lead rulings HP 2026-12-13:
force channel 甲 = liner oracle force + tube gravity - m_tube*a_tube (m_tube 0.055 kg), NO hand mass term;
96 Hz = every 5th physics step (no averaging, no resampling); sigma 0.1 N per axis per sensor sample,
seed numpy default_rng([20261213, crc32(manifest episode_id), 1]) (noise_config.json).

Sensor clock (design2 v2 item 1): one sensor sample every `every` physics steps (480/5 = 96 Hz), the value AT
that step (no averaging), stamped at the step time. truth_force of a sensor cycle = max target-liner force over
the `every` physics steps ending at the sample, but only if >= truth_min_steps of them have force > 0, else 0.

force_source
  "ws_oracle"   F_ws = F_L + m_tube*g - m_tube*a_tube (world); F_L = liner_contact_oracle.force_world_n (sum over
                the three liners); a_tube = 2nd difference (np.gradient twice) of the 480 Hz tube positions;
                g = gravity_world (z-up assumed; a constant, so every baseline-referenced Delta is unaffected).
                Noise sigma per axis per sensor sample, seed [noise_seed0, crc32(episode), noise_seed2].
  "array"       the runner's own sensor-clock array motion[force_key] (already noisy; noise_sigma_n must be 0),
                times motion[force_time_key] (s). Truth is binned onto these times by the same rule.
axis_from      "schedule" (entry has axis, side, pass) | "command" (one stroke per touch; axis/side from
               touches_uv_m; a (0,0) touch takes the line of the previous touch of the same hole; an explicit
               schedule "line"/"axis" field wins when present)
Pass-through for the smoke mode: schedule t_det (controller detection), episode physics_ok (motion["physics_ok"] or
motion["physics_check"]["pass"] if present, else null).
"""
import argparse, json, re, zlib
from pathlib import Path
import numpy as np

DT = 1.0 / 480.0
CONFIG = {
    "stroke_phases": ["probe_sweep_pos", "probe_sweep_neg"],
    "retreat_phase": "probe_retreat",
    "extend_to_retreat": False,          # True: stroke runs on to the retreat start (V5 / ding: descend + dwell)
    "pre_s": 0.15,
    "force_source": "ws_oracle", "force_key": "wrist_force_noisy", "force_time_key": "wrist_force_time_s",
    "every": 5, "truth_min_steps": 3,
    "tube_mass_kg": 0.055, "tube_dynamics": True, "gravity_world": [0.0, 0.0, -9.81],
    "noise_sigma_n": 0.1, "noise_seed0": 20261213, "noise_seed2": 1,
    "axis_from": "schedule",
}


def dig(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def sensor(m, seed_id, cfg):
    smp = m["actual_pose_samples_480hz"]
    st = np.array([s["time_s"] for s in smp])
    hand = np.array([s["hand_position_world_m"] for s in smp], float)
    info = {}
    if cfg["force_source"] == "ws_oracle":
        F = np.array([((s.get("liner_contact_oracle") or {}).get("force_world_n") or [0., 0., 0.]) for s in smp], float)
        if cfg["tube_dynamics"]:
            tube = np.array([s["tube_position_world_m"] for s in smp], float)
            acc = np.gradient(np.gradient(tube, st, axis=0), st, axis=0)
            F = F + cfg["tube_mass_kg"] * np.asarray(cfg["gravity_world"], float) - cfg["tube_mass_kg"] * acc
            info.update(tube_mass_kg=cfg["tube_mass_kg"], gravity_world=cfg["gravity_world"], hand_mass="not used")
        idx = np.arange(cfg["every"] - 1, len(st), cfg["every"])
        ts, Fs = st[idx], F[idx]
        if cfg["noise_sigma_n"]:
            rng = np.random.default_rng([cfg["noise_seed0"], zlib.crc32(seed_id.encode()), cfg["noise_seed2"]])
            info["noise_seed"] = [cfg["noise_seed0"], "crc32(%s)" % seed_id, cfg["noise_seed2"]]
            Fs = Fs + rng.normal(0, cfg["noise_sigma_n"], Fs.shape)
    elif cfg["force_source"] == "array":
        Fs = np.asarray(m[cfg["force_key"]], float)[:, :3]; ts = np.asarray(m[cfg["force_time_key"]], float)
        assert not cfg["noise_sigma_n"], "runner array already carries the noise"
        idx = np.clip(np.searchsorted(st, ts - 1e-9), 0, len(st) - 1)
    else:
        raise ValueError(cfg["force_source"])
    return st, ts, Fs, hand[idx], info


def truth_cycles(st, ts, f480, cfg):
    """per sensor sample: max force over the `every` physics steps ending at it, if >= truth_min_steps are > 0."""
    out = np.zeros(len(ts))
    for i, t in enumerate(ts):
        w = (st > t - cfg["every"] * DT + 1e-9) & (st <= t + 1e-9)
        v = f480[w]
        out[i] = v.max() if (v > 0).sum() >= cfg["truth_min_steps"] else 0.0
    return out


def episode(run: Path, case: str, gap_mm: float, hole_pos: str, cfg, seed_id=None):
    m = json.loads((run / "episode" / "motion.json").read_text())
    smp, sch = m["actual_pose_samples_480hz"], m["probe"]["schedule"]
    st, ts, F, hand, info = sensor(m, seed_id or case, cfg)
    oracle = [((s.get("liner_contact_oracle") or {}).get("per_liner") or {}) for s in smp]
    holes = m["perturbation"]["rotor"]["holes"]
    truth = {h: truth_cycles(st, ts, np.array([pl.get(h, [0, 0.0])[1] for pl in oracle]), cfg) for h in holes}
    strokes, last_line = [], {}
    for i, s in enumerate(sch):
        if s["phase"] not in cfg["stroke_phases"]:
            continue
        hole = s["hole"]; h = holes[hole]
        uv = m["probe"]["touches_uv_m"][s["touch"]] if s.get("touch") is not None and "touches_uv_m" in m["probe"] else None
        if cfg["axis_from"] == "schedule" or s.get("line") or (cfg["axis_from"] == "command" and s.get("axis")):
            ax = s.get("line") or s["axis"]
            side = int(s["side"]) if "side" in s else int(np.sign(uv[0 if ax == "u" else 1])) if uv is not None else 0
            last_line[hole] = ax
        else:
            if abs(uv[0]) == abs(uv[1]) == 0:
                ax = last_line.get(hole, "u")
            else:
                ax = "u" if abs(uv[0]) >= abs(uv[1]) else "v"
            side = int(np.sign(uv[0 if ax == "u" else 1]))
            last_line[hole] = ax
        A = np.asarray(h["u_world" if ax == "u" else "v_world"]); mouth = np.asarray(h["actual_mouth_world_m"])
        a, e = s["start_s"], s["end_s"]
        ret = [x["start_s"] for x in sch[i + 1:] if x["phase"] == cfg["retreat_phase"] and x.get("touch") == s.get("touch")]
        if cfg["extend_to_retreat"] and ret:
            e = ret[0]
        w = (ts > a - cfg["pre_s"]) & (ts <= e)
        mv = (st > a) & (st <= e)
        hp = np.array([x["hand_position_world_m"] for x, k in zip(smp, mv) if k], float)
        dv = hp[-1] - hp[0]
        rec = {"axis": f"{hole}-{ax}", "side": side, "pass": int(s.get("pass", 0)),
               "dir": (dv / np.linalg.norm(dv)).tolist(), "t": ts[w].tolist(), "force": F[w].tolist(),
               "truth_force": truth[hole][w].tolist(), "pos": (((hand[w] - mouth) @ A) * 1000).tolist(),
               "retreat_s": s.get("retreat_s", ret[0] if ret else e)}
        if uv is not None:
            rec["offset_mm"] = float(uv[0 if ax == "u" else 1] * 1000)
        if "t_det" in s:
            rec["t_det"] = s["t_det"]
        strokes.append(rec)
    phys = m.get("physics_ok", dig(m, ["physics_check", "pass"]))
    return {"episode": case, "gap_mm": gap_mm, "hole_pos": hole_pos, "strokes": strokes, "physics_ok": phys,
            "source": {"run": str(run), "force_source": cfg["force_source"], "noise_sigma_n": cfg["noise_sigma_n"],
                       "sensor_hz": 480.0 / cfg["every"], **info}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layer", type=Path, help="layer dir (runs/<case>/episode/motion.json)")
    ap.add_argument("manifest", type=Path, help="manifest dir with episodes.json")
    ap.add_argument("out", type=Path)
    ap.add_argument("--config", type=Path); ap.add_argument("--levels", help="e.g. 0.2,0.3,0.45,0.55")
    ap.add_argument("--hole-pos-field", default="base_episode_id")
    ap.add_argument("--only", help="regex on episode_id")
    a = ap.parse_args()
    for p in (a.layer, a.manifest, a.out):
        if "sealed" in str(p):
            raise SystemExit(f"refuse sealed: {p}")
    cfg = dict(CONFIG)
    if a.config:
        cfg.update(json.loads(a.config.read_text()))
    lv = [float(x) for x in a.levels.split(",")] if a.levels else None
    out = []
    for ep in json.loads((a.manifest / "episodes.json").read_text())["episodes"]:
        g = ep["radial_clearance_mm"]; case = ep["episode_id"].lower()
        if (lv and not any(abs(g - x) < 1e-9 for x in lv)) or (a.only and not re.search(a.only, case)):
            continue
        run = a.layer / "runs" / case
        if not (run / "episode" / "motion.json").exists():
            out.append({"episode": case, "gap_mm": g, "hole_pos": ep.get(a.hole_pos_field), "strokes": [], "error": "missing run"}); continue
        out.append(episode(run, case, g, ep.get(a.hole_pos_field), cfg, seed_id=ep["episode_id"]))
    a.out.write_text(json.dumps({"episodes": out, "config": cfg}) + "\n")
    print("episodes", len(out), "strokes", sum(len(e["strokes"]) for e in out))


if __name__ == "__main__":
    main()
