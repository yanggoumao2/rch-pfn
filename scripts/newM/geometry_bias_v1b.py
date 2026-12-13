"""Geometry-predicted bias b_hat_i of the hole C estimate (V5 revision 10 section 2.2; addendum 1 items 5-6;
addendum 2 section 2). method, 2026-12-13; formal version of method2's geometry_bias.py (796e32ac).
Computed BEFORE unblinding. Reads only the generation manifest and the A-E TRAINING episodes' touch readings;
no test reading and no trained model output is read.

geometry_bias_v1b: ONLY for the n* added groups (lead 2026-12-13, reviewer 39086d7d); the registered 255-episode
output 3f6d3d88 comes from geometry_bias.py 0bfef989. With added groups: read v5ae AND the added manifest into ONE
output, assert its 255 v5ae rows bit-identical to 3f6d3d88 (separate check), then it replaces 3f6d3d88.
The added groups' expected episode and group counts must be passed explicitly (--expect-added, from the n*
result), never inferred from the added manifest itself.
bhat_v1b (reviewer 02a90a15, lead 2026-12-13 ~17:15) adds to bhat_v1 (0bfef989), method unchanged:
  - run-time count check: out of range == 180 episodes in 12 groups, in range == 75 in 5 groups (revision 10
    section 2.2; plus the added groups if --added-manifest is given); otherwise exit WITHOUT writing output;
  - optional --added-manifest: n* added groups (generated separately, revision 10 line 51), F/G test episodes
    appended with the same geometry-only view;
  - per-family training coverage (used vs manifest) and, report only, the mean physical clearance over ALL
    A-E training episodes of the manifest (375) next to g_bar over the 333 used.

Changes from 796e32ac (the method itself is unchanged, so the trial's main values are reproduced):
  - all 255 test episodes in ONE file: 180 out-of-range (F, G test-composition) and 75 in-range (A-E
    test-system; revision 10 section 2.4 report-only "in-range p"); each row says which;
  - only the main value is computed (addendum 1 item 6: no other formulation variants); the grid-axes h is
    kept as a documented number only;
  - per row: whether either estimate reached the edge of the +-0.6 mm search grid; counts in the summary;
  - provenance: sha256 of every input and of this script and physics_forward.py, training coverage, the h
    source, the touch set; refuses sealed paths and an existing output.

Main value (frozen by addendum 1 item 6):
  forward: physics_forward.PhysicsForward mode "linear" (甲'), face_width=True, ridge 1.0, fitted on the A-E
    training touches at their measured tip positions r and PHYSICAL clearance (label + 0.145 mm);
  touch set: the 8 nominal touches of V5 query time 0.0 (hyp_mech_gate.touches_at(0.0) = A4 B4): manifest
    touch_uv_mm (4 directions) at hole A then at hole B; positions nominal, no in-episode drift, no noise;
  tip r_k = cmd + h - off_k (each hole's own u/v); h = median over the A-E training episodes of each
    episode's mean (r - cmd + off_k) over its 8 touches (NOT grid-axes-train.json, which is A-D v5smoke;
    revision 10 section 2.2 text names grid-axes, addendum 1 item 6 lets the script decide, difference
    reported);
  readings y(g) = forward(r, g) at g = the episode's physical clearance and at g_bar = A-E training mean;
  hole C estimate: least squares over a hole C shift dc (holes A, B move by M_k dc, rotor map M_k fitted on
    the training truth, turn and h known), assumed clearance g_bar, residuals divided per channel by the
    forward's training residual s.d.; grid +-0.6 mm step 0.01, then 3 refinements;
  b_hat = estimate(y(g)) - estimate(y(g_bar)) [u, v] mm, hole C's own u/v (same frame as e_i).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pf = _load("physics_forward")
PHYS_OFFSET_MM = 0.145
HOLES = ("A", "B")
TRAIN_FAMILIES = ("A", "B", "C", "D", "E")
OUT_FAMILIES = ("F", "G")
GRID_HALF_MM = 0.6
EXPECTED = {"out_of_range": 180, "in_range": 75, "out_groups": 12, "in_groups": 5}   # revision 10 section 2.2
TOUCH_SET = ("V5 query time 0.0 (hyp_mech_gate.touches_at(0.0) = A4 B4): the 8 nominal touches, manifest "
             "touch_uv_mm (4 directions) at hole A then at hole B; positions nominal (cmd + h - hole offset), "
             "no in-episode drift, no noise (design f75aa48e; revision 10 addendum 2 section 2)")
H_SOURCE = ("median over the A-E training episodes (touch file) of each episode's mean (r - cmd + off_k) over "
            "its 8 touches; grid-axes-train.json (A-D v5smoke training groups) is reported for the difference "
            "only, not used (revision 10 addendum 1 item 6)")


# Hard line (lead, 2026-12-13): a test episode's b_hat uses ONLY these manifest fields (identity, split, family,
# nominal geometry and system parameters); never a test episode's simulated output (motion, outcome, readings).
TEST_FIELDS = ("episode_id", "system_group_id", "split", "family", "radial_clearance_mm", "touch_uv_mm")
TEST_LATENT_FIELDS = ("hole_offset_uv_mm",)
FILES_READ: list[str] = []          # every data file this module opens, in order (checked in run())


def _read_json(path: Path):
    FILES_READ.append(str(path))
    return json.loads(Path(path).read_text())


def geometry_view(m: dict) -> dict:
    """The only part of a test episode's manifest entry that predict() may see."""
    v = {k: m[k] for k in TEST_FIELDS}
    v["latent"] = {k: m["latent"][k] for k in TEST_LATENT_FIELDS}
    return v


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def refuse_sealed(*paths) -> None:
    for p in paths:
        if "sealed" in str(p):
            raise SystemExit(f"refusing: a sealed path {p}")


def fam(ep: dict) -> str:
    return str(ep["family"]).split("-")[-1].upper()


def load_train(touches: Path, manifest: list[dict]) -> list[dict]:
    """A-E training episodes with 8 complete touches (4 at A then 4 at B), joined with the manifest truth."""
    man = {m["episode_id"].lower(): m for m in manifest}
    data = _read_json(touches)
    if "sealed" in str(data.get("layer", "")) or "sealed" in str(touches):
        raise SystemExit("refusing: a sealed layer")
    eps = []
    for ep in data["episodes"]:
        m = man.get(str(ep.get("episode", "")).lower())
        if "error" in ep or m is None:
            continue
        if m["split"] != "train" or fam(m) not in TRAIN_FAMILIES:
            raise SystemExit(f"refusing: {m['episode_id']} is not an A-E training episode")
        ts = [t for t in ep["touches"] if len(t["residual_mrad"]) == 63 and len(t["grip_n"]) == 27]
        if [t["hole"] for t in ts] != ["A"] * 4 + ["B"] * 4:
            continue
        lat = m["latent"]
        eps.append({"key": m["episode_id"], "gap": float(m["radial_clearance_mm"]) + PHYS_OFFSET_MM,
                    "off": {h: np.asarray(lat["hole_offset_uv_mm"][h], float) for h in ("A", "B", "C")},
                    "turn": float(lat["rotor_turn_deg"]),
                    "r": np.array([t["r_mm"] for t in ts], float), "cmd": np.array([t["cmd_mm"] for t in ts], float),
                    "hole": np.array([HOLES.index(t["hole"]) for t in ts]),
                    "vis": np.array([np.r_[t["residual_mrad"], t["grip_n"]] for t in ts], float)})
    return eps


def select_test(manifest: list[dict]) -> list[dict]:
    """The 255 test episodes: F, G test-composition (out of range) and A-E test-system (in range)."""
    out = [m for m in manifest if fam(m) in OUT_FAMILIES and m["split"].startswith("test")]
    inr = [m for m in manifest if fam(m) in TRAIN_FAMILIES and m["split"] == "test-system"]
    return [geometry_view(m) for m in out + inr]


def fit_rotor(train: list[dict]) -> dict:
    """off_k = M_k off_C + t_k turn + b_k (least squares on the training truth; rigid rotor -> ~exact)."""
    C = np.stack([e["off"]["C"] for e in train])
    X = np.c_[C, [e["turn"] for e in train], np.ones(len(train))]
    out = {"M": [], "rms": {}}
    for k in HOLES:
        Y = np.stack([e["off"][k] for e in train])
        w, *_ = np.linalg.lstsq(X, Y, rcond=None)
        out["M"].append(w[:2].T)
        out["rms"][k] = float(np.sqrt(((X @ w - Y) ** 2).mean()))
    out["M"] = np.stack(out["M"])
    return out


def h_bar(ep: dict) -> np.ndarray:
    off = np.stack([ep["off"][HOLES[h]] for h in ep["hole"]])
    return (ep["r"] - ep["cmd"] + off).mean(0)


def fit_forward(train: list[dict], ridge: float = 1.0):
    cat = lambda k: np.concatenate([e[k] for e in train])  # noqa: E731
    gap = np.concatenate([np.full(len(e["r"]), e["gap"]) for e in train])
    return pf.PhysicsForward(mode="linear", face_width=True, ridge=ridge).fit(
        cat("r"), gap, cat("cmd"), cat("hole"), cat("vis"))


def estimate_dc(fw, y, r0, cmd, hole, M, g_assumed, scale, half=GRID_HALF_MM, step=0.01, rounds=3) -> np.ndarray:
    """Least-squares hole C shift dc [2]: holes move by M[hole] dc, so r = r0 - M[hole] dc."""
    Mt = M[hole]                                                                   # [T, 2, 2]
    def costs(cand):
        r = r0[None] - np.einsum("tij,gj->gti", Mt, cand)
        pred = fw(r, np.full(r.shape[:-1], g_assumed), cmd, hole)
        return (((y[None] - pred) / scale) ** 2).sum((1, 2))
    ax = np.arange(-half, half + step / 2, step)
    cand = np.array(list(itertools.product(ax, ax)))
    best = cand[int(np.argmin(costs(cand)))]
    for _ in range(rounds):
        step /= 10
        local = best + np.array(list(itertools.product(np.arange(-10, 11), repeat=2))) * step
        best = local[int(np.argmin(costs(local)))]
    return best


def at_edge(est: np.ndarray, half: float = GRID_HALF_MM, coarse: float = 0.01) -> bool:
    """The estimate sits on (or within one coarse step of) the edge of the search grid."""
    return bool(np.any(np.abs(est) >= half - coarse / 2))


def predict(fw, rotor: dict, test: list[dict], h: np.ndarray, g_bar: float, half: float = GRID_HALF_MM) -> list[dict]:
    """test: manifest entries only (truth and nominal touches). One row per episode; main value only."""
    scale = fw.s
    rows = []
    for m in test:
        lat = m["latent"]
        cmd4 = np.asarray(m["touch_uv_mm"], float)
        cmd = np.r_[cmd4, cmd4]
        hole = np.array([0] * len(cmd4) + [1] * len(cmd4))
        off = np.stack([np.asarray(lat["hole_offset_uv_mm"][HOLES[k]], float) for k in hole])
        r0 = cmd + h - off
        g = float(m["radial_clearance_mm"]) + PHYS_OFFSET_MM
        est = {}
        for name, gen in (("own", g), ("mean", g_bar)):
            y = fw(r0, np.full(len(r0), gen), cmd, hole)
            est[name] = estimate_dc(fw, y, r0, cmd, hole, rotor["M"], g_bar, scale, half=half)
        b = est["own"] - est["mean"]
        f = fam(m)
        rows.append({"episode": m["episode_id"], "group": m["system_group_id"], "family": f,
                     "split": m["split"], "range": "out" if f in OUT_FAMILIES else "in",
                     "gap_phys_mm": g, "b_hat_mm": b.tolist(), "b_hat_norm_mm": float(np.linalg.norm(b)),
                     "grid_edge": at_edge(est["own"], half) or at_edge(est["mean"], half),
                     "check_estimate_at_mean_mm": est["mean"].tolist()})
    return rows


def _block(rows: list[dict]) -> dict:
    n = np.array([r["b_hat_norm_mm"] for r in rows])
    u = np.array([np.asarray(r["b_hat_mm"]) / max(r["b_hat_norm_mm"], 1e-12) for r in rows])
    return {"n": len(rows), "groups": len({r["group"] for r in rows}), "median_norm_mm": float(np.median(n)),
            "max_norm_mm": float(n.max()), "n_below_0.02mm": int((n < 0.02).sum()),
            "n_grid_edge": int(sum(r["grid_edge"] for r in rows)),
            "mean_resultant_length": float(np.linalg.norm(u.mean(0))),
            "mean_vector_mm": np.array([r["b_hat_mm"] for r in rows]).mean(0).tolist()}


def summary(rows: list[dict]) -> dict:
    out = {"episodes": len(rows),
           "max_check_estimate_at_mean_mm": float(max(np.linalg.norm(r["check_estimate_at_mean_mm"]) for r in rows))}
    for rng in ("out", "in"):
        sel = [r for r in rows if r["range"] == rng]
        if sel:
            out[f"{rng}_of_range"] = _block(sel)
    for f in OUT_FAMILIES + TRAIN_FAMILIES:
        sel = [r for r in rows if r["family"] == f]
        if sel:
            out[f] = _block(sel)
    return out


def check_counts(test: list[dict], expected: dict) -> dict:
    """Exit (no output written) unless the test set has exactly the registered episodes and groups."""
    got = {"out_of_range": sum(1 for m in test if fam(m) in OUT_FAMILIES),
           "in_range": sum(1 for m in test if fam(m) in TRAIN_FAMILIES),
           "out_groups": len({m["system_group_id"] for m in test if fam(m) in OUT_FAMILIES}),
           "in_groups": len({m["system_group_id"] for m in test if fam(m) in TRAIN_FAMILIES})}
    if got != expected:
        raise SystemExit(f"refusing: test set {got} != expected {expected}; no output written")
    return got


def run(train_touches: Path, manifest_dir: Path, grid_axes: Path, added_manifest: Path | None = None,
        expected: dict | None = None, expected_added: tuple[int, int] | None = None) -> dict:
    refuse_sealed(train_touches, manifest_dir, grid_axes, added_manifest or "")
    FILES_READ.clear()
    expected = dict(EXPECTED if expected is None else expected)
    man_file = manifest_dir / "episodes.json"
    manifest = _read_json(man_file)["episodes"]
    train = load_train(train_touches, manifest)
    test = select_test(manifest)
    added_file = None
    if added_manifest is not None:
        added_file = added_manifest / "episodes.json"
        if expected_added is None:
            raise SystemExit("refusing: --added-manifest needs --expect-added EPISODES,GROUPS from the n* result")
        extra = [m for m in select_test(_read_json(added_file)["episodes"]) if fam(m) in OUT_FAMILIES]
        expected["out_of_range"] += expected_added[0]          # explicit, not counted from the added manifest
        expected["out_groups"] += expected_added[1]
        test += extra
    counts = check_counts(test, expected)
    fw = fit_forward(train)
    rotor = fit_rotor(train)
    g_bar = float(np.mean([e["gap"] for e in train]))
    h_ae = np.median(np.stack([h_bar(e) for e in train]), 0)
    ref = _read_json(grid_axes)["median_centred_reference"]
    h_smoke = np.array([ref["u_mm"]["median"], ref["v_mm"]["median"]])
    touches_meta = _read_json(train_touches)
    man_train = [m for m in manifest if m["split"] == "train" and fam(m) in TRAIN_FAMILIES]
    n_train_manifest = len(man_train)
    fam_of = {m["episode_id"]: fam(m) for m in man_train}
    per_family = {f: {"used": sum(1 for e in train if fam_of[e["key"]] == f),
                      "in_manifest": sum(1 for m in man_train if fam(m) == f)} for f in TRAIN_FAMILIES}
    g_bar_all = float(np.mean([float(m["radial_clearance_mm"]) + PHYS_OFFSET_MM for m in man_train]))
    rows = predict(fw, rotor, test, h_ae, g_bar)
    allowed = {str(man_file), str(train_touches), str(grid_axes)} | ({str(added_file)} if added_file else set())
    assert set(FILES_READ) == allowed, f"unexpected files read: {sorted(set(FILES_READ) - allowed)}"
    assert all(set(m) == set(TEST_FIELDS) | {"latent"} and set(m["latent"]) == set(TEST_LATENT_FIELDS) for m in test)
    here = Path(__file__)
    return {"rules": "V5 revision 10 section 2.2 (b_hat), 2.4 (1b, report-only by addendum 1); addendum 1 items "
                     "5-6 (255 episodes in one file, main value frozen); addendum 2 section 2 (query time 0.0)",
            "status": "computed before unblinding; inputs: manifest truth and A-E training touches only",
            "inputs": {"manifest": str(man_file), "manifest_sha256": sha256(man_file),
                       "train_touches": str(train_touches), "train_touches_sha256": sha256(train_touches),
                       "train_touches_layer": str(touches_meta.get("layer", "")),
                       "grid_axes": str(grid_axes), "grid_axes_sha256": sha256(grid_axes),
                       "added_manifest": str(added_file) if added_file else None,
                       "added_manifest_sha256": sha256(added_file) if added_file else None},
            "files_read": sorted(set(FILES_READ)),
            "test_fields_used": list(TEST_FIELDS) + [f"latent.{k}" for k in TEST_LATENT_FIELDS],
            "code": {"geometry_bias.py": sha256(here), "physics_forward.py": sha256(here.with_name("physics_forward.py"))},
            "touch_set": TOUCH_SET,
            "h_source": H_SOURCE,
            "h_median_AE_mm": h_ae.tolist(), "h_grid_axes_smoke_mm": h_smoke.tolist(),
            "h_difference_AE_minus_smoke_mm": (h_ae - h_smoke).tolist(),
            "train_coverage": {"used": len(train), "A_E_train_in_manifest": n_train_manifest,
                               "in_touch_file": len(touches_meta.get("episodes", [])),
                               "missing_in_touch_file": len(touches_meta.get("missing", [])),
                               "per_family": per_family},
            "expected_counts": expected, "counts_checked": counts,
            "test_episodes": {"total": len(test), "out_of_range": sum(1 for m in test if fam(m) in OUT_FAMILIES),
                              "in_range": sum(1 for m in test if fam(m) in TRAIN_FAMILIES)},
            "g_bar_phys_mm": g_bar,
            "g_bar_all_manifest_train_phys_mm_report_only": g_bar_all,
            "rotor_fit_rms_mm": rotor["rms"],
            "forward": {"mode": "linear", "face_width": True, "ridge": fw.ridge, "outer_edge_mm": pf.OUTER_EDGE_MM,
                        "phys_offset_mm": PHYS_OFFSET_MM},
            "estimator": {"grid_half_mm": GRID_HALF_MM, "step_mm": 0.01, "refinements": 3, "weighted": True},
            "assumptions": "turn and h known; only the hole C shift is estimated; nominal touch positions; this is "
                           "the geometry's prediction of how a clearance change maps to an apparent hole C shift, "
                           "not a simulation of the O1 network; the forward's clearance response is not supported "
                           "by the training data (addendum 1 section 2): b_hat is report-only, not direction evidence",
            "summary": summary(rows), "per_episode": rows}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--train-touches", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True, help="directory with episodes.json (v5ae)")
    p.add_argument("--grid-axes", type=Path, required=True, help="grid-axes-train.json (reported h only)")
    p.add_argument("--added-manifest", type=Path, default=None,
                   help="directory with the n* added groups' episodes.json (only after ADDED_GROUPS_DONE)")
    p.add_argument("--expect-added", default=None,
                   help="EPISODES,GROUPS the n* result asks to add (required with --added-manifest)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--expect", default=None, help=argparse.SUPPRESS)   # tests only: out,in,out_groups,in_groups
    a = p.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refusing: {a.out} exists")
    exp = None if a.expect is None else dict(zip(EXPECTED, map(int, a.expect.split(","))))
    added = None if a.expect_added is None else tuple(map(int, a.expect_added.split(",")))
    out = run(a.train_touches, a.manifest, a.grid_axes, a.added_manifest, exp, added)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
