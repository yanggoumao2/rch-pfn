"""Paired mass feasibility pilot. Generate inputs or audit and score a complete layer."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

STAGE = "/work/artifacts/geometry-families-v5-20261213/v5-A/prepared.usda"


def design():
    rng = random.Random(2026121521)
    rows = []
    for g in range(1, 13):
        mu = round(rng.uniform(.75, .95), 4)
        masses = {"light": rng.randrange(4400, 5500) / 1e5, "heavy": rng.randrange(5500, 6601) / 1e5}
        for p in (1, 2):
            # 71.572 mm radius. Reject if even the worst possible azimuth exceeds 1.5 mm.
            while True:
                turn = round(rng.uniform(-1, 1), 6)
                dx, dy = [round(rng.uniform(-.001, .001), 9) for _ in range(2)]
                shift = math.hypot(dx, dy) * 1e3
                if shift <= 1 and shift + 2 * 71.572 * abs(math.sin(math.radians(turn) / 2)) <= 1.5:
                    break
            for band, mass in masses.items():
                case = dict(case_id=f"v5-c2mass-g{g:02d}-p{p}-{band}", family="probe", repeat=1,
                            translation_uv_m=[0., 0.], rotation_uv_deg=[0., 0.],
                            friction_static=mu, friction_dynamic=round(.83 * mu, 4),
                            initial_pose_seed=2012150000 + 2*g + p, tube_mass_kg=mass,
                            rotor_shift_xy_m=[dx, dy], rotor_turn_deg=turn)
                rows.append(dict(group=g, pair=p, band=band, case=case))
    rng.shuffle(rows)
    return rows


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def build(layer):
    rows = design()
    (layer / "cases").mkdir()
    write_json(layer / "pilot.json", rows)
    with (layer / "runlist.txt").open("x") as f:
        for row in rows:
            case = row["case"]
            name = case["case_id"]
            write_json(layer / "cases" / (name + ".json"), case)
            print(name, STAGE, file=f)


def loo(x, y, group):
    """One group out. Fixed alpha = number of training observations, unpenalized intercept."""
    errors = np.empty(len(y))
    for g in np.unique(group):
        tr = group != g
        mu, sd = x[tr].mean(0), x[tr].std(0)
        z = (x - mu) / np.where(sd > 1e-10, sd, 1.)
        zt = z[tr]
        intercept = y[tr].mean(0)
        beta = np.linalg.solve(zt @ zt.T + tr.sum()*np.eye(tr.sum()), y[tr] - intercept)
        pred = intercept + (z[~tr] @ zt.T) @ beta
        errors[~tr] = np.linalg.norm(pred - y[~tr], axis=1)
    return errors


def score(rows):
    expected = design()
    key = lambda r: (r["group"], r["pair"], r["band"])
    rows = sorted(rows, key=key)
    if len(rows) != len(expected) or any(any(row[k] != v for k, v in spec.items())
                                       for row, spec in zip(rows, sorted(expected, key=key))):
        raise ValueError("expected exactly the 24 registered pairs")
    for a, b in zip(rows[::2], rows[1::2]):
        if not a["commands_sha256"] or a["commands_sha256"] != b["commands_sha256"]:
            raise ValueError(f"command mismatch for {key(a)}")

    def array(field, dim=None):
        x = np.asarray([r[field] for r in rows], dtype=float)
        if x.ndim != 2 or not x.shape[1] or (dim and x.shape[1] != dim) or not np.isfinite(x).all():
            raise ValueError(field)
        return x

    group = np.array([r["group"] for r in rows])
    drift, y = array("drift_mm", 2), array("target_mm", 2)
    delta = np.linalg.norm(drift[::2] - drift[1::2], axis=1)
    x, transfer = array("early"), array("transfer")
    e0, e1 = loo(x, y, group), loo(np.column_stack([x, transfer]), y, group)
    gain = float(1 - e1.mean()/e0.mean()) if e0.mean() > 0 else 0.
    median = float(np.median(delta))
    return dict(drift_mm=median, early_mm=float(e0.mean()), late_mm=float(e1.mean()), gain=gain,
                passed=bool(median >= .10 and gain >= .10), pair_delta_mm=delta.tolist(),
                predictions=[dict(id=r["case"]["case_id"], early_error_mm=float(a), late_error_mm=float(b))
                             for r, a, b in zip(rows, e0, e1)])


def analyze(layer):
    from extract import extract
    rows = design()
    if json.loads((layer / "pilot.json").read_text()) != rows:
        raise ValueError("manifest changed")
    for r in rows:
        case = r["case"]
        name = case["case_id"]
        episode = layer / "runs" / name / "episode"
        if not (episode / "outcome.json").is_file():
            raise ValueError(f"incomplete: {name}")
        actual = json.loads((episode / "motion.json").read_bytes())["case"]
        if any(actual.get(k) != v for k, v in case.items()):
            raise ValueError(f"case differs: {name}")
        r.update(extract(episode))
        print("checked", name, flush=True)
    result = score(rows)
    write_json(layer / "measurements.json", rows)
    write_json(layer / "pilot-result.json", result)
    print("GATES_PASS" if result["passed"] else "STOP", str(result).split("'pair_delta_mm'")[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["build", "analyze"])
    parser.add_argument("layer", type=Path)
    args = parser.parse_args()
    (build if args.mode == "build" else analyze)(args.layer)
