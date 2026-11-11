"""Scaled failure generation, 96 cases (approved by Kunyu 2026-11-10: "Run 96 cases").

Pilot 2 (fam-A, 22.40 mm bore) found clean mid-insertion wedge jams mainly with tilt plus high bore
friction; large lateral offsets with high friction and full grip blew up the physics. This set is
tilt-heavy, keeps lateral offsets small and pairs them with a lower finger friction.
"""
import json
import random
from pathlib import Path

G = Path("/home/yxy/data/projects/labutopia-20261021/artifacts/generator-v3-failure-20261110")
FAMA = "/work/artifacts/real-tube-station-check/prepared.usdc"
DIRS = {"pu": (1.0, 0.0), "nu": (-1.0, 0.0), "pv": (0.0, 1.0), "nv": (0.0, -1.0)}
cases = []


def add(cid, family, t_mm, t_dir, r_deg, r_dir, bore, grip):
    tu, tv = DIRS[t_dir]; ru, rv = DIRS[r_dir]
    body = {"case_id": cid, "repeat": 1, "family": family,
            "translation_uv_m": [round(tu * t_mm / 1000, 6), round(tv * t_mm / 1000, 6)],
            "rotation_uv_deg": [round(ru * r_deg, 4), round(rv * r_deg, 4)],
            "friction_static": bore, "friction_dynamic": round(bore * 0.85, 4)}
    if grip is not None:
        body["grip_friction_static"] = grip
        body["grip_friction_dynamic"] = round(grip * 0.83, 4)
    cases.append(body)


def g(grip):
    return "g100" if grip is None else f"g{int(round(grip * 100)):03d}"


# A: tilt, 3 bore x 2 grip x 4 angles x 2 directions = 48.
for bore in (1.2, 1.35, 1.5):
    for grip in (None, 0.5):
        for deg in (0.2, 0.3, 0.4, 0.5):
            for d in ("pu", "nv"):
                add(f"v3-s-tilt-{d}-b{int(bore * 100)}-{g(grip)}-{int(deg * 1000):04d}mdeg",
                    "failure_scale_tilt", 0, "pu", deg, d, bore, grip)
# B: tilt, bore 1.5, grip 0.4, other directions = 8.
for deg in (0.25, 0.35, 0.45, 0.55):
    for d in ("nu", "pv"):
        add(f"v3-s-tilt-{d}-b150-g040-{int(deg * 1000):04d}mdeg", "failure_scale_tilt", 0, "pu", deg, d, 1.5, 0.4)
# C: tilt, bore 1.35, full grip, other directions = 8.
for deg in (0.25, 0.35, 0.45, 0.55):
    for d in ("nu", "pv"):
        add(f"v3-s-tilt-{d}-b135-g100-{int(deg * 1000):04d}mdeg", "failure_scale_tilt", 0, "pu", deg, d, 1.35, None)
# D: small lateral with grip 0.4, 2 bore x 8 offsets, alternating directions = 16.
for bore in (1.2, 1.5):
    for i, mm in enumerate((0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)):
        d = ("pu", "nv", "nu", "pv")[i % 4]
        add(f"v3-s-lat-{d}-b{int(bore * 100)}-g040-{int(mm * 1000):04d}um", "failure_scale_lateral", mm, d, 0, "pu", bore, 0.4)
# E: small lateral plus tilt, 2 offsets x 2 angles x 2 bore x 2 grip = 16.
for mm in (0.1, 0.2):
    for deg in (0.2, 0.3):
        for bore in (1.2, 1.5):
            for grip in (None, 0.5):
                add(f"v3-s-mix-b{int(bore * 100)}-{g(grip)}-{int(mm * 1000):04d}um-{int(deg * 1000):04d}mdeg",
                    "failure_scale_mixed", mm, "pu", deg, "nv", bore, grip)

assert len(cases) == 96 and len({c["case_id"] for c in cases}) == 96
for c in cases:
    (G / "cases" / f"{c['case_id']}.json").write_text(json.dumps(c))
order = list(cases)
random.Random(20261110).shuffle(order)  # mix conditions across parallel batches
(G / "scale-runlist.txt").write_text("".join(f"{c['case_id']} {FAMA}\n" for c in order))
print(len(order), "cases")
