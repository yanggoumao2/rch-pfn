"""Failure pilot 2 (approved by Kunyu 2026-11-10: "好的去吧").

Pilot 1 (fam-B/C, large offsets, low grip) gave 24/24 task successes: a tube that slips in the
hand drops to the bottom under gravity after release. All real failures in the earlier data are
wedge jams in the tight fam-A bore (22.40 mm) at small offsets. Pilot 2 stays on fam-A and pushes
toward wedging: small lateral/tilt offsets, high bore friction, and on half the cases a lower
finger friction so the hand slides over a stuck tube instead of forcing it down.
"""
import json
from pathlib import Path

G = Path("/home/yxy/data/projects/labutopia-20261021/artifacts/generator-v3-failure-20261110")
FAMA = "/work/artifacts/real-tube-station-check/prepared.usdc"
cases = []


def add(cid, family, t_uv, r_uv, bore, grip=None):
    body = {"case_id": cid, "repeat": 1, "family": family,
            "translation_uv_m": t_uv, "rotation_uv_deg": r_uv,
            "friction_static": bore, "friction_dynamic": round(bore * 0.85, 4)}
    if grip is not None:
        body["grip_friction_static"] = grip
        body["grip_friction_dynamic"] = round(grip * 0.83, 4)
    cases.append(body)


# Blocks 1-4: bore friction 1.2, offsets matching where old jams happened; directions alternate
# +u / -v as in the old jams (lat-pu, lat-nv, tilt-pu, tilt-nv).
for grip, tag in ((None, "g100"), (0.4, "g040")):
    for i, mm in enumerate((0.1, 0.2, 0.4, 0.6)):
        t = [mm / 1000, 0.0] if i % 2 == 0 else [0.0, -mm / 1000]
        add(f"v3-p2-lat-{tag}-b120-{int(mm * 1000):04d}um", "failure_pilot2_lateral", t, [0.0, 0.0], 1.2, grip)
    for i, deg in enumerate((0.2, 0.3, 0.4, 0.6)):
        r = [deg, 0.0] if i % 2 == 0 else [0.0, -deg]
        add(f"v3-p2-tilt-{tag}-b120-{int(deg * 1000):04d}mdeg", "failure_pilot2_tilt", [0.0, 0.0], r, 1.2, grip)
# Blocks 5-6: bore friction 1.5, grip unchanged vs grip 0.3.
for grip, tag in ((None, "g100"), (0.3, "g030")):
    add(f"v3-p2-lat-{tag}-b150-0200um", "failure_pilot2_lateral", [0.0002, 0.0], [0.0, 0.0], 1.5, grip)
    add(f"v3-p2-lat-{tag}-b150-0400um", "failure_pilot2_lateral", [0.0, -0.0004], [0.0, 0.0], 1.5, grip)
    add(f"v3-p2-tilt-{tag}-b150-0200mdeg", "failure_pilot2_tilt", [0.0, 0.0], [0.2, 0.0], 1.5, grip)
    add(f"v3-p2-tilt-{tag}-b150-0400mdeg", "failure_pilot2_tilt", [0.0, 0.0], [0.0, -0.4], 1.5, grip)

assert len(cases) == 24 and len({c["case_id"] for c in cases}) == 24
for c in cases:
    (G / "cases" / f"{c['case_id']}.json").write_text(json.dumps(c))
# Interleave blocks of 4 so each parallel batch mixes conditions.
order = [cases[block * 4 + i] for i in range(4) for block in range(6)]
(G / "pilot2-runlist.txt").write_text("".join(f"{c['case_id']} {FAMA}\n" for c in order))
print(len(order), "cases")
