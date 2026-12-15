"""Verify 0% V5 measurements and export a compact, de-identified table from existing outputs."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np
from v5_rev10_results import LOG, RUNS, TAGS, metadata

root = LOG / "recovery-20261215"
meta = metadata()
hashes = {}
records = []
for name in Path("configs/labutopia/v5/test_whitelist.txt").read_text().splitlines():
    arm = name.split("-")[1]
    for tag, split in TAGS.items():
        base = RUNS / name / ("eval-" + tag)
        files = [base]
        if arm in ("O1", "O5"):
            files.append(LOG / "supp-rev10" / name / split)
        tables = []
        for path in files:
            for file in (path / "episodes.jsonl", path / "summary.json"):
                hashes[str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
            rows = [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines()]
            tables.append({r["system_id"] + "-" + r["episode_id"]: r for r in rows if r["query_fraction"] == 0})
            assert set(tables[-1]) == set(meta[tag]["keys"])
        for i, key in enumerate(meta[tag]["keys"]):
            a = tables[0][key]
            true = np.array(a["true_offset_uv_mm"])
            mu = a["q1"]["offset_uv_mm"]
            coverage = det = ""
            if len(tables) == 2:
                b = tables[1][key]
                assert np.allclose(true, b["true_offset_uv_mm"], atol=1e-6, rtol=0)
                if arm == "O5":
                    assert len(b["forwards"]) == 9
                    mus = np.array([v["mu_uv_mm"] for v in b["forwards"]])
                    covs = np.array([v["sigma_uv_mm2"] for v in b["forwards"]])
                    mu = mus.mean(0)
                    m = mus - mu
                    assert np.allclose(mu, b["mu_uv_mm"], atol=1e-10, rtol=0)
                    assert np.allclose(covs.mean(0) + m.T @ m / 9, b["sigma_uv_mm2"], atol=1e-10, rtol=0)
                coverage, det = int(b["covered"]), b["det_quarter_mm"]
            e = mu - true
            records.append([name, tag, key, a["family"], *e, float(np.hypot(*e)), coverage, det,
                            meta[tag]["w"][i], meta[tag]["friction"][i]])
assert len(records) == 23 * (75 + 75 + 180)
with (root / "q0.csv").open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["run", "split", "episode", "family", "error_u_mm", "error_v_mm", "norm_mm",
                "covered95", "det_quarter_mm", "weight", "effective_friction"])
    w.writerows(records)
(root / "input-hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
print("verified", len(records), "measurements from", len(hashes), "files")
