#!/usr/bin/env bash
# Read-only. Run on HP via Windows ssh hp-workstation bash -s.
set -euo pipefail
P=/home/yxy/data/projects/rch-pfn
A=/home/yxy/data/projects/labutopia-20261021/artifacts
L=$A/p-layer-v5-c2mass-20261215
T=$P/logs/mainline/c2mass-20261215
cd "$T"
date -Is
sha256sum --quiet -c seal.sha256
sha256sum --quiet -c SHA256SUMS
(cd "$L" && sha256sum --quiet -c "$T/inputs.sha256")
printf 'C2 launch PID '
cat job.pid
tail -4 "$L/status.log"
awk '$2=="start"{s++} $2=="end"{e++; if ($NF=="outcome=no") m++}
     END{print "started",s+0,"ended",e+0,"missing at exit",m+0,"active",s-e}' "$L/status.log"
"$P/.venv/bin/python" - "$L" <<'PY'
import sys, json
from pathlib import Path
from collections import Counter
layer = Path(sys.argv[1])
rows = json.loads((layer/"pilot.json").read_bytes())
done = Counter()
phases = Counter()
for row in rows:
    folder = layer/"runs"/row["case"]["case_id"]/"episode"
    if (folder/"outcome.json").is_file():
        done[row["group"],row["pair"]] += 1
    elif (folder/"physics-status.json").is_file():
        try:
            phases[json.loads((folder/"physics-status.json").read_bytes())["phase"]] += 1
        except (OSError, ValueError, KeyError):
            phases["unknown"] += 1
print("outputs",sum(done.values()),"/ 48, complete pairs",sum(v == 2 for v in done.values()),"/ 24")
print("phases",dict(phases))
PY
nvidia-smi --query-gpu=index,memory.used --format=csv
if [[ -f exit.log ]]; then
    cat exit.log
    grep -q 'pilot exit=0$' exit.log || { tail -10 job.log; exit 1; }
    sha256sum -c outputs.sha256
    "$P/.venv/bin/python" - "$L/pilot-result.json" <<'PY'
import sys, json
r = json.load(open(sys.argv[1]))
print({k:r[k] for k in ("drift_mm", "early_mm", "late_mm", "gain", "passed")})
PY
else
    ps -p "$(cat job.pid)" -o pid,etime,stat,cmd
fi
