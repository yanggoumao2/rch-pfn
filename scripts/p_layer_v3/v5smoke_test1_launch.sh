#!/bin/bash
# Test 1 (core-layer dose, main control O4b) + test A launcher. method 2026-12-13; reviewed and run by the lead.
#   bash method_test1_launch.sh check   # read-only checks; writes only logs/team-20261212/method/test1/{check.txt,budget/}
#   bash method_test1_launch.sh go      # check, then start the nohup scheduler + watchdog (returns at once)
#   bash method_test1_launch.sh status  # read-only: queue state, GPU 0 memory
# GPU: cuda:0 only (Isaac holds ~31 GB there at 0 % utilisation; V5 does not use cuda:0 while Isaac runs).
# CUDA_DEVICE_ORDER=PCI_BUS_ID so that cuda:0 is nvidia-smi index 0.
# Scheduler: at most 3 runs; a run starts only if GPU 0 free memory >= 12000 MiB, and at least 180 s after the
# previous start (memory ramps up). Watchdog: if free < 4000 MiB, stop the most recently started run (its
# process group), log it, wait 15 min before starting anything, and later resume it from last.pt.
set -u
SELF=$(readlink -f "$0")
P=/home/yxy/data/projects/rch-pfn
O=$P/logs/team-20261212/method/test1
S=$O/state
DATA=data/v5smoke-20261212-210143
CFG=configs/labutopia/v5smoke
FLOPS=$O/flops-t1.json
MAX_RUNS=3; START_FREE=12000; KILL_FREE=4000; RAMP=180; COOLDOWN=900; TICK=20
# label  config  budget-group (arm:dose)
QUEUE="M2-s1:T1_M_L2.yaml:M2
O4b2-s1:T1_O4b_L2.yaml:O4b2
O4b6-s1:T1_O4b.yaml:O4b6
M2-s2:T1_M_L2_s2.yaml:M2
O4b2-s2:T1_O4b_L2_s2.yaml:O4b2
O4b6-s2:T1_O4b_s2.yaml:O4b6
M6-s2:T1_M_s2.yaml:M6
O2L2-s1:T1_O2_L2.yaml:O2L2
MA-s1:TA_M_mcl.yaml:MA"
# sha256 (first 16) of the reviewed configs; the lead fills/checks these after committing them.
declare -A WANT_SHA=(
  [M.yaml]=33e42b43132d3788 [T1_M_L2.yaml]=09c00cb13666bc7c [T1_M_L2_s2.yaml]=3b6a43f9499ea838 [T1_M_s2.yaml]=3567d18dfce79c37 [T1_O4b.yaml]=3650a648dbd48c41
  [T1_O4b_s2.yaml]=aaa3dc5475045db1 [T1_O4b_L2.yaml]=5004ac8f8e665377 [T1_O4b_L2_s2.yaml]=d36f7c32ab8d0e8e [T1_O2_L2.yaml]=0785786cc4976a26 [TA_M_mcl.yaml]=773d690f63a40907
)
run_dir() { echo "$P/runs/v5smoke/t1-$1"; }
free0() { nvidia-smi --query-gpu=memory.free -i 0 --format=csv,noheader,nounits | tr -d ' '; }
log() { echo "$(date '+%F %T') $*" >> $O/scheduler.log; }
cd $P || exit 1
mkdir -p $O/budget $S

check() {
  local fail=0 out=$O/check.txt
  : > $out
  say() { echo "$*" | tee -a $out; }
  say "check $(date -Is) host $(hostname) commit $(git -C $P log --oneline -1)"
  # 1) configs present, sha as reviewed, load + validate on CPU
  for f in "${!WANT_SHA[@]}"; do
    [ -f $CFG/$f ] || { say "FAIL missing $CFG/$f"; fail=1; continue; }
    got=$(sha256sum $CFG/$f | cut -c1-16)
    [ "${WANT_SHA[$f]}" = FILL ] && say "WARN $f sha $got (expected sha not filled in)" && continue
    [ "$got" = "${WANT_SHA[$f]}" ] || { say "FAIL $f sha $got != ${WANT_SHA[$f]}"; fail=1; }
  done
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 .venv/bin/python - "$CFG" "$QUEUE" >> $out 2>&1 <<'PY' || fail=1
import sys
from rch_pfn.config import load_config
cfg_dir, queue = sys.argv[1], sys.argv[2]
for line in queue.splitlines():
    label, name, group = line.split(":")
    c = load_config(f"{cfg_dir}/{name}"); c.validate()
    m, t = c.model, c.train
    print(f"OK {label:8s} {name:20s} core {m.core_layers} pass {m.second_pass} K {m.hypothesis_candidates} "
          f"loops {m.recurrent_loops} seed {t.seed} steps {t.steps} lr {t.learning_rate} batch {t.batch_size} "
          f"percand {t.per_candidate_weight}/{t.per_candidate_temperature}")
PY
  # 2) data present
  [ -f $DATA/manifest.json ] && say "data $DATA manifest $(sha256sum $DATA/manifest.json | cut -c1-16)" || { say "FAIL no $DATA/manifest.json"; fail=1; }
  # 3) read budget: O4b vs M at the same depth (FLOPs at K=9 within 10 %, parameters within 5 %), O2L2 vs M2
  CUDA_VISIBLE_DEVICES= .venv/bin/python - "$FLOPS" "$O/budget" >> $out 2>&1 <<'PY' || fail=1
import json, sys
from pathlib import Path
arms = json.load(open(sys.argv[1]))["arms"]; out = Path(sys.argv[2])
def flops(a): return next(v for k, v in arms[a].items() if k.startswith("K="))
o2 = sorted((a for a in arms if a.startswith("O2L2_r")), key=lambda a: abs(flops(a) / flops("M2") - 1))
pairs = {"O4b6": "M6", "O4b2": "M2", o2[0]: "M2"}
bad = 0
for arm, ref in pairs.items():
    fr, pr = flops(arm) / flops(ref), arms[arm]["parameters"] / arms[ref]["parameters"]
    ok = abs(fr - 1) <= 0.10 and abs(pr - 1) <= 0.05
    bad += not ok
    print(f"{'OK' if ok else 'FAIL'} budget {arm} vs {ref}: FLOPs {flops(arm):.2f}/{flops(ref):.2f} = {fr:.3f}, params {pr:.3f}")
print(f"O2L2 nearest recurrent_loops: {o2[0]} (T1_O2_L2.yaml must use this value)")
for g, src in {"M6": "M6", "M2": "M2", "O4b6": "O4b6", "O4b2": "O4b2", "O2L2": o2[0], "MA": "MA"}.items():
    ref = {"O4b6": "M6", "O4b2": "M2", "O2L2": "M2"}.get(g)
    rec = {"arm": src, "parameters": arms[src]["parameters"], "gflop_per_record": flops(src), "source": sys.argv[1]}
    if ref:
        rec.update(reference=ref, flops_ratio=flops(src) / flops(ref), param_ratio=arms[src]["parameters"] / arms[ref]["parameters"])
    (out / f"{g}.json").write_text(json.dumps(rec, indent=1))
sys.exit(1 if bad else 0)
PY
  loops=$(sed -n 's/^  recurrent_loops: *//p' $CFG/T1_O2_L2.yaml)
  grep -q "nearest recurrent_loops: O2L2_r$loops " $out || { say "FAIL T1_O2_L2.yaml recurrent_loops $loops is not the measured nearest"; fail=1; }
  # 4) run directories: absent, or resumable (last.pt) from an earlier go
  while IFS=: read label name group; do
    d=$(run_dir $label)
    if [ -e $d/summary.json ]; then say "done $label"; elif [ -e $d/last.pt ]; then say "resumable $label"; elif [ -e $d ]; then say "WARN $label dir exists without last.pt (will be moved aside)"; fi
  done <<< "$QUEUE"
  # 5) GPU 0 and order
  say "nvidia-smi index/uuid: $(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | tr '\n' ' ')"
  say "GPU0 free $(free0) MiB (start needs >= $START_FREE, watchdog stops a run below $KILL_FREE)"
  pgrep -f "method_test1_launch.sh daemon" > /dev/null && { say "FAIL a scheduler is already running"; fail=1; }
  [ $fail = 0 ] && say "CHECK OK" || say "CHECK FAILED"
  return $fail
}

start_run() {  # label config group
  local label=$1 name=$2 group=$3 d; d=$(run_dir $label)
  local extra=""
  if [ -e $d/last.pt ]; then extra="--resume $d/last.pt"
  elif [ -e $d ]; then mv $d $d.aborted-$(date +%m%d-%H%M%S); log "moved aside empty-start $d"; fi
  setsid nohup nice -n 19 env CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 .venv/bin/rch-pfn train \
    --config $CFG/$name --data $DATA --run $d --device cuda:0 $extra >> $O/$label.log 2>&1 < /dev/null &
  local pid=$!
  echo "$pid $(date +%s)" > $S/$label.running
  log "start $label pid $pid ${extra:-fresh} free $(free0)"
  # budget.json into the run directory once training has created it (train refuses a nonempty new run dir)
  ( for _ in $(seq 60); do [ -e $d/config.json ] && { cp $O/budget/$group.json $d/budget.json; break; }; sleep 10; done ) &
}

daemon() {
  log "scheduler up pid $$"
  local cool_until=0 last_start=0 last_kill=0
  while :; do
    now=$(date +%s); running=0; newest=""; newest_t=0
    for f in $S/*.running; do
      [ -e "$f" ] || continue
      label=$(basename $f .running); read pid t0 < $f
      if kill -0 $pid 2>/dev/null; then
        running=$((running + 1)); [ $t0 -gt $newest_t ] && { newest=$label; newest_t=$t0; }
      else
        rm -f $f
        if [ -e $(run_dir $label)/summary.json ]; then touch $S/$label.done; log "done $label"
        elif [ -e $S/$label.stopped ]; then :
        else touch $S/$label.failed; log "FAILED $label (exit without summary; see $O/$label.log; not retried)"; fi
      fi
    done
    fr=$(free0)
    # after a stop, give the GPU 90 s to release memory before judging again (avoid stopping two in a row)
    if [ -n "$fr" ] && [ "$fr" -lt $KILL_FREE ] && [ -n "$newest" ] && [ $((now - last_kill)) -ge 90 ]; then
      read pid t0 < $S/$newest.running
      touch $S/$newest.stopped; kill -TERM -- -$pid 2>/dev/null
      log "WATCHDOG free $fr < $KILL_FREE: stopped $newest (pid $pid); resumes from last.pt later"
      cool_until=$((now + COOLDOWN)); last_kill=$now; sleep $TICK; continue
    fi
    pending=""
    while IFS=: read label name group; do
      [ -e $S/$label.done ] || [ -e $S/$label.failed ] || [ -e $S/$label.running ] || { pending="$label:$name:$group"; break; }
    done <<< "$QUEUE"
    if [ -z "$pending" ] && [ $running = 0 ]; then log "all finished"; break; fi
    if [ -n "$pending" ] && [ $running -lt $MAX_RUNS ] && [ $now -ge $cool_until ] && [ $((now - last_start)) -ge $RAMP ] \
       && [ -n "$fr" ] && [ "$fr" -ge $START_FREE ]; then
      IFS=: read label name group <<< "$pending"
      rm -f $S/$label.stopped
      start_run $label $name $group; last_start=$now
    fi
    sleep $TICK
  done
}

case "${1:-check}" in
  check) check ;;
  go) check || exit 1
      nohup bash $SELF daemon >> $O/scheduler.err 2>&1 < /dev/null &
      echo "scheduler pid $!; log $O/scheduler.log" ;;
  daemon) daemon ;;
  status) date; echo "GPU0 free $(free0) MiB"; ls $S 2>/dev/null; tail -5 $O/scheduler.log 2>/dev/null
          for d in $P/runs/v5smoke/t1-*/; do [ -e $d/train.jsonl ] && echo "$d $(tail -1 $d/train.jsonl | grep -o '"step": [0-9]*')"; done ;;
  *) echo "usage: $0 check|go|status"; exit 2 ;;
esac
