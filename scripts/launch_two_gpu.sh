#!/usr/bin/env bash
# Start two recorder commands on GPU 0 and GPU 1 without overlapping Kit startup.
# Isaac Sim crashes or hangs when two portable Kit instances initialise at the
# same moment (shared data/cache directories), so GPU 1 starts only after the
# GPU 0 log shows the render-settings line or a 15 minute timeout.
# Usage: launch_two_gpu.sh LOG0 LOG1 -- CMD0... -- CMD1...
set -uo pipefail
LOG0="$1"; LOG1="$2"; shift 2
[[ "$1" == "--" ]] || { echo "expected --" >&2; exit 2; }
shift
CMD0=(); while [[ $# -gt 0 && "$1" != "--" ]]; do CMD0+=("$1"); shift; done
shift
CMD1=("$@")
"${CMD0[@]}" > "${LOG0}" 2>&1 &
pid0=$!
for _ in $(seq 1 180); do
    grep -q -E "pfn-render-settings|pfn-progress" "${LOG0}" 2>/dev/null && break
    kill -0 "${pid0}" 2>/dev/null || break
    sleep 5
done
"${CMD1[@]}" > "${LOG1}" 2>&1 &
pid1=$!
wait "${pid0}"; echo "pfn-exit=$?" >> "${LOG0}"
wait "${pid1}"; echo "pfn-exit=$?" >> "${LOG1}"
