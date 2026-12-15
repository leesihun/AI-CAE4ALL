#!/usr/bin/env bash
# Stop r20: the process in output/b300_r20/run.pid and everything it started. Files stay; run_136.sh resumes.
#   bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r20/stop_136.sh
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." || exit 1
pid="$(cat output/b300_r20/run.pid 2>/dev/null)"
[ -n "$pid" ] && grep -qz "run_136.sh" "/proc/$pid/cmdline" 2>/dev/null || { echo "r20 is not running"; exit 0; }
tree() { local c; echo "$1"; for c in $(pgrep -P "$1"); do tree "$c"; done; }   # the launcher's children have their own group
pids=($(tree "$pid"))
kill "${pids[@]}" 2>/dev/null
for _ in $(seq 20); do kill -0 "${pids[@]}" 2>/dev/null || break; sleep 1; done
for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && kill -9 "$p"; done
rm -f output/b300_r20/run.pid
echo "stopped r20 (${#pids[@]} processes)"
