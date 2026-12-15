#!/usr/bin/env bash
# Stop every r20 training on this node: the train_ae.py processes whose --out is under output/metric_ae/r20/.
# Lists them first, then kills them by PID (SIGTERM, SIGKILL after 20 s for any left). Their outputs stay.
#   bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r20/stop_136.sh
set -u
pids=()
for p in $(pgrep -f "metric_ae/train_ae.py" || true); do
    cmd="$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null)"
    case "$cmd" in *"/output/metric_ae/r20/"*) pids+=("$p"); echo "  $p  ${cmd:0:160}";; esac
done
[ "${#pids[@]}" -gt 0 ] || { echo "no r20 training running"; exit 0; }
kill "${pids[@]}"
for _ in $(seq 20); do
    alive=(); for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive+=("$p"); done
    [ "${#alive[@]}" -eq 0 ] && { echo "stopped ${#pids[@]} r20 trainings"; exit 0; }
    sleep 1
done
kill -9 "${alive[@]}" 2>/dev/null; echo "stopped ${#pids[@]} r20 trainings (${#alive[@]} needed SIGKILL)"
