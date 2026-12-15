#!/usr/bin/env bash
# B300 round 20, node 136, 8 jobs, one GPU each:
#   eflow_sar_s42-46   SAR on EllipseFlow again, 5 seeds: one of r19's three SAR seeds scored far worse than the
#                      other two. Recipe = r19's, but batch 32 at once instead of 8 x 4 accumulated.
#   hs_wing_vh_s42-44  taken over from r19 node 135, where they had not started (r19's configs and output paths).
#                      On 135 first:  touch output/b300_r19/stop_135   (its running jobs and their fields finish).
#
#   bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r20/run_136.sh
#   GPUS="4 5 6 7" bash .../run_136.sh                           # these cards only
#   JOBS="eflow_sar_s42 hs_wing_vh_s42" bash .../run_136.sh      # some of the jobs
#   python configs/MeshGraphNets_Variational/hyperparameter_sweep/r20/brief.py     # any time
#   bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r20/stop_136.sh    # stop it
#
# With 8 cards each job has its own, the SAR seeds on the ones with the fewest running processes now. With fewer
# cards (GPUS=) at most 2 of these jobs share one and the rest queue. Cards in use by other jobs are shared.
# First stops the old r20 (the evaluation-AE arms) if it still runs; its files in output/metric_ae/r20 stay.
# Then per job: train -> sample the fields -> FD / residual / W2 QoI on the CPU (r19/metric_pca/score_pca.py,
# into output/metric_pca/r20). It runs in the background, the terminal can close.
# Start it again after an interruption: finished steps are skipped, a training resumes.
# Logs: output/b300_r20/run.out, output/b300_r20/logs/.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"; cd "$ROOT" || exit 1
CFG="${HERE#"$ROOT"/}"
OUT=output/b300_r20
JOBS="${JOBS:-eflow_sar_s42 eflow_sar_s43 eflow_sar_s44 eflow_sar_s45 eflow_sar_s46 hs_wing_vh_s42 hs_wing_vh_s43 hs_wing_vh_s44}"
PYTHON="${PYTHON:-python}"
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
fail() { echo "CHECK FAILED: $*"; exit 2; }
say() { echo "$(date '+%m-%d %H:%M')  $*"; }

config_of() {   # train|infer job
    case "$2" in hs_*) echo "$CFG/../r19/config_$1_$2.txt" ;; *) echo "$CFG/config_$1_$2.txt" ;; esac
}
run_of() { case "$1" in hs_*) echo "output/b300_r19/$1" ;; *) echo "$OUT/$1" ;; esac; }
python_of() { case "$1" in *_sar_*) echo "$SAR_PYTHON" ;; *) echo "$MGNV_PYTHON" ;; esac; }

score() {   # dataset: all of its jobs whose fields are complete; one scoring at a time, finished jobs from the cache
    (
        flock 9
        sets=()
        for f in "$OUT"/status/*"$1"_*.inferred; do
            j="$(basename "$f" .inferred)"; [ -f "$f" ] && sets+=("$j=$(run_of "$j")/infer")
        done
        CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
            "$MGNV_PYTHON" -B "$CFG/../r19/metric_pca/score_pca.py" --datasets "$1" --sets "${sets[@]}" \
            --out output/metric_pca/r20 > "$OUT/logs/score_$1.out" 2>&1 \
            && say "scored $1: ${#sets[@]} jobs" || say "scoring $1 FAILED -- $OUT/logs/score_$1.out"
    ) 9> "$OUT/status/score.lock"
}

one_job() {   # card job
    local g="$1" j="$2" ck st="$OUT/status/$2" py rc
    ck="$(run_of "$j")/model.pth"; py="$(python_of "$j")"
    if [ ! -f "$st.trained" ] || [ ! -f "$ck" ]; then
        echo "trains on GPU $g" > "$st.state"; say "$j train start, GPU $g"
        CUDA_VISIBLE_DEVICES="$g" "$PYTHON" AI_CAE4ALL_main.py --python "$py" \
            --config "$(config_of train "$j")" > "$OUT/logs/$j.train.out" 2>&1
        rc=$?
        if [ $rc -ne 0 ] || [ ! -f "$ck" ]; then
            echo "FAILED train rc=$rc" > "$st.state"; say "$j train FAILED rc=$rc -- $OUT/logs/$j.train.out"; return
        fi
        date +%s > "$st.trained"; rm -f "$st.inferred"; say "$j train done"
    fi
    if [ ! -f "$st.inferred" ]; then
        echo "samples on GPU $g" > "$st.state"
        CUDA_VISIBLE_DEVICES="$g" "$PYTHON" AI_CAE4ALL_main.py --python "$py" \
            --config "$(config_of infer "$j")" > "$OUT/logs/$j.infer.out" 2>&1
        rc=$?
        if [ $rc -ne 0 ]; then
            echo "FAILED sampling rc=$rc" > "$st.state"; say "$j sampling FAILED rc=$rc -- $OUT/logs/$j.infer.out"; return
        fi
        date +%s > "$st.inferred"; say "$j sampled"
    fi
    echo "is scored" > "$st.state"
    case "$j" in *eflow*) score eflow ;; *) score wing ;; esac
    echo "done" > "$st.state"
}

if [ "${1:-}" = "--run" ]; then      # the background part
    trap 'rm -f "$OUT/run.pid"' EXIT
    slots=($GPUS $GPUS); jobs=($JOBS); say "start: ${#jobs[@]} jobs, cards (emptiest first) $GPUS"
    for j in $JOBS; do echo "queued" > "$OUT/status/$j.state"; done
    for c in "${!slots[@]}"; do
        ( for i in "${!jobs[@]}"; do [ $((i % ${#slots[@]})) -eq "$c" ] && one_job "${slots[$c]}" "${jobs[$i]}"; done ) &
    done
    wait; say "all jobs finished"; exit 0
fi

# ---- checks, then the background part
mkdir -p "$OUT/logs" "$OUT/status"
pid="$(cat "$OUT/run.pid" 2>/dev/null)"
[ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && fail "r20 already runs (pid $pid); stop it first: bash $CFG/stop_136.sh"
for p in $(pgrep -f "metric_ae/train_ae.py" || true); do      # the old r20, by its own output directory
    case "$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null)" in
        *"/output/metric_ae/r20/"*) kill "$p" && echo "stopped old r20 AE training, pid $p" ;;
    esac
done
resolve() { "$PYTHON" -c "
from pathlib import Path
from ai_cae4all.settings import LocalSettings
print(LocalSettings.load(Path('.')).resolve_python('$1', '$2'))" 2>/dev/null; }
export SAR_PYTHON="${SAR_PYTHON:-$(resolve sar sar)}" MGNV_PYTHON="${MGNV_PYTHON:-$(resolve meshgraphnets-v meshgraphnets_variational)}"
[ -n "$SAR_PYTHON" ] || fail "no SAR python (set SAR_PYTHON)"
[ -n "$MGNV_PYTHON" ] || fail "no MGN-V python for the scoring (set MGNV_PYTHON)"
for j in $JOBS; do
    for k in train infer; do [ -f "$(config_of $k "$j")" ] || fail "no config $(config_of $k "$j")"; done
    case "$j" in *eflow*) d=ex4_ellipseflow ;; *) d=ex5_wing ;; esac
    for f in "$d.h5" "${d}_infer.h5"; do [ -f "dataset/probabilistic/$f" ] || fail "$j: missing dataset/probabilistic/$f"; done
done
if [ -z "${GPUS:-}" ]; then      # every card, the ones with the fewest running processes first
    apps="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null)"
    GPUS="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | while IFS=', ' read -r g u; do
        echo "$(grep -c "$u" <<< "$apps") $g"; done | sort -n -s -k1,1 | awk '{print $2}' | xargs)"
fi
[ -n "$GPUS" ] || fail "no GPU found"
for g in $GPUS; do
    CUDA_VISIBLE_DEVICES="$g" "$SAR_PYTHON" -c "import torch; torch.ones(8, device='cuda').sum().item()" 2>/dev/null || fail "GPU $g does not work"
    used="$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
    [ "${used:-0}" -lt 4000 ] 2>/dev/null || echo "note: GPU $g already has $used MiB in use; it is shared"
done
for j in $JOBS; do case "$j" in *_s42) ;; *) continue ;; esac
    "$PYTHON" AI_CAE4ALL_main.py --python "$(python_of "$j")" --config "$(config_of train "$j")" --check > "$OUT/logs/check.out" 2>&1 \
        || { tail -20 "$OUT/logs/check.out"; fail "the launcher rejects $(config_of train "$j")"; }
done
export JOBS GPUS PYTHON
nohup setsid bash "$HERE/run_136.sh" --run >> "$OUT/run.out" 2>&1 < /dev/null &
echo $! > "$OUT/run.pid"
echo "running in the background (pid $!). progress: python $CFG/brief.py"
