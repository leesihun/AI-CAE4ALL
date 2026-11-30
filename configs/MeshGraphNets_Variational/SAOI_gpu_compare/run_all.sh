#!/usr/bin/env bash
# SAOI on the r15 base, 1 GPU per board half versus 3 GPUs per half, all 8 cards of node 135.
#
#   mkdir -p output/meshgraphnets-v/saoi_gpu_compare
#   nohup bash configs/MeshGraphNets_Variational/SAOI_gpu_compare/run_all.sh \
#       > output/meshgraphnets-v/saoi_gpu_compare/run.out 2>&1 &
#
# Four trainings start together, each on its own cards (set by gpu_ids in its config):
#
#   arm     half  cards
#   bot_g1  bot   0
#   top_g1  top   1
#   bot_g3  bot   2 3 4   (DDP)
#   top_g3  top   5 6 7   (DDP)
#
# Each arm is its own chain: train, then (as soon as ITS checkpoint is fresh) inference
# on the three evaluation sets, in series, on the arm's first card. The arms never wait
# for each other. The model and schedule are ../SAOI_hybrid_run's (r15 base, 1000 epochs,
# prior-only from 700); see README.md for what differs between the 1- and 3-GPU arms.
#
# The bot_g1 / bot_g3 pair share one hierarchy cache (same dataset, same config digest),
# as do top_g1 / top_g3: the first process to need it builds it under a lock file and the
# others wait, so the 3-GPU arms may sit in "[mscache] ... polling" for a few minutes.
#
# Ends by printing brief.py's block ("==== TYPE THIS BACK ====").
#
# Useful overrides:
#   PYTHON, ARMS, INFER_TAGS, STAGGER, THREADS_PER_JOB
#   PREFLIGHT=1, STRICT_PREFLIGHT=1, EVAL_PREFLIGHT=1, TRAIN=1, INFER=1
set -uo pipefail

PYTHON="${PYTHON:-python}"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Four jobs and eight ranks share the node's CPUs; do not let each grab every core.
THREADS_PER_JOB="${THREADS_PER_JOB:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$THREADS_PER_JOB}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-$THREADS_PER_JOB}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT" || exit 1

CFG_DIR="$SCRIPT_DIR"
CHECKER="$SCRIPT_DIR/../SAOI_run/check_eval_inputs.py"
OUT_ROOT="output/meshgraphnets-v/saoi_gpu_compare"
LOG_ROOT="${LOG_ROOT:-$OUT_ROOT/run_logs}"

ARMS="${ARMS:-bot_g1 top_g1 bot_g3 top_g3}"
INFER_TAGS="${INFER_TAGS:-s26fe_main s26fe_sec sm_l345u_main}"
PREFLIGHT="${PREFLIGHT:-1}"
STRICT_PREFLIGHT="${STRICT_PREFLIGHT:-1}"
EVAL_PREFLIGHT="${EVAL_PREFLIGHT:-1}"
TRAIN="${TRAIN:-1}"
INFER="${INFER:-1}"
STAGGER="${STAGGER:-10}"

mkdir -p "$LOG_ROOT"
rc=0
SKIPPED=""

echo "=================================================================="
echo " SAOI r15 base: 1 GPU vs 3 GPUs per half  (train -> infer)"
echo "=================================================================="
echo "  arms      : $ARMS"
echo "  eval sets : $INFER_TAGS"
echo "  output    : $OUT_ROOT"
echo "  threads   : OMP $OMP_NUM_THREADS, BLAS $OPENBLAS_NUM_THREADS ($(nproc 2>/dev/null || echo ?) CPUs)"
if command -v nvidia-smi >/dev/null 2>&1; then
    timeout -k 5 60 nvidia-smi --query-gpu=index,name,memory.used,memory.total \
        --format=csv,noheader | sed 's/^/      /' || echo "      (nvidia-smi did not answer)"
fi

# The _compare_ file must describe the same part as its _infer_ file.
if [ "$EVAL_PREFLIGHT" = "1" ] && [ "$INFER" = "1" ]; then
    echo "---- same-condition data preflight ------------------------------"
    if ! "$PYTHON" "$CHECKER" --config-dir "$CFG_DIR" \
            > "$LOG_ROOT/eval_inputs.check.log" 2>&1; then
        echo "Inference data preflight FAILED -- $LOG_ROOT/eval_inputs.check.log" >&2
        exit 1
    fi
    echo "  infer/compare pairs OK"
fi

if [ "$PREFLIGHT" = "1" ] && [ "$TRAIN" = "1" ]; then
    echo "---- model preflight --------------------------------------------"
    ok=""
    for arm in $ARMS; do
        cfg="$CFG_DIR/config_train_${arm}.txt"
        if [ ! -f "$cfg" ]; then
            echo "  arm $arm  MISSING CONFIG"
            SKIPPED="$SKIPPED $arm(config)"
            continue
        fi
        if "$PYTHON" AI_CAE4ALL_main.py --config "$cfg" --check \
                > "$LOG_ROOT/${arm}.check.log" 2>&1; then
            echo "  arm $arm  OK"
            ok="$ok $arm"
        else
            echo "  arm $arm  FAILED -- $LOG_ROOT/${arm}.check.log"
            sed -n '/ERRORS/,$p' "$LOG_ROOT/${arm}.check.log" | head -8 | sed 's/^/      /'
            SKIPPED="$SKIPPED $arm(preflight)"
        fi
    done
    if [ -n "$SKIPPED" ] && [ "$STRICT_PREFLIGHT" = "1" ]; then
        echo "STRICT_PREFLIGHT=1; no partial experiment will be launched." >&2
        exit 1
    fi
    ARMS="$(echo "$ok" | xargs)"
    [ -n "$ARMS" ] || { echo "Every arm failed preflight." >&2; exit 1; }
fi

# One arm: train, then infer on its first card. Exit status 1 on any failure.
run_arm() {
    arm="$1"
    marker="$LOG_ROOT/${arm}.launch.marker"
    if [ "$TRAIN" = "1" ]; then
        : > "$marker"
        "$PYTHON" AI_CAE4ALL_main.py --config "$CFG_DIR/config_train_${arm}.txt" \
            > "$OUT_ROOT/${arm}.stdout" 2>&1
        train_rc=$?
        checkpoint="$OUT_ROOT/${arm}.pth"
        # A stale or absent checkpoint must never flow into inference after a failed run.
        if [ "$train_rc" -ne 0 ] || [ ! -f "$checkpoint" ] || [ ! "$checkpoint" -nt "$marker" ]; then
            echo "  arm $arm FAILED to train (rc=$train_rc) -- $OUT_ROOT/${arm}.stdout"
            return 1
        fi
        echo "  arm $arm trained -> $checkpoint"
    fi
    [ "$INFER" = "1" ] || return 0
    [ -f "$OUT_ROOT/${arm}.pth" ] || return 1
    arm_rc=0
    for tag in $INFER_TAGS; do
        cfg="$CFG_DIR/config_infer_${arm}_${tag}.txt"
        if "$PYTHON" AI_CAE4ALL_main.py --config "$cfg" \
                > "$LOG_ROOT/${arm}.infer_${tag}.log" 2>&1; then
            echo "  arm $arm $tag inferred"
        else
            echo "  arm $arm $tag FAILED -- $LOG_ROOT/${arm}.infer_${tag}.log"
            arm_rc=1
        fi
    done
    return "$arm_rc"
}

echo "---- train + infer, all arms at once ----------------------------"
pids=""
for arm in $ARMS; do
    run_arm "$arm" &
    pid=$!
    pids="$pids $pid"
    echo "  arm $arm launched (pid $pid)"
    sleep "$STAGGER"
done
for pid in $pids; do
    wait "$pid" || rc=1
done

if [ -n "$SKIPPED" ]; then
    echo "SKIPPED -- campaign incomplete:$SKIPPED" >&2
fi
echo "Finished with rc=$rc"
echo
"$PYTHON" "$SCRIPT_DIR/brief.py" || true
exit "$rc"
