#!/usr/bin/env bash
# B300 round 19 (the HI-MGN-V paper's three examples -- Shell, EllipseFlow, Wing -- x {HI-MGN-V
# hybrid, HI-MGN det, SAR, LDGN} x seeds 42-44, all trained on 100 % of the training files),
# split over two B300 nodes: 135 = Shell (but the 240/360-epoch rows) + its whole-field
# inference + the low-priority hs_* sweep, 136 = the Shell 240/360-epoch rows, EllipseFlow and
# Wing (jobs.txt column 1). Each node runs its rows on its 8 cards as one queue.
# Do not call this file directly; run, from the repo root or anywhere:
#
#   bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/run_135.sh   (on node 135)
#   bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/run_136.sh   (on node 136)
#
# jobs.txt is the job table (node, job, method, train config, infer
# config), written by make_sweep.py; README.md says what each job is
# for. Job k starts on the k-th slot (GPUS lists a card once per slot);
# each slot that frees up takes the next line. A train config of '-' is an
# inference-only job: it samples the checkpoint its infer config names. When a
# training job of the same table writes that checkpoint, it waits for it.
#
# No nohup: the checks (stages 1-3) run in the terminal, and when they pass the
# jobs go to the background on their own, so the terminal can close.
#   progress:  tail -f output/b300_r19/run_<node>.out
#   result:    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/brief.py <node>
#              (one block per node: each node types back its own)
# The run log ends with the block between "==== TYPE THIS BACK ====" and
# "==== END ====" (brief.py); brief.py prints the same block at any time.
#
# ORDER OF WORK
#   0. guard        no run of round 18 may be alive on this node (it shares the cards).
#   1. environment  launcher python imports ai_cae4all; the MGN-V interpreter
#                   imports torch / torch_geometric / h5py / scipy and runs a bf16
#                   matmul and a scatter on GPU 0; the checkout has split_group_attr,
#                   the keys of rounds 13-15 and inference_sampler; SAR / LDGN import.
#   2. data         every dataset a config names exists (exact case), and so
#                   does the checkpoint of every inference-only job; every file
#                   has its sample count (ex3 13440 / 4096, ex4 57010 / 20402,
#                   ex5 250000 / 40000).
#   3. --check      the launcher's full preflight on every config of the queue,
#                   8 at a time (inference configs without the path layer while
#                   their checkpoint does not exist yet).
#   Any failure in 0-3 aborts before a GPU-hour is spent, says why, and
#   prints a one-line block to type back.
#   4. jobs         per job: train (none for a '-' job, or when the checkpoint is there:
#                   below), then its inference. shell_* and noprior_shell_* : spread_metrics.json +
#                   ../plots.py --k 64 (QoI u_max). A shell_* row's inference rows run right after
#                   it in the same slot (run_chain). fields_shell_*, eflow_*, wing_* save every draw and
#                   ../field_scores.py scores them (field_scores.json: precision / coverage,
#                   realism ratio R, W2 of the joint field, their floors); eflow_* then
#                   ../qoi_cd.py (C_D of every field and state into spread_values.npz); the
#                   rollout files are KEPT (KEEP_ROLLOUTS=1, the default since 2026-12-11), so
#                   every job can be scored again; every job ends with ../plots.py
#                   (spread_w2.json: the QoI W2 per geometry, its floor).
#   5. summary      ok / the failed stage per job, then the brief.py block.
#
# A job that already finished is skipped. Its training: the checkpoint exists, there is
# no <checkpoint>.resume (an unfinished run), status/<job>.trained exists, and the
# train config is not newer than that file. Its inference: the score file
# (field_scores.json or spread_metrics.json) exists and is newer than the infer config. So after a stop or a
# crash, run the same command again: finished jobs are skipped, unfinished
# trainings continue from their resume state (resume_training True).
#
# Status for brief.py: output/b300_r19/run_logs/<node>/status/
# <job>.{state,err,trained,train_start,train_end,infer_start,infer_end,inferfail},
# _start, _end, _abort. Stdout per stage:
# run_logs/<node>/<job>.<train|infer|fields|qoi_cd|plots>.out.
#
# Overrides, in front of the command (GPUS="0 2 3" bash run_135.sh):
#   PYTHON (launcher), MGNV_PYTHON (default from ai_cae4all.local.toml),
#   SAR_PYTHON, LDGN_PYTHON (default: their [python] entry, else MGN-V's interpreter),
#   GPUS (run_135.sh, written by make_sweep.py: every card once per job it takes;
#   slot s takes job s first, so list every card once before any twice),
#   THREADS_PER_JOB=2, PROBE_TIMEOUT=900, PREFLIGHT=1, TRAIN=1, INFER=1,
#   DETACH=1 (0 keeps the jobs in this terminal; the default when stdout is
#   not a terminal), JOBS="a b" (only these, in this order, run again even if done),
#   REDO=1 (every job again, from scratch),
#   LANE / WAIT_FREE (a second run of the same round beside one still going, over the
#   jobs.txt rows whose 6th column names the lane; r19 has none),
#   MPS=0 (run_135.sh sets it; 1: the jobs of one card share it through MPS instead of
#   time-slicing),
#   KEEP_ROLLOUTS=1 (0: delete a job's rollout_sample*.h5 once field_scores.py and
#   qoi_cd.py have scored them, as before 2026-12-11).
# Inference-only rerun:  TRAIN=0 JOBS="..." bash run_135.sh
# End the queue early:   touch output/b300_r19/stop_135   (running jobs finish,
#                        no new job starts; the next run deletes it)
#
# The script calls itself: SWEEP_PHASE=run is the background driver (stages 4-5).
set -uo pipefail

NODE="${1:-}"
case "$NODE" in
    135|136) ;;
    *) echo "usage: bash run_135.sh or bash run_136.sh   (run_node.sh takes the node: 135 or 136)"; exit 2 ;;
esac
PHASE="${SWEEP_PHASE:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
ROUND="$(basename "$SCRIPT_DIR")"   # r19
[ -f "$SCRIPT_DIR/jobs.txt" ] || {
    echo "$ROUND has no jobs.txt: generate it first, python $SCRIPT_DIR/make_sweep.py"; exit 2; }
TAG="$(echo "$ROUND" | tr '[:lower:]' '[:upper:]')"

PYTHON="${PYTHON:-python}"
KEEP_ROLLOUTS="${KEEP_ROLLOUTS:-1}"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# 7+ trainers per node, each with 4 torch threads + 4 loader workers. Without
# the caps every pool starts one thread per core and the CPU sits at 100%
# while the GPUs wait (round 1).
THREADS_PER_JOB="${THREADS_PER_JOB:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$THREADS_PER_JOB}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
# use_compile: Inductor starts min(32, cores) compile workers per process by default,
# 14 trainers x 32 at startup.
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-$THREADS_PER_JOB}"

REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$REPO_ROOT" || exit 1
SWEEP_DIR="${SCRIPT_DIR#"$REPO_ROOT"/}"
JOB_TABLE="$SWEEP_DIR/jobs.txt"

GPUS="${GPUS:-}"
PREFLIGHT="${PREFLIGHT:-1}"
TRAIN="${TRAIN:-1}"
INFER="${INFER:-1}"
REDO="${REDO:-0}"

OUT_ROOT="output/b300_$ROUND"
LOG_ROOT="$OUT_ROOT/run_logs/$NODE"
STATUS_DIR="$LOG_ROOT/status"
LANE="${LANE:-}"
export LANE
WAIT_FREE="${WAIT_FREE:-0}"
MPS="${MPS:-0}"
# MPS pipe: node-local and short (a UNIX socket path has ~100 characters); kill_all.sh uses it too.
MPS_PIPE="/tmp/b300_mps_$(id -u)"
RUN_LOG="$OUT_ROOT/run_$NODE${LANE:+_$LANE}.out"
PID_FILE="$OUT_ROOT/run_$NODE${LANE:+_$LANE}.pid"
mkdir -p "$LOG_ROOT" "$STATUS_DIR"

TS="${SWEEP_TS:-$(date +%Y%m%d_%H%M%S)}"
export SWEEP_TS="$TS"
MASTER_LOG="$LOG_ROOT/node_$TS.out"

# ---------------------------------------------------------------- job table
# A 6th column names the job's lane: run_135.sh runs the rows without one, LANE=b
# (run_135_b.sh) the rows marked b. JOBS picks from every lane.
JOB_IDS=(); JOB_METHOD=(); JOB_TRAIN=(); JOB_INFER=()
ALL_IDS=(); ALL_METHOD=(); ALL_TRAIN=(); ALL_INFER=()   # the whole table, every lane
while read -r n jid meth tcfg icfg lane _rest; do
    case "$n" in ''|'#'*) continue ;; esac
    [ "$n" = "$NODE" ] || continue
    ALL_IDS+=("$jid"); ALL_METHOD+=("$meth"); ALL_TRAIN+=("$tcfg"); ALL_INFER+=("$icfg")
    [ "${lane:-}" = "$LANE" ] || continue
    JOB_IDS+=("$jid"); JOB_METHOD+=("$meth"); JOB_TRAIN+=("$tcfg"); JOB_INFER+=("$icfg")
done < "$JOB_TABLE"
NAMED=""   # jobs named in JOBS run again even when done
if [ -n "${JOBS:-}" ]; then   # a subset, in the order given
    ids=(); ms=(); trs=(); ifs=()
    for j in $JOBS; do
        found=""; for i in "${!ALL_IDS[@]}"; do [ "${ALL_IDS[$i]}" = "$j" ] && found="$i"; done
        [ -n "$found" ] || { echo "JOBS entry '$j' is not a job of $ROUND (jobs: ${ALL_IDS[*]})."; exit 2; }
        ids+=("${ALL_IDS[$found]}"); ms+=("${ALL_METHOD[$found]}")
        trs+=("${ALL_TRAIN[$found]}"); ifs+=("${ALL_INFER[$found]}")
    done
    JOB_IDS=("${ids[@]}"); JOB_METHOD=("${ms[@]}"); JOB_TRAIN=("${trs[@]}"); JOB_INFER=("${ifs[@]}")
    NAMED=" $JOBS "
fi
NJ=${#JOB_IDS[@]}
METHODS="$(printf '%s\n' "${JOB_METHOD[@]}" | sort -u | tr '\n' ' ')"

method_info() {   # m -> "model_id spec_id method_dir label"
    case "$1" in
        mgnv)    echo "meshgraphnets-v meshgraphnets_variational methods/MeshGraphNets_Variational MGN-V" ;;
        sar)     echo "sar sar methods/SAR SAR" ;;
        ldgn)    echo "ldgn ldgn methods/LDGN LDGN" ;;
        *)       echo "" ;;
    esac
}
method_python() {   # method -> its interpreter (MGNV_PYTHON, SAR_PYTHON, LDGN_PYTHON)
    local v; v="$(echo "$1" | tr '[:lower:]' '[:upper:]')_PYTHON"; echo "${!v:-}"
}

cfg_value() {   # cfg key -> value (first token, comment stripped)
    sed -n "s/^$2[[:space:]]\{1,\}\([^[:space:]%#,]*\).*/\1/p" "$1" | head -1
}

# A row whose configs live in another round's folder (r19 has none: every config is here):
# its checkpoint, scores and status are that round's.
is_foreign() {   # i -> 0 when the job's infer config is not in this round's folder
    case "${JOB_INFER[$1]}" in "$SWEEP_DIR"/*) return 1 ;; esac; return 0
}
cfg_round_dir() {   # i -> the folder of the job's infer config (its round: ../plots.py, field_scores.py)
    dirname "$REPO_ROOT/${JOB_INFER[$1]}"
}
# A run of round 18 still alive on this node holds the cards.
old_round_alive() {   # -> the pid file of a live r18 run, or nothing
    local f pid
    for f in output/b300_r18/run_"$NODE"*.pid; do
        [ -f "$f" ] || continue
        pid="$(tr -dc '0-9' < "$f")"
        [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && { echo "$f (pid $pid)"; return; }
    done
}
OLD_ALIVE="$(old_round_alive)"

producer_of() {   # infer cfg -> the job (any lane) whose training writes its checkpoint, or ""
    local ck k; ck="$(cfg_value "$1" modelpath)"
    for k in "${!ALL_IDS[@]}"; do
        [ "${ALL_TRAIN[$k]}" != "-" ] && [ "$(cfg_value "${ALL_TRAIN[$k]}" modelpath)" = "$ck" ] && { echo "${ALL_IDS[$k]}"; return; }
    done
}
is_fields() {   # jid -> 0 when it scores whole fields (field_scores.py); every job also runs plots.py
    case "$1" in fields_*|post_*|eflow_*|wing_*|hs_*) return 0 ;; esac; return 1
}
# The HI-MGN-V recipe sweep (hs_*, after every paper row) is low priority: a slot starts
# one only while its card runs at most one job (training or inference) of this run.
is_lowpri() {   # jid -> 0 for a low-priority job
    case "$1" in hs_*) return 0 ;; esac; return 1
}
card_busy() {   # gpu -> the number of this round's jobs training or inferring on it now
    local f n=0 j
    for f in "$STATUS_DIR"/*.gpu; do
        [ -f "$f" ] && [ "$(cat "$f" 2>/dev/null)" = "$1" ] || continue
        j="$(basename "$f" .gpu)"
        # An empty state is a job between its claim and its first stage (run_job, run_chain).
        case "$(cat "$STATUS_DIR/$j.state" 2>/dev/null)" in train|infer|"") n=$((n + 1)) ;; esac
    done
    echo "$n"
}
# The Shell QoI rows (shell_*) draw 1024 (hybrid), 256 (det: one per scene) and 64 (SAR /
# LDGN) values per geometry. W2 depends on the sample size, so all four are scored at
# k = 64 against the same n - k reference states (plots.py --k). EllipseFlow / Wing need
# no cap: every method draws 200 / 3000 per simulation (det's one is repeated).
SHELL_QOI_K=64
qoi_k_args() {  # i -> "--k 64" for a Shell QoI row (shell_*), else nothing
    ! is_fields "${JOB_IDS[$1]}" && echo "--k $SHELL_QOI_K"
}
is_post() {     # jid -> 0 for the posterior encoder's fields (lane c)
    case "$1" in post_*) return 0 ;; esac; return 1
}

# need_train / need_infer: i -> 0 (yes) / 1 (no). A finished job is skipped.
score_file() {   # i -> the file whose presence means the job's inference is done
    local jid="${JOB_IDS[$1]}" out
    out="$(cfg_value "${JOB_INFER[$1]}" inference_output_dir)"; out="${out#../../}"
    if is_fields "$jid"; then echo "$out/field_scores.json"
    else echo "$out/spread_metrics.json"; fi
}
# The training a finished run already did is re-used: the checkpoint is there, no
# <checkpoint>.resume says it stopped half-way, and status/<job>.trained exists in this
# round or in the round whose output folder holds the checkpoint (another round's row).
# Only this round's own configs are compared by date: another round's files get a new
# date from every checkout, which says nothing about its runs.
trained_ok() {   # jid checkpoint -> 0 when the checkpoint is jid's finished training
    local rnd
    [ -f "$2" ] && [ ! -f "$2.resume" ] || return 1
    [ "$(cat "$STATUS_DIR/$1.state" 2>/dev/null)" = "train" ] && return 1   # being trained again here
    [ -f "$STATUS_DIR/$1.trained" ] && return 0
    rnd="$(printf '%s' "$2" | sed -n 's#^output/b300_\(r[0-9]*\)/.*#\1#p')"
    [ -n "$rnd" ] && [ "$rnd" != "$ROUND" ] && [ -f "output/b300_$rnd/run_logs/$NODE/status/$1.trained" ]
}
need_train() {
    local i="$1" jid="${JOB_IDS[$1]}" tcfg="${JOB_TRAIN[$1]}" ck
    [ "$TRAIN" = "1" ] && [ "$tcfg" != "-" ] || return 1
    case "$NAMED" in *" $jid "*) return 0 ;; esac
    [ "$REDO" = "1" ] && ! is_foreign "$i" && return 0
    ck="$(cfg_value "$tcfg" modelpath)"; ck="${ck#../../}"
    [ -f "$STATUS_DIR/$jid.trained" ] && ! is_foreign "$i" && [ "$tcfg" -nt "$STATUS_DIR/$jid.trained" ] && return 0
    trained_ok "$jid" "$ck" && return 1
    return 0
}
need_infer() {
    local i="$1" jid="${JOB_IDS[$1]}" icfg="${JOB_INFER[$1]}" out
    [ "$INFER" = "1" ] || return 1
    need_train "$i" && return 0
    case "$NAMED" in *" $jid "*) return 0 ;; esac
    [ "$REDO" = "1" ] && ! is_foreign "$i" && return 0
    out="$(score_file "$i")"
    [ -f "$out" ] && [ ! -f "$STATUS_DIR/$jid.inferfail" ] || return 0
    is_foreign "$i" && return 1
    [ "$icfg" -nt "$out" ] && return 0
    return 1
}

# ======================================================= the background driver
if [ "$PHASE" = "run" ]; then
    exec > >(tee -a "$MASTER_LOG") 2>&1
    echo "$$" > "$PID_FILE"
    trap 'rm -f "$PID_FILE"; mps_stop' EXIT
    GPU_ARR=($GPUS)
    NG=${#GPU_ARR[@]}

    # MPS: the jobs of a card share it as one CUDA context instead of
    # time-slicing (1.54x throughput for 3 jobs on one card, aarl 3090, 2026-10-27).
    # One control daemon of ours for every card, started here and quit at the
    # end (kill_all.sh quits it too); a LANE run only joins a running one. Every
    # card is probed through it first: a client that does not start, hangs
    # (another user's MPS server owns the card) or lands on another card than
    # its index means no MPS for this run, said once, and the jobs time-slice.
    MPS_MINE=0
    mps_ctl() { CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE" timeout 20 nvidia-cuda-mps-control; }
    mps_alive() { [ -S "$MPS_PIPE/control" ] && echo get_server_list | mps_ctl >/dev/null 2>&1; }
    mps_stop() {
        [ "$MPS_MINE" = "1" ] || return 0
        local f pid
        for f in "$OUT_ROOT"/run_"$NODE"_*.pid; do   # a LANE run still uses it
            [ -f "$f" ] && [ "$f" != "$PID_FILE" ] || continue
            pid="$(tr -dc '0-9' < "$f")"
            [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && { echo "  MPS daemon left running for $f"; return 0; }
        done
        echo quit | mps_ctl >/dev/null 2>&1 && echo "  MPS daemon stopped"
        MPS_MINE=0
    }
    mps_probe() {   # card index -> 0 when a client works through the daemon on that card
        local g="$1" want got
        want="$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader 2>/dev/null | tr -d ' ')"
        got="$(CUDA_VISIBLE_DEVICES="$g" MPS_WANT="$want" timeout 180 "${MGNV_PYTHON:-$SAR_PYTHON}" -c "
import os, torch
torch.zeros(1, device='cuda'); torch.cuda.synchronize()
have = 'GPU-' + str(torch.cuda.get_device_properties(0).uuid)
print('ok' if have.lower() == os.environ['MPS_WANT'].lower() else 'the client landed on ' + have)
" 2>&1 | tail -1)"
        [ "$got" = "ok" ] && return 0
        echo "card $g: ${got:-the client failed or hung (180 s) with no output}"; return 1
    }
    if [ "$MPS" = "1" ] && ! command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
        echo "  MPS: nvidia-cuda-mps-control not found, the jobs of a card time-slice"
    elif [ "$MPS" = "1" ]; then
        export CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE" CUDA_MPS_LOG_DIRECTORY="$MPS_PIPE/log"
        mps_why=""
        if mps_alive; then
            echo "  MPS: joining the running daemon ($MPS_PIPE)"
            [ -z "$LANE" ] && MPS_MINE=1
        elif [ -n "$LANE" ]; then
            mps_why="no running daemon to join (a LANE run does not start one)"
        else
            mkdir -p "$CUDA_MPS_LOG_DIRECTORY" && chmod 700 "$MPS_PIPE"
            if env -u CUDA_VISIBLE_DEVICES nvidia-cuda-mps-control -d && sleep 2 && mps_alive; then
                MPS_MINE=1
                echo "  MPS: daemon started ($MPS_PIPE, log $CUDA_MPS_LOG_DIRECTORY)"
            else
                mps_why="the control daemon did not start"
            fi
        fi
        if [ -z "$mps_why" ]; then
            for g in $(printf '%s
' "${GPU_ARR[@]}" | sort -un); do
                mps_why="$(mps_probe "$g")" || break
                mps_why=""
            done
        fi
        if [ -z "$mps_why" ] && [ -z "$(echo get_server_list | mps_ctl 2>/dev/null)" ]; then
            mps_why="the probes ran but no MPS server started"
        fi
        if [ -n "$mps_why" ]; then
            echo "  MPS OFF, the jobs of a card time-slice: $mps_why"
            mps_stop
            unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
        else
            echo "  MPS ON: every card answered through the daemon"
        fi
    fi

    RUN_IDX=()
    for i in "${!JOB_IDS[@]}"; do
        if need_train "$i" || need_infer "$i"; then RUN_IDX+=("$i"); fi
    done
    NR=${#RUN_IDX[@]}
    echo "=================================================================="
    echo " $(date '+%F %T')  B300 $ROUND, node $NODE  (run $TS, host $(hostname))"
    echo " $NR of $NJ jobs to run on GPUs $GPUS; CPU threads per job: torch $OMP_NUM_THREADS, BLAS $OPENBLAS_NUM_THREADS ($(nproc) CPUs)"
    echo "=================================================================="

    # One hierarchy cache per coarsening, shared by the round's trainings (the
    # cache module locks the build). A cache left by an aborted run may hold a
    # half-written variant; start clean. A LANE run starts beside a running
    # one, whose jobs may have it open.
    if [ "$TRAIN" = "1" ] && [ -z "$LANE" ]; then
        for d in "$OUT_ROOT"/mscache/mgnv_*; do
            [ -e "$d" ] || continue
            echo "  removing the leftover hierarchy cache $d"
            rm -rf "${d:?}"
        done
    fi

    first_error() {   # log -> one short line naming what went wrong
        local line
        line="$(grep -aE '(Error|Exception|ERROR|FAILED|Killed|out of memory)' "$1" 2>/dev/null \
                | grep -avE '^\s*(File |raise |  )' | tail -1)"
        [ -n "$line" ] || line="$(grep -av '^\s*$' "$1" 2>/dev/null | tail -1)"
        printf '%s' "$line" | tr -s ' \t' ' ' | cut -c1-100
    }

    run_job() {   # gpu index
        local gpu="$1" i="$2"
        local jid="${JOB_IDS[$i]}" tcfg="${JOB_TRAIN[$i]}" icfg="${JOB_INFER[$i]}"
        local py; py="$(method_python "${JOB_METHOD[$i]}")"
        local st="$STATUS_DIR/$jid" ck log marker out_dir rc do_train=0 do_infer=0
        need_train "$i" && do_train=1
        need_infer "$i" && do_infer=1
        rm -f "$st.state" "$st.err"
        echo "$gpu" > "$st.gpu"   # card_busy: which card the job is on
        if [ "$tcfg" = "-" ]; then   # inference only: the checkpoint is another run's
            ck="$(cfg_value "$icfg" modelpath)"; ck="${ck#../../}"
            local pk pst; pk="$(producer_of "$icfg")"
            if [ -n "$pk" ] && [ "$do_infer" = "1" ]; then   # a row of this table trains it: wait while it does
                local pj="$pk" waited=0
                while ! trained_ok "$pj" "$ck"; do
                    pst="$(cat "$STATUS_DIR/$pj.state" 2>/dev/null)"
                    case "$pst" in queued|train) ;; *) break ;; esac
                    [ -e "$OUT_ROOT/stop_$NODE" ] && break
                    [ "$waited" = "0" ] && echo "  [gpu $gpu] $jid  waits for $pj's checkpoint"
                    echo "wait" > "$st.state"; waited=1
                    sleep 300
                done
                if ! trained_ok "$pj" "$ck"; then
                    echo "fail train no-checkpoint" > "$st.state"
                    echo "$pj did not produce $ck (${pst:-no state})" > "$st.err"
                    echo "  [gpu $gpu] $jid  $pj did not produce $ck"
                    return
                fi
            fi
        else
            ck="$(cfg_value "$tcfg" modelpath)"; ck="${ck#../../}"
        fi

        if [ "$do_train" = "1" ]; then
            rm -f "$st.train_start" "$st.train_end" "$st.trained" "$st.inferfail"
            log="$LOG_ROOT/$jid.train.out"
            marker="$LOG_ROOT/$jid.train.marker"
            : > "$marker"
            echo "train" > "$st.state"
            date +%s > "$st.train_start"
            echo "  [gpu $gpu] $jid  train start  $(date '+%m-%d %H:%M')"
            CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" AI_CAE4ALL_main.py --python "$py" --config "$tcfg" > "$log" 2>&1
            rc=$?
            date +%s > "$st.train_end"
            # A stale checkpoint must never flow into inference after a failed run.
            if [ "$rc" != "0" ] || [ ! -f "$ck" ] || [ ! "$ck" -nt "$marker" ]; then
                [ "$rc" = "0" ] && rc="no-fresh-checkpoint"
                echo "fail train rc=$rc" > "$st.state"
                first_error "$log" > "$st.err"
                echo "  [gpu $gpu] $jid  train FAILED (rc=$rc) -- $log"
                tail -15 "$log" | sed "s/^/      [$jid] /"
                return
            fi
            date +%s > "$st.trained"
            echo "  [gpu $gpu] $jid  train done   $(date '+%m-%d %H:%M')"
        elif [ ! -f "$ck" ]; then
            echo "fail train no-checkpoint" > "$st.state"
            echo "no training here, and $ck does not exist" > "$st.err"
            echo "  [gpu $gpu] $jid  no training here, and $ck does not exist"
            return
        fi

        if [ "$do_infer" = "1" ]; then
            rm -f "$st.inferfail" "$st.infer_end"
            out_dir="$(cfg_value "$icfg" inference_output_dir)"; out_dir="${out_dir#../../}"
            log="$LOG_ROOT/$jid.infer.out"
            marker="$LOG_ROOT/$jid.infer.marker"
            : > "$marker"
            echo "infer" > "$st.state"
            date +%s > "$st.infer_start"
            echo "  [gpu $gpu] $jid  infer start  $(date '+%m-%d %H:%M')  ($ck)"
            local score; score="$(score_file "$i")"
            # An earlier run's draws must not be scored with this one's.
            # Every job's out_dir is its own (make_sweep.py), so its spread_* files go too: a
            # failed inference must not leave the last run's QoI for plots.py / brief.py.
            rm -f "$out_dir"/spread_values.npz "$out_dir"/spread_metrics.json "$out_dir"/spread_w2.json
            is_fields "$jid" && rm -f "$out_dir"/rollout_sample*.h5 "$score" \
                "$out_dir"/qoi_cd.json "$out_dir"/spread_values_native.npz
            if is_post "$jid"; then   # one posterior-encoder field per FE result, plus its QoI split score
                CUDA_VISIBLE_DEVICES="$gpu" "$py" -B methods/MeshGraphNets_Variational/misc/posterior_vs_prior_groups.py \
                    --config "$icfg" --gpu 0 --out "$out_dir" --tag "$jid" --save-fields "$out_dir" > "$log" 2>&1
            else
                CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" AI_CAE4ALL_main.py --python "$py" --config "$icfg" > "$log" 2>&1
            fi
            rc=$?
            if is_fields "$jid" && [ "$rc" = "0" ]; then
                # Whole fields -> precision / coverage, realism ratio and field W2
                # (field_scores.json); field_scores.py prints, never exits 1.
                # A post_* job's fields are one per FE result, made from it: --paired.
                log="$LOG_ROOT/$jid.fields.out"
                CUDA_VISIBLE_DEVICES="$gpu" "$py" -B "$(cfg_round_dir "$i")/../field_scores.py" "$(cfg_round_dir "$i")" "$jid" \
                    $(is_post "$jid" && echo --paired) > "$log" 2>&1
                rc=$?
                case "$jid" in   # EllipseFlow QoI = C_D from the same fields (replaces spread_values.npz; plots.py scores it)
                    eflow_*|hs_eflow_*)
                        if [ "$rc" = "0" ]; then
                            "$py" -B "$(cfg_round_dir "$i")/../qoi_cd.py" "$(cfg_round_dir "$i")" "$jid" \
                                > "$LOG_ROOT/$jid.qoi_cd.out" 2>&1 || { rc="qoi_cd"; log="$LOG_ROOT/$jid.qoi_cd.out"; }
                        fi ;;
                esac
                # The rollout files stay (KEEP_ROLLOUTS=1, default) so the fields can be scored
                # again; KEEP_ROLLOUTS=0 deletes them once scored (GBs).
                [ "$KEEP_ROLLOUTS" = "1" ] || case "$jid" in
                    eflow_*|hs_eflow_*) [ "$rc" = "0" ] && [ -f "$score" ] && [ "$score" -nt "$marker" ] \
                        && rm -f "$out_dir"/rollout_sample*.h5 ;;   # kept when C_D failed, to rerun qoi_cd.py
                    *) [ -f "$score" ] && [ "$score" -nt "$marker" ] && rm -f "$out_dir"/rollout_sample*.h5 ;;
                esac
            fi
            date +%s > "$st.infer_end"
            if [ "$rc" != "0" ] || [ ! -f "$score" ] || [ ! "$score" -nt "$marker" ]; then
                [ "$rc" = "0" ] && rc="no-fresh-scores"
                echo "infer rc=$rc" > "$st.inferfail"
                first_error "$log" > "$st.err"
                echo "  [gpu $gpu] $jid  infer FAILED (rc=$rc) -- $log"
                tail -8 "$log" | sed "s/^/      [$jid] /"
            else
                echo "  [gpu $gpu] $jid  infer done   $(date '+%m-%d %H:%M')"
            fi
        fi
        if ! is_post "$jid" && [ ! -f "$st.inferfail" ]; then
            # Loss curves, QoI W2 against the reference states (spread_w2.json, with its
            # noise floor), per-geometry histograms, in the run dir, with the job's own
            # round's plots setup (its jobs.txt names the job).
            CUDA_VISIBLE_DEVICES="$gpu" "$py" -B "$(cfg_round_dir "$i")/../plots.py" "$(cfg_round_dir "$i")" "$jid" \
                $(qoi_k_args "$i") > "$LOG_ROOT/$jid.plots.out" 2>&1 \
                || echo "  [gpu $gpu] $jid  plots failed, the job still counts -- $LOG_ROOT/$jid.plots.out"
        fi
        echo "done" > "$st.state"
    }

    # A Shell job's inference rows run right after it in the same slot, so every training
    # is scored as soon as it ends (not at the end of the queue, behind the hs_* rows):
    # fields_<jid> for every shell_* row, and for shell_hybrid_* also noprior_<jid>,
    # fields_noprior_<jid> and post_<jid>. A row another slot already claimed is skipped.
    run_chain() {   # gpu index
        run_job "$1" "$2"
        local jid="${JOB_IDS[$2]}" c k
        case "$jid" in shell_*) ;; *) return ;; esac
        for c in "fields_$jid" "noprior_$jid" "fields_noprior_$jid" "post_$jid"; do
            for k in "${!RUN_IDX[@]}"; do
                [ "${JOB_IDS[${RUN_IDX[$k]}]}" = "$c" ] || continue
                if mkdir "$QUEUE_DIR/claim_$k" 2>/dev/null; then
                    # card_busy counts the card's next job from here (empty state), so a
                    # low-priority slot cannot slip in between two jobs of the chain.
                    rm -f "$STATUS_DIR/$c.state"; echo "$1" > "$STATUS_DIR/$c.gpu"
                    run_job "$1" "${RUN_IDX[$k]}"
                fi
                break
            done
        done
    }

    # ---------------------------------------------------------------- 4. jobs
    QUEUE_DIR="$LOG_ROOT/queue_$TS"
    mkdir -p "$QUEUE_DIR"
    echo "---- 4. jobs: $NR over $NG GPU slot(s) -------------------------------"
    echo "  stdout: $LOG_ROOT/<job>.<train|infer|fields|qoi_cd|plots>.out   status: $STATUS_DIR/"
    for i in "${!JOB_IDS[@]}"; do
        case " ${RUN_IDX[*]} " in
            *" $i "*) echo "queued" > "$STATUS_DIR/${JOB_IDS[$i]}.state" ;;
            *) echo "  ${JOB_IDS[$i]}  already done, skipped (REDO=1 or JOBS=${JOB_IDS[$i]} runs it again)" ;;
        esac
    done
    # Run hours (brief.py) count from the round's first training run.
    if [ "$TRAIN" = "1" ] && [ -z "$LANE" ]; then
        { [ ! -f "$STATUS_DIR/_start" ] || [ "$REDO" = "1" ]; } && date +%s > "$STATUS_DIR/_start"
        rm -f "$STATUS_DIR/_end"
    fi
    # WAIT_FREE: a slot's card is free when the other run has no job left to
    # start (it never takes the card back) and nothing outside this run has the
    # card in its CUDA_VISIBLE_DEVICES (a training, an inference, a plots.py, a
    # diagnose.sh), three times in a row a minute apart (a finished job's plots
    # run after its inference, a few seconds later).
    other_lane_alive() {
        local f pid
        for f in "$OUT_ROOT"/run_"$NODE"*.pid; do
            [ -f "$f" ] && [ "$f" != "$PID_FILE" ] || continue
            pid="$(tr -dc '0-9' < "$f")"
            [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && return 0
        done
        return 1
    }
    others_pending() {   # -> a job outside this run that is still to start, or nothing
        local j s
        for j in "${ALL_IDS[@]}"; do
            case " ${JOB_IDS[*]} " in *" $j "*) continue ;; esac
            s="$(cat "$STATUS_DIR/$j.state" 2>/dev/null)"
            case "$s" in queued|wait) echo "$j"; return ;; esac
        done
    }
    card_pid() {   # gpu -> a process outside this run with it in CUDA_VISIBLE_DEVICES, or nothing
        local f
        for f in $(grep -lzx "CUDA_VISIBLE_DEVICES=$1" /proc/[0-9]*/environ 2>/dev/null); do
            grep -qzx "LANE=$LANE" "$f" 2>/dev/null && continue   # this run's own
            f="${f#/proc/}"; echo "${f%%/*}"; return
        done
    }
    wait_free() {   # gpu -> 0 once the card is free, 1 when the queue was stopped
        local g="$1" ok=0 why last="" j p
        while :; do
            [ -e "$OUT_ROOT/stop_$NODE" ] && return 1
            why=""
            if other_lane_alive; then
                j="$(others_pending)"
                [ -n "$j" ] && why="the other run still has $j to start"
            fi
            if [ -z "$why" ]; then
                p="$(card_pid "$g")"
                [ -n "$p" ] && why="$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | cut -c1-70) (pid $p) is on it"
            fi
            if [ -n "$why" ]; then
                ok=0
                [ "$why" != "$last" ] && echo "  [gpu $g] waits: $why  $(date '+%m-%d %H:%M')"
                last="$why"
            else
                ok=$((ok + 1))
                [ "$ok" -ge 3 ] && break
            fi
            sleep 60
        done
        echo "  [gpu $g] free  $(date '+%m-%d %H:%M')"
        return 0
    }

    # The first round is dealt before any card starts (slot s takes job s), so
    # a job that fails in seconds cannot let its card steal the next card's job.
    # After that a slot takes the next job nobody has claimed, unless
    # output/b300_r19/stop_<node> exists (touch it to end the queue early).
    # WAIT_FREE deals nothing up front: a slot claims once its card is free.
    if [ "$WAIT_FREE" != "1" ]; then
        for ((s = 0; s < NG && s < NR; s++)); do   # a low-priority job is never dealt up front
            is_lowpri "${JOB_IDS[${RUN_IDX[$s]}]}" || mkdir "$QUEUE_DIR/claim_$s"
        done
    else
        echo "  WAIT_FREE: each slot waits for its card (the other run's queue empty, its card unused)"
    fi
    pids=""
    for ((s = 0; s < NG; s++)); do
        gpu="${GPU_ARR[$s]}"
        (
            if [ "$WAIT_FREE" = "1" ]; then
                wait_free "$gpu" || exit 0
            elif [ "$s" -lt "$NR" ] && ! is_lowpri "${JOB_IDS[${RUN_IDX[$s]}]}"; then
                run_chain "$gpu" "${RUN_IDX[$s]}"
            fi
            for k in "${!RUN_IDX[@]}"; do
                [ -e "$OUT_ROOT/stop_$NODE" ] && break   # no new jobs; running ones finish
                if is_lowpri "${JOB_IDS[${RUN_IDX[$k]}]}"; then
                    # Wait until this card runs <= 1 job (or another slot took this one).
                    while [ "$(card_busy "$gpu")" -gt 1 ]; do
                        [ -e "$OUT_ROOT/stop_$NODE" ] && break 2
                        [ -d "$QUEUE_DIR/claim_$k" ] && continue 2
                        sleep 60
                    done
                fi
                mkdir "$QUEUE_DIR/claim_$k" 2>/dev/null || continue
                run_chain "$gpu" "${RUN_IDX[$k]}"
            done
        ) &
        pids="$pids $!"
        sleep 2   # stagger the starts: 7 interpreters importing torch at once
    done
    for pid in $pids; do wait "$pid"; done
    # The round's run hours end with the last of its runs.
    [ "$TRAIN" = "1" ] && ! other_lane_alive && date +%s > "$STATUS_DIR/_end"

    # ------------------------------------------------------------- 5. summary
    rc=0
    echo "=================================================================="
    echo " summary, $ROUND node $NODE"
    echo "=================================================================="
    for jid in "${JOB_IDS[@]}"; do
        state="$(cat "$STATUS_DIR/$jid.state" 2>/dev/null || echo 'did not run')"
        extra=""
        [ -f "$STATUS_DIR/$jid.inferfail" ] && extra="  failed inference: $(tr '\n' ' ' < "$STATUS_DIR/$jid.inferfail")"
        printf '  %-40s %s%s\n' "$jid" "$state" "$extra"
        { [ "$state" = "done" ] && [ -z "$extra" ]; } || rc=1
    done
    echo "Finished with rc=$rc   $(date '+%F %T')"
    echo
    "$PYTHON" -B "$SCRIPT_DIR/brief.py" "$NODE"
    exit "$rc"
fi

# ============================================= the command: checks, then detach
if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "$ROUND is already running on node $NODE here (pid $(cat "$PID_FILE")): tail -f $RUN_LOG"
    echo "If it is not, delete $PID_FILE and start again."
    exit 2
fi
ABORT_FILE="$STATUS_DIR/_abort${LANE:+_$LANE}"   # a second run's abort leaves the first's block alone
rm -f "$ABORT_FILE"
exec > >(tee -a "$MASTER_LOG") 2>&1
if [ -e "$OUT_ROOT/stop_$NODE" ] && [ -z "$LANE" ]; then
    echo "removing $OUT_ROOT/stop_$NODE left by an earlier run (it would stop the queue from taking a further job)"
    rm -f "$OUT_ROOT/stop_$NODE"
fi

die() {
    echo
    echo "ABORT: $*"
    echo "Nothing was trained. Full log: $MASTER_LOG"
    printf '%s\n' "$*" | head -1 | cut -c1-80 > "$ABORT_FILE"
    echo "==== TYPE THIS BACK ===="
    echo "$TAG $NODE ABORT${LANE:+ lane $LANE} $(cat "$ABORT_FILE")"
    echo "==== END ===="
    exit 1
}

echo "=================================================================="
echo " B300 $ROUND, node $NODE, checks   ($TS, host $(hostname))"
echo "=================================================================="
[ "$NJ" -ge 1 ] || die "jobs.txt has no job for node $NODE."
# ---------------------------------------------------------------- 0. guard
if [ -n "$OLD_ALIVE" ]; then
    die "a round 18 run is still alive ($OLD_ALIVE): stop it first (r18/kill_all.sh), then start r19."
fi

# ------------------------------------------------------------ 1. environment
echo "---- 1. environment ----------------------------------------------"
echo "  [$(date +%T)] launcher python '$PYTHON': import ai_cae4all"
"$PYTHON" -c "import ai_cae4all" 2>/dev/null \
    || die "launcher python '$PYTHON' cannot import ai_cae4all. Set PYTHON=/path/to/python."

PROBE_TIMEOUT="${PROBE_TIMEOUT:-900}"
HAS_FIELDS=0
for jid in "${JOB_IDS[@]}"; do is_fields "$jid" && HAS_FIELDS=1; done
NGPU_SEEN=""
for m in $METHODS; do
    read -r model_id spec_id method_dir label <<< "$(method_info "$m")"
    [ -n "$model_id" ] || die "jobs.txt names an unknown method '$m' (this sweep runs mgnv, sar and ldgn)."
    var="$(echo "$m" | tr '[:lower:]' '[:upper:]')_PYTHON"
    py="${!var:-}"
    if [ -z "$py" ] && { [ "$m" = "sar" ] || [ "$m" = "ldgn" ]; }; then
        # SAR / LDGN need what MGN-V needs (torch, torch_geometric, h5py): its interpreter
        # unless ai_cae4all.local.toml names one of their own.
        py="${MGNV_PYTHON:-}"
        [ -n "$py" ] || py="$("$PYTHON" -c "
from pathlib import Path
from ai_cae4all.settings import LocalSettings
s = LocalSettings.load(Path('.'))
print(s.model_pythons.get('$m') or s.resolve_python('meshgraphnets-v', 'meshgraphnets_variational'))
")" || die "could not resolve the $label interpreter (ai_cae4all.local.toml); set $var."
    fi
    if [ -z "$py" ]; then
        py="$("$PYTHON" -c "
from pathlib import Path
from ai_cae4all.settings import LocalSettings
print(LocalSettings.load(Path('.')).resolve_python('$model_id', '$spec_id'))
")" || die "could not resolve the $label interpreter (ai_cae4all.local.toml); set $var."
    fi
    [ -x "$py" ] || command -v "$py" >/dev/null 2>&1 || die "$label interpreter '$py' does not exist."
    printf -v "$var" '%s' "$py"
    export "$var"

    echo "  [$(date +%T)] probe $label '$py' (gives up after ${PROBE_TIMEOUT}s):"
    out="$(env -u CUDA_VISIBLE_DEVICES PROBE_METHOD="$m" PROBE_FIELDS="$HAS_FIELDS" timeout -k 30 "$PROBE_TIMEOUT" "$py" -c "
import os, sys, time
m = os.environ['PROBE_METHOD']
t0 = time.time()
def step(what):
    print(f'      [{time.time() - t0:6.1f}s] {what}', file=sys.stderr, flush=True)
step('import torch')
import torch
step('import torch_geometric, h5py')
import torch_geometric, h5py
from torch_geometric.utils import scatter
extra = f'torch_geometric {torch_geometric.__version__}'
if os.environ.get('PROBE_FIELDS') == '1':   # field_scores.py: Hungarian pairing, the figure
    step('import scipy, matplotlib (field_scores.py)')
    import scipy.optimize, matplotlib
step('CUDA init: count the GPUs')
n = torch.cuda.device_count() if torch.cuda.is_available() else 0
info = f'torch {torch.__version__} (CUDA {torch.version.cuda}), {extra}'
if n:
    major, minor = torch.cuda.get_device_capability(0)
    step(f'{n} x {torch.cuda.get_device_name(0)} (sm_{major}{minor}); kernels for: {\" \".join(torch.cuda.get_arch_list())}')
    step('bf16 matmul on GPU 0')
    x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16)
    (x @ x).float().sum().item()
    step('scatter on GPU 0')
    idx = torch.tensor([0, 0, 1, 1], device='cuda')
    scatter(torch.ones(4, 2, device='cuda'), idx, dim=0, reduce='sum').sum().item()
    info += f' | {torch.cuda.get_device_name(0)} sm_{major}{minor}, kernels run'
step('done')
print(n)
print(info)
")" && rc=0 || rc=$?
    case "$rc" in
        0) ;;
        124|137) die "the $label probe hung past ${PROBE_TIMEOUT}s in the last step printed above (slow filesystem: PROBE_TIMEOUT=1800; CUDA init: driver / nvidia-fabricmanager; bf16 matmul without sm_100 kernels: install a CUDA 12.8+ torch)." ;;
        *) die "$label interpreter '$py' cannot import its modules or run a CUDA kernel (traceback above)." ;;
    esac
    n="$(printf '%s\n' "$out" | sed -n 1p)"
    [ "${n:-0}" -ge 1 ] 2>/dev/null || die "$label interpreter '$py' sees no CUDA device."
    NGPU_SEEN="$n"
    printf '  %-15s : %s\n' "$label" "$py"
    echo "                    $(printf '%s\n' "$out" | sed -n 2p)"
    # Round 19's keys: train_ratio (100 % training data), infer_one_scene_per_group (one
    # ensemble per held-out simulation), and SAR / LDGN's upstream graph options. An older
    # checkout ignores unknown keys natively and would train on 80 % / sample every state.
    grep -q "def split_ratios" "$method_dir/general_modules/grouped_split.py" \
        || die "this checkout's $method_dir has no train_ratio (round 19). Pull first."
    if [ "$m" = "sar" ] || [ "$m" = "ldgn" ]; then
        grep -q "split_group_attr" "$method_dir/general_modules/mesh_dataset.py" \
            || die "this checkout's $method_dir has no split_group_attr: the train/test split would leak geometries. Pull first."
        { grep -q "infer_one_scene_per_group" "$method_dir/inference_profiles/sampler.py" \
            && grep -q "def _knn_edges" "$method_dir/general_modules/mesh_dataset.py"; } \
            || die "this checkout's $method_dir has no infer_one_scene_per_group / knn_edges (round 19). Pull first."
        if [ "$m" = "ldgn" ]; then
            grep -q "edge_cond_free_stream" "$method_dir/general_modules/mesh_dataset.py" \
                || die "this checkout's $method_dir has no Dirichlet mask / edge_cond_free_stream (round 19). Pull first."
        fi
        continue
    fi
    grep -q "infer_one_scene_per_group" "$method_dir/inference_profiles/rollout.py" \
        || die "this checkout's $method_dir has no infer_one_scene_per_group (round 19). Pull first."
    # Without it the noprior jobs would sample the trained prior again (unknown key ignored natively).
    grep -q "inference_sampler" "$method_dir/inference_profiles/rollout.py" \
        || die "this checkout's $method_dir has no inference_sampler (round 17's key). Pull first."
    grep -q "split_group_attr" "$method_dir/general_modules/mesh_dataset.py" \
        || die "this checkout's $method_dir has no split_group_attr: the train/test split would leak geometries. Pull first."
    { grep -q "prior_fm_time_power" "$method_dir/model/conditional_prior.py" \
        && grep -q "mmd_cond_width" "$method_dir/model/MeshGraphNets.py"; } \
        || die "this checkout's $method_dir has no prior_fm_time_power / mmd_cond_width (round 13's keys). Pull first."
    # Without it the three prior_trunk settings would train the default trunk and say nothing.
    { grep -q "prior_trunk" "$method_dir/model/conditional_prior.py" \
        && grep -q "geometry_features" "$method_dir/model/MeshGraphNets.py"; } \
        || die "this checkout's $method_dir has no prior_trunk (round 14's key). Pull first."
    # Without it the noise settings would train an ordinary VAE (unknown key ignored natively)
    # and multi-GPU noise runs would fail in DDP (K forwards, one backward).
    { grep -q "noise_draws" "$method_dir/training_profiles/training_loop.py" \
        && grep -q "noise_mode" "$method_dir/training_profiles/distributed_training.py"; } \
        || die "this checkout's $method_dir has no stochastic_mode noise (round 14's key). Pull first."
    # Without noise_loss the two energy-score jobs would train round 14's CRPS noise again
    # (unknown key ignored natively); without eval_group_attr the scores and the diagnosis
    # would be grouped by split_group, which is not on the held-out file.
    { grep -q "noise_loss" "$method_dir/training_profiles/training_loop.py" \
        && grep -q "eval_group_attr" "$method_dir/inference_profiles/rollout.py"; } \
        || die "this checkout's $method_dir has no noise_loss / eval_group_attr (round 15's keys). Pull first."
    grep -q "eval_group_attr" "$SCRIPT_DIR/../plots.py" \
        || die "this checkout's hyperparameter_sweep/plots.py does not read eval_group_attr (round 15's key). Pull first."
done
MGNV_PYTHON="${MGNV_PYTHON:-}"
SAR_PYTHON="${SAR_PYTHON:-}"
LDGN_PYTHON="${LDGN_PYTHON:-}"

[ -n "$GPUS" ] || GPUS="$(seq -s ' ' 0 $(( NGPU_SEEN - 1 )))"
for g in $GPUS; do
    case "$g" in ''|*[!0-9]*) die "GPUS entry '$g' is not a GPU index." ;; esac
    [ "$g" -lt "$NGPU_SEEN" ] || die "GPU $g does not exist: this machine has $NGPU_SEEN GPU(s)."
done
export GPUS
echo "  commit          : $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "  GPUs            : $GPUS  ($NGPU_SEEN on this machine)"
echo "  jobs            : $NJ in $ROUND"
if command -v nvidia-smi >/dev/null 2>&1; then
    timeout -k 5 60 nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
        --format=csv,noheader | sed 's/^/      /' || echo "      (nvidia-smi did not answer; skipped)"
fi

# -------------------------------------------------------------------- 2. data
echo "---- 2. data -----------------------------------------------------"
CFG_LIST="$LOG_ROOT/configs_$TS.txt"
HELDOUT_LIST="$LOG_ROOT/heldout_$TS.txt"
TRAINSET_LIST="$LOG_ROOT/trainset_$TS.txt"
: > "$CFG_LIST"
INFER_ONLY=""   # infer configs of '-' jobs whose checkpoint must exist now
for i in "${!JOB_IDS[@]}"; do
    # A checkpoint trained by this table's own job is checked when it is written.
    [ "${JOB_TRAIN[$i]}" = "-" ] && [ -z "$(producer_of "${JOB_INFER[$i]}")" ] && INFER_ONLY="$INFER_ONLY ${JOB_INFER[$i]}"
    need_train "$i" && echo "${JOB_METHOD[$i]} ${JOB_TRAIN[$i]}" >> "$CFG_LIST"
    need_infer "$i" && echo "${JOB_METHOD[$i]} ${JOB_INFER[$i]}" >> "$CFG_LIST"
done
"$PYTHON" - "$CFG_LIST" "$HELDOUT_LIST" "$TRAINSET_LIST" $INFER_ONLY <<'PY' || die "missing configs, dataset files or checkpoints (listed above)."
import sys
from pathlib import Path
from ai_cae4all.config_parser import parse_config

DIRS = {"mgnv": "methods/MeshGraphNets_Variational", "sar": "methods/SAR", "ldgn": "methods/LDGN"}
missing_cfg, needed, heldout, trainsets = [], {}, set(), set()
for line in Path(sys.argv[1]).read_text().splitlines():
    m, cfg = line.split(None, 1)
    cfg = Path(cfg)
    if not cfg.is_file():
        missing_cfg.append(cfg)
        continue
    values = parse_config(cfg).values
    for key in ("dataset_dir", "infer_dataset", "eval_dataset"):
        v = values.get(key)
        if v:
            # Every path is spelled from the method dir (../../dataset/...).
            p = str((Path(DIRS[m]) / str(v)).resolve())
            needed.setdefault(p, cfg.name)
            if key != "dataset_dir" and values.get("mode") == "inference":
                heldout.add(p)
            if key == "dataset_dir" and values.get("mode") != "inference":
                # One line per (file, the attribute its split groups by).
                trainsets.add((p, str(values.get("split_group_attr") or "-")))

def exists_exact(p):
    p = Path(p)   # Linux opens only the case written in the config
    return p.is_file() and p.name in {c.name for c in p.parent.iterdir()}

missing = [(v, c) for v, c in sorted(needed.items()) if not exists_exact(v)]
missing_ck = []
for cfg in map(Path, sys.argv[4:]):
    if cfg.is_file():
        ck = (Path(DIRS["mgnv"]) / str(parse_config(cfg).values.get("modelpath"))).resolve()
        if not exists_exact(ck):
            missing_ck.append((ck, cfg.name))
for cfg in missing_cfg:
    print(f"  MISSING CONFIG  {cfg}")
for v, c in missing:
    print(f"  MISSING DATA    {v}   (first named by {c})")
for v, c in missing_ck:
    print(f"  MISSING CHECKPOINT  {v}   (inference-only job {c}; copy it from the round that trained it)")
if not missing_cfg and not missing and not missing_ck:
    print(f"  {len(needed)} dataset files present" + (f", {len(sys.argv) - 4} earlier checkpoints present" if len(sys.argv) > 4 else ""))
Path(sys.argv[2]).write_text("".join(f"{p}\n" for p in sorted(heldout)))
Path(sys.argv[3]).write_text("".join(f"{p}\t{a}\n" for p, a in sorted(trainsets)))
sys.exit(1 if (missing_cfg or missing or missing_ck) else 0)
PY
# Each file by name: the sample count it must have (the ex3 files of rounds 8-14 carry the
# same names with fewer geometries).
if [ -s "$TRAINSET_LIST" ]; then
    "$MGNV_PYTHON" - "$TRAINSET_LIST" <<'PY' || die "a training file is not the right one (above): copy it again to dataset/probabilistic/ (ex3_shell_buckling.h5 10.1 GB, ex4_ellipseflow.h5 5.0 GB, ex5_wing.h5 48 GB)."
import os
import sys
import h5py
WANT = {"ex3_shell_buckling.h5": dict(num_samples=13440, n_shapes_packed=210),
        "ex4_ellipseflow.h5": dict(num_samples=57010),
        "ex5_wing.h5": dict(num_samples=250000)}
bad = False
for line in open(sys.argv[1]).read().splitlines():
    p, attr = line.split("\t")
    want = WANT.get(os.path.basename(p))
    if want is None:
        print(f"  training {p}: not one of this round's files  WRONG FILE")
        bad = True
        continue
    with h5py.File(p, "r") as f:
        a = {k: f.attrs.get(k) for k in want}
        first = next(iter(f["data"]))
        has = attr in f["data"][first]["metadata"].attrs
    ok = all(a[k] == v for k, v in want.items()) and has
    print(f"  training {p}: " + ", ".join(f"{k} {a[k]}" for k in want)
          + f", {attr} on sample {first}: {'yes' if has else 'NO'}  {'ok' if ok else 'WRONG FILE'}")
    if not ok and "ex3" in p:
        print("    the file of rounds 8-14 has 150 geometries (num_samples 9600) and no split_group; this "
              "round trains on 210 and splits by split_group.")
    bad |= not ok
sys.exit(1 if bad else 0)
PY
fi
if [ -s "$HELDOUT_LIST" ]; then
    "$MGNV_PYTHON" - "$HELDOUT_LIST" <<'PY' || die "a held-out file is not the right one (above): copy it again to dataset/probabilistic/ (ex3_shell_buckling_infer.h5 2.9 GB, ex4_ellipseflow_infer.h5 1.6 GB, ex5_wing_infer.h5 7.7 GB)."
import os
import sys
import h5py
WANT = {"ex3_shell_buckling_infer.h5": dict(draws_per_shape=256, num_samples=4096, n_shapes_packed=16),
        "ex4_ellipseflow_infer.h5": dict(num_samples=20402),
        "ex5_wing_infer.h5": dict(num_samples=40000)}
bad = False
for p in open(sys.argv[1]).read().split():
    want = WANT.get(os.path.basename(p))
    if want is None:
        print(f"  held-out {p}: not one of this round's files  WRONG FILE")
        bad = True
        continue
    with h5py.File(p, "r") as f:
        a = {k: f.attrs.get(k) for k in want}
    ok = all(a[k] == v for k, v in want.items())
    print(f"  held-out {p}: " + ", ".join(f"{k} {a[k]}" for k in want) + f"  {'ok' if ok else 'WRONG FILE'}")
    if not ok and "ex3" in p:
        print("    the file of rounds 8-14 has 8 geometries (num_samples 2048); this round scores 16 "
              "(shape_idx 150-157 and 200-207), 1024 draws against 256 FE results per geometry.")
    bad |= not ok
sys.exit(1 if bad else 0)
PY
fi
# ----------------------------------------------------------------- 3. --check
if [ "$PREFLIGHT" = "1" ] && [ -s "$CFG_LIST" ]; then
    echo "---- 3. launcher preflight (--check), $(wc -l < "$CFG_LIST") configs ----------"
    CHECK_DIR="$LOG_ROOT/check_$TS"
    mkdir -p "$CHECK_DIR"
    check_one() {   # "method cfg" -> "OK cfg" | "FAILED cfg"
        local cfg="${1#* }" m="${1%% *}" extra="" log py="$MGNV_PYTHON"
        case "$m" in sar) py="$SAR_PYTHON" ;; ldgn) py="$LDGN_PYTHON" ;; esac
        case "$(basename "$cfg")" in
            # The checkpoint does not exist until training ends; the real
            # launch re-runs the full preflight, path layer included.
            config_infer_*) [ "$TRAIN" = "1" ] && extra="--skip-filesystem-check" ;;
        esac
        case " $INFER_ONLY " in *" $cfg "*) extra="" ;; esac   # its checkpoint exists already
        log="$CHECK_DIR/$(basename "$cfg" .txt).log"
        if "$PYTHON" AI_CAE4ALL_main.py --config "$cfg" --python "$py" --check $extra > "$log" 2>&1; then
            echo "OK $cfg"
        else
            echo "FAILED $cfg"
        fi
    }
    export -f check_one
    export PYTHON TRAIN CHECK_DIR INFER_ONLY MGNV_PYTHON SAR_PYTHON LDGN_PYTHON
    tr '\n' '\0' < "$CFG_LIST" | xargs -0 -P 8 -I{} bash -c 'check_one "$1"' _ {} > "$CHECK_DIR/_results.txt"
    n_ok="$(grep -c '^OK ' "$CHECK_DIR/_results.txt")"
    echo "  $n_ok OK of $(wc -l < "$CFG_LIST")   (logs: $CHECK_DIR/)"
    bad="$(grep '^FAILED ' "$CHECK_DIR/_results.txt" | cut -d' ' -f2-)"
    if [ -n "$bad" ]; then
        for cfg in $bad; do
            echo "  FAILED $cfg"
            sed -n '/ERRORS/,$p' "$CHECK_DIR/$(basename "$cfg" .txt).log" | head -6 | sed 's/^/      /'
        done
        first="$(printf '%s\n' $bad | head -1)"
        err="$(grep -m1 -oE '\[[A-Z]+-[A-Z0-9-]+\].*' "$CHECK_DIR/$(basename "$first" .txt).log" | cut -c1-60)"
        die "preflight failed ($(printf '%s\n' $bad | wc -l | tr -d ' ')): $(basename "$first" .txt | sed 's/^config_//') $err"
    fi
fi
echo "  [$(date +%T)] $ROUND node $NODE checks passed"
if [ ! -s "$CFG_LIST" ]; then
    echo "  every job of $ROUND is done already (REDO=1 or JOBS=... runs one again)"
    "$PYTHON" -B "$SCRIPT_DIR/brief.py" "$NODE"
    exit 0
fi

if [ -z "${DETACH:-}" ]; then
    if [ -t 1 ] || [ -t 0 ]; then DETACH=1; else DETACH=0; fi
fi
if [ "$DETACH" = "1" ]; then
    SETSID=""
    command -v setsid >/dev/null 2>&1 && SETSID="setsid"
    SWEEP_PHASE=run nohup $SETSID bash "$SCRIPT" "$NODE" >> "$RUN_LOG" 2>&1 < /dev/null &
    echo
    echo "Checks passed. The jobs now run in the background; this terminal can close."
    echo "  progress : tail -f $RUN_LOG"
    echo "  result   : python $SWEEP_DIR/brief.py $NODE   (also the end of $RUN_LOG)"
    exit 0
fi
SWEEP_PHASE=run exec bash "$SCRIPT" "$NODE" >> "$RUN_LOG" 2>&1
