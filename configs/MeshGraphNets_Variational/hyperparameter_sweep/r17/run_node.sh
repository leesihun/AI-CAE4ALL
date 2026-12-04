#!/usr/bin/env bash
# B300 round 17 (r16 hybrid_e120 prior ablation, HI-MGN deterministic x3 + ensemble, SDFFlow
# fullres DeepJEB 256 vs 1024 tokens x3) on node 135's cards as one queue.
# Do not call this file directly; run, from the repo root or anywhere:
#
#   bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/run_135.sh
#
# jobs.txt is the job table (node, job, method, train config, infer
# config), written by make_sweep.py; README.md says what each job is
# for. Job k starts on the k-th slot (GPUS lists a card twice for two slots);
# each slot that frees up takes the next line. A train config of '-' is an
# inference-only job: it samples the checkpoint its infer config names. When a
# training job of the same table writes that checkpoint, it waits for it.
#
# No nohup: the checks (stages 1-3) run in the terminal, and when they pass the
# jobs go to the background on their own, so the terminal can close.
#   progress:  tail -f output/b300_r17/run_135.out
#   result:    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/brief.py
# The run log ends with the block between "==== TYPE THIS BACK ====" and
# "==== END ====" (brief.py); brief.py prints the same block at any time.
#
# ORDER OF WORK
#   1. environment  launcher python imports ai_cae4all; the MGN-V interpreter
#                   imports torch / torch_geometric / h5py and runs a bf16
#                   matmul and a scatter on GPU 0; the checkout has split_group_attr,
#                   the keys of rounds 13-15 and inference_sampler. The SDFFlow
#                   interpreter imports torch / h5py / trimesh / skimage and runs a
#                   bf16 matmul; the checkout has scripts/gen_metrics.py and fm_latent_draws.
#   2. data         every dataset a config names exists (exact case), and so
#                   does the checkpoint of every inference-only job; the
#                   training file is the augmented one (210 geometries, 13440
#                   samples, split_group on every sample) and the held-out file
#                   the 16-geometry one (draws_per_shape 256, 4096 scenes),
#                   never the files of rounds 8-14 under the same names; the
#                   SDFFlow files are the fullres DeepJEB pair (1713 + 424 shapes).
#   3. --check      the launcher's full preflight on every config of the round,
#                   8 at a time (inference configs without the path layer while
#                   their checkpoint does not exist yet).
#   Any failure in 1-3 aborts before a GPU-hour is spent, says why, and
#   prints a one-line block to type back.
#   4. jobs         per job: train (none for a '-' job), then its inference (4 draws
#                   per held-out scene = 1024 per geometry -> spread_metrics.json,
#                   one histogram per geometry), then ../plots.py (loss curves and
#                   W2 against the 256 FE results; never fails the job); a
#                   himgn_det or fields_himgn_det job then runs ensemble.py (a no-op
#                   until all three seeds are in; fields_himgn_det keeps its rollout
#                   files for it, and ensemble.py deletes them once pooled). A post_* job
#                   (lane c) runs misc/posterior_vs_prior_groups.py --save-fields instead of
#                   the inference (the posterior encoder's field of every FE result), then
#                   field_scores.py --paired, and deletes the files. An sdfflow job: train, sample 424 shapes, score
#                   them with methods/SDFFlow/scripts/gen_metrics.py, then
#                   config_evaluate_<job> (VAE reconstruction of the test split).
#   5. summary      ok / the failed stage per job, ensemble.py, ../plots.py over
#                   the round (noise_floor.png), then the brief.py block.
#
# A job that already finished is skipped: one whose training wrote
# status/<job>.trained (and whose train config is not newer) and whose
# spread_metrics.json is newer than its infer config (sdfflow: gen_metrics.json
# and eval/eval_test.json, newer than the infer and evaluate configs). So after a stop or a
# crash, run the same command again: finished jobs are skipped, unfinished
# trainings continue from their resume state (resume_training True).
#
# Status for brief.py: output/b300_r17/run_logs/<node>/status/
# <job>.{state,err,trained,train_start,train_end,infer_start,infer_end,inferfail},
# _start, _end, _abort (_abort_<LANE> for a LANE run). Stdout per stage:
# run_logs/<node>/<job>.<train|infer|plots|genmetrics|eval>.out.
#
# Overrides, in front of the command (GPUS="0 2 3" bash run_135.sh):
#   PYTHON (launcher), MGNV_PYTHON, SDFFLOW_PYTHON (defaults from ai_cae4all.local.toml),
#   SAR_PYTHON, LDGN_PYTHON (default: their [python] entry, else MGN-V's interpreter),
#   GPUS (run_135.sh, written by make_sweep.py: every card once per job it takes;
#   slot s takes job s first, so list every card once before any twice),
#   THREADS_PER_JOB=4, PROBE_TIMEOUT=900, PREFLIGHT=1, TRAIN=1, INFER=1,
#   DETACH=1 (0 keeps the jobs in this terminal; the default when stdout is
#   not a terminal), JOBS="a b" (only these, in this order, run again even if done),
#   REDO=1 (every job again, from scratch), LANE=b (a second run of the SAME round
#   beside one still going, over the jobs.txt rows whose 6th column is b (run_135_b.sh);
#   a job there may wait for a checkpoint the other lane trains; its own run_<node>_b.out/.pid, and it leaves the
#   hierarchy cache and the run hours of the first alone; it joins the first's MPS daemon),
#   WAIT_FREE=1 (with LANE: no job is dealt up front; a slot takes its first job only
#   once the other run has no job left to start (none 'queued' or 'wait') and no
#   process of another run has had its card in CUDA_VISIBLE_DEVICES for 3 checks
#   60 s apart; then it takes the next job of JOBS nobody has taken),
#   MPS=0 (run_135.sh sets it: one job per card has nothing to share; 1: the jobs of one
#   card share it through MPS instead of time-slicing).
# Inference-only rerun:  TRAIN=0 JOBS="..." bash run_135.sh
# End the queue early:   touch output/b300_r17/stop_135   (running jobs finish,
#                        no new job starts; the next run deletes it)
#
# The script calls itself: SWEEP_PHASE=run is the background driver (stages 4-5).
set -uo pipefail

NODE="${1:-}"
case "$NODE" in
    135) ;;
    *) echo "usage: bash run_135.sh   (run_node.sh takes the node: 135)"; exit 2 ;;
esac
PHASE="${SWEEP_PHASE:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
ROUND="$(basename "$SCRIPT_DIR")"   # r17
[ -f "$SCRIPT_DIR/jobs.txt" ] || {
    echo "$ROUND has no jobs.txt: generate it first, python $SCRIPT_DIR/make_sweep.py"; exit 2; }
TAG="$(echo "$ROUND" | tr '[:lower:]' '[:upper:]')"

PYTHON="${PYTHON:-python}"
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
        sdfflow) echo "sdfflow sdfflow methods/SDFFlow SDFFlow" ;;
        sar)     echo "sar sar methods/SAR SAR" ;;
        ldgn)    echo "ldgn ldgn methods/LDGN LDGN" ;;
        *)       echo "" ;;
    esac
}
ck_key() {   # method -> the config key of the checkpoint its training writes last
    case "$1" in sdfflow) echo fm_modelpath ;; *) echo modelpath ;; esac
}
eval_cfg() {   # i -> the evaluate config of an sdfflow job
    local c="${JOB_INFER[$1]}"; echo "${c/config_infer_/config_evaluate_}"
}
method_python() {   # method -> its interpreter (MGNV_PYTHON, SDFFLOW_PYTHON, SAR_PYTHON, LDGN_PYTHON)
    local v; v="$(echo "$1" | tr '[:lower:]' '[:upper:]')_PYTHON"; echo "${!v:-}"
}

cfg_value() {   # cfg key -> value (first token, comment stripped)
    sed -n "s/^$2[[:space:]]\{1,\}\([^[:space:]%#,]*\).*/\1/p" "$1" | head -1
}

producer_of() {   # infer cfg -> the job (any lane) whose training writes its checkpoint, or ""
    local ck k; ck="$(cfg_value "$1" modelpath)"
    for k in "${!ALL_IDS[@]}"; do
        [ "${ALL_TRAIN[$k]}" != "-" ] && [ "$(cfg_value "${ALL_TRAIN[$k]}" modelpath)" = "$ck" ] && { echo "${ALL_IDS[$k]}"; return; }
    done
}
is_fields() {   # jid -> 0 when it scores whole fields (field_scores.py) instead of the spread
    case "$1" in fields_*|post_*) return 0 ;; esac; return 1
}
is_post() {     # jid -> 0 for the posterior encoder's fields (lane c)
    case "$1" in post_*) return 0 ;; esac; return 1
}

# need_train / need_infer: i -> 0 (yes) / 1 (no). A finished job is skipped.
need_train() {
    local i="$1" jid="${JOB_IDS[$1]}" tcfg="${JOB_TRAIN[$1]}" ck
    [ "$TRAIN" = "1" ] && [ "$tcfg" != "-" ] || return 1
    [ "$REDO" = "1" ] && return 0
    case "$NAMED" in *" $jid "*) return 0 ;; esac
    ck="$(cfg_value "$tcfg" "$(ck_key "${JOB_METHOD[$i]}")")"; ck="${ck#../../}"
    [ -f "$STATUS_DIR/$jid.trained" ] && [ -f "$ck" ] && [ ! "$tcfg" -nt "$STATUS_DIR/$jid.trained" ] && return 1
    return 0
}
need_infer() {
    local i="$1" jid="${JOB_IDS[$1]}" icfg="${JOB_INFER[$1]}" out
    [ "$INFER" = "1" ] || return 1
    need_train "$i" && return 0
    [ "$REDO" = "1" ] && return 0
    case "$NAMED" in *" $jid "*) return 0 ;; esac
    if [ "${JOB_METHOD[$i]}" = "sdfflow" ]; then   # samples scored and the VAE evaluated
        local ecfg ev; ecfg="$(eval_cfg "$i")"
        out="$(cfg_value "$icfg" output_dir)"; out="${out#../../}/gen_metrics.json"
        ev="$(cfg_value "$ecfg" output_dir)"; ev="${ev#../../}/eval_test.json"
        [ -f "$out" ] && [ -f "$ev" ] && [ ! -f "$STATUS_DIR/$jid.inferfail" ] \
            && [ ! "$icfg" -nt "$out" ] && [ ! "$ecfg" -nt "$ev" ] && return 1
        return 0
    fi
    out="$(cfg_value "$icfg" inference_output_dir)"; out="${out#../../}/spread_metrics.json"
    is_fields "$jid" && out="${out%/spread_metrics.json}/field_scores.json"
    [ -f "$out" ] && [ ! -f "$STATUS_DIR/$jid.inferfail" ] && [ ! "$icfg" -nt "$out" ] && return 1
    return 0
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
        got="$(CUDA_VISIBLE_DEVICES="$g" MPS_WANT="$want" timeout 180 "${MGNV_PYTHON:-$SDFFLOW_PYTHON}" -c "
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

    # SDFFlow after training: sample (the infer config), score the samples
    # (scripts/gen_metrics.py), reconstruct the test split (the evaluate config).
    # A failed sampling skips the scoring; the evaluation runs either way.
    sdf_infer() {   # gpu index python
        local gpu="$1" i="$2" py="$3"
        local jid="${JOB_IDS[$2]}" icfg="${JOB_INFER[$2]}" ecfg st samples ev data log marker rc out step failed=""
        ecfg="$(eval_cfg "$i")"; st="$STATUS_DIR/$jid"
        samples="$(cfg_value "$icfg" output_dir)"; samples="${samples#../../}"
        ev="$(cfg_value "$ecfg" output_dir)"; ev="${ev#../../}"
        data="$(cfg_value "$ecfg" dataset_dir)"   # spelled from methods/SDFFlow
        rm -f "$st.inferfail" "$st.infer_end"
        # An earlier run's samples must not be scored with this one's.
        rm -f "$samples"/sample_[0-9]*_[0-9]*.stl "$samples/gen_metrics.json"
        marker="$LOG_ROOT/$jid.infer.marker"
        : > "$marker"
        echo "infer" > "$st.state"
        date +%s > "$st.infer_start"
        for step in infer genmetrics eval; do
            log="$LOG_ROOT/$jid.$step.out"
            case "$step" in
                infer)
                    echo "  [gpu $gpu] $jid  sample start  $(date '+%m-%d %H:%M')"
                    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" AI_CAE4ALL_main.py --python "$py" --config "$icfg" > "$log" 2>&1
                    rc=$?
                    out="$(ls -t "$samples"/sample_[0-9]*_[0-9]*.stl 2>/dev/null | head -1)" ;;
                genmetrics)
                    case " $failed " in *" infer "*) continue ;; esac
                    ( cd methods/SDFFlow && CUDA_VISIBLE_DEVICES="$gpu" "$py" -B scripts/gen_metrics.py \
                        --samples "../../$samples" --dataset "$data" --reference "${data%.h5}_infer.h5" \
                        --split_seed "$(cfg_value "$ecfg" split_seed)" --split_by_parent \
                        --num_samples "$(cfg_value "$icfg" num_samples)" ) > "$log" 2>&1
                    rc=$?
                    out="$samples/gen_metrics.json" ;;
                eval)
                    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" AI_CAE4ALL_main.py --python "$py" --config "$ecfg" > "$log" 2>&1
                    rc=$?
                    out="$ev/eval_test.json" ;;
            esac
            if [ "$rc" != "0" ] || [ -z "$out" ] || [ ! -f "$out" ] || [ ! "$out" -nt "$marker" ]; then
                [ "$rc" = "0" ] && rc="no-fresh-output"
                failed="$failed $step"
                echo "${failed# } rc=$rc" > "$st.inferfail"
                [ -s "$st.err" ] || first_error "$log" > "$st.err"
                echo "  [gpu $gpu] $jid  $step FAILED (rc=$rc) -- $log"
                tail -8 "$log" | sed "s/^/      [$jid] /"
            else
                echo "  [gpu $gpu] $jid  $step done  $(date '+%m-%d %H:%M')"
            fi
        done
        date +%s > "$st.infer_end"
    }

    run_job() {   # gpu index
        local gpu="$1" i="$2"
        local jid="${JOB_IDS[$i]}" tcfg="${JOB_TRAIN[$i]}" icfg="${JOB_INFER[$i]}"
        local py; py="$(method_python "${JOB_METHOD[$i]}")"
        local st="$STATUS_DIR/$jid" ck log marker out_dir rc do_train=0 do_infer=0
        need_train "$i" && do_train=1
        need_infer "$i" && do_infer=1
        rm -f "$st.state" "$st.err"
        if [ "$tcfg" = "-" ]; then   # inference only: the checkpoint is another run's
            ck="$(cfg_value "$icfg" modelpath)"; ck="${ck#../../}"
            local pk pst; pk="$(producer_of "$icfg")"
            if [ -n "$pk" ] && [ "$do_infer" = "1" ]; then   # trained in this queue: wait for it
                local pj="$pk" waited=0
                while :; do
                    pst="$(cat "$STATUS_DIR/$pj.state" 2>/dev/null)"
                    case "$pst" in fail*) break ;; esac
                    case "$pst" in queued|train|"") ;; *) [ -f "$STATUS_DIR/$pj.trained" ] && [ -f "$ck" ] && break ;; esac
                    [ -e "$OUT_ROOT/stop_$NODE" ] && break
                    [ "$waited" = "0" ] && echo "  [gpu $gpu] $jid  waits for $pj's checkpoint"
                    echo "wait" > "$st.state"; waited=1
                    sleep 300
                done
                if [ ! -f "$STATUS_DIR/$pj.trained" ] || [ ! -f "$ck" ]; then
                    echo "fail train no-checkpoint" > "$st.state"
                    echo "$pj did not produce $ck (${pst:-no state})" > "$st.err"
                    echo "  [gpu $gpu] $jid  $pj did not produce $ck"
                    return
                fi
            fi
        else
            ck="$(cfg_value "$tcfg" "$(ck_key "${JOB_METHOD[$i]}")")"; ck="${ck#../../}"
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

        if [ "$do_infer" = "1" ] && [ "${JOB_METHOD[$i]}" = "sdfflow" ]; then
            sdf_infer "$gpu" "$i" "$py"
        elif [ "$do_infer" = "1" ]; then
            rm -f "$st.inferfail" "$st.infer_end"
            out_dir="$(cfg_value "$icfg" inference_output_dir)"; out_dir="${out_dir#../../}"
            log="$LOG_ROOT/$jid.infer.out"
            marker="$LOG_ROOT/$jid.infer.marker"
            : > "$marker"
            echo "infer" > "$st.state"
            date +%s > "$st.infer_start"
            echo "  [gpu $gpu] $jid  infer start  $(date '+%m-%d %H:%M')  ($ck)"
            local score="$out_dir/spread_metrics.json"
            is_fields "$jid" && { score="$out_dir/field_scores.json"; rm -f "$out_dir"/rollout_sample*.h5 "$score"; }
            if is_post "$jid"; then   # one posterior-encoder field per FE result, plus its QoI split score
                CUDA_VISIBLE_DEVICES="$gpu" "$py" -B methods/MeshGraphNets_Variational/misc/posterior_vs_prior_groups.py \
                    --config "$icfg" --gpu 0 --out "$out_dir" --tag "$jid" --save-fields "$out_dir" > "$log" 2>&1
            else
                CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" AI_CAE4ALL_main.py --python "$py" --config "$icfg" > "$log" 2>&1
            fi
            rc=$?
            if is_fields "$jid" && [ "$rc" = "0" ]; then
                # Whole fields -> realism ratio and field W2 (field_scores.json), then the
                # rollout files go (one per scene, GBs); field_scores.py prints, never exits 1.
                # A post_* job's fields are one per FE result, made from it: --paired.
                log="$LOG_ROOT/$jid.fields.out"
                CUDA_VISIBLE_DEVICES="$gpu" "$py" -B "$SCRIPT_DIR/../field_scores.py" "$SCRIPT_DIR" "$jid" \
                    $(is_post "$jid" && echo --paired) > "$log" 2>&1
                rc=$?
                case "$jid" in   # det's fields wait for ensemble.py's pooled score, which deletes them
                    fields_himgn_det_*) ;;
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
        if [ "${JOB_METHOD[$i]}" != "sdfflow" ] && ! is_post "$jid"; then
            # Loss curves, W2 against the FE results, per-geometry histograms, in the run dir
            # (a fields_* job has a spread file only with make_histogram on: SAR / LDGN).
            CUDA_VISIBLE_DEVICES="$gpu" "$py" -B "$SCRIPT_DIR/../plots.py" "$SCRIPT_DIR" "$jid" \
                > "$LOG_ROOT/$jid.plots.out" 2>&1 \
                || echo "  [gpu $gpu] $jid  plots failed, the job still counts -- $LOG_ROOT/$jid.plots.out"
        fi
        case "$jid" in   # the pooled W2 / field scores of the three det seeds, once the last one is in
            himgn_det_*|fields_himgn_det_*) "$py" -B "$SCRIPT_DIR/ensemble.py" > "$LOG_ROOT/_ensemble.out" 2>&1 \
                || echo "  [gpu $gpu] $jid  ensemble.py failed -- $LOG_ROOT/_ensemble.out" ;;
        esac
        echo "done" > "$st.state"
    }

    # ---------------------------------------------------------------- 4. jobs
    QUEUE_DIR="$LOG_ROOT/queue_$TS"
    mkdir -p "$QUEUE_DIR"
    echo "---- 4. jobs: $NR over $NG GPU slot(s) -------------------------------"
    echo "  stdout: $LOG_ROOT/<job>.<train|infer|genmetrics|eval>.out   status: $STATUS_DIR/"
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
    # output/b300_r17/stop_<node> exists (touch it to end the queue early).
    # WAIT_FREE deals nothing up front: a slot claims once its card is free.
    if [ "$WAIT_FREE" != "1" ]; then
        for ((s = 0; s < NG && s < NR; s++)); do mkdir "$QUEUE_DIR/claim_$s"; done
    else
        echo "  WAIT_FREE: each slot waits for its card (the other run's queue empty, its card unused)"
    fi
    pids=""
    for ((s = 0; s < NG; s++)); do
        gpu="${GPU_ARR[$s]}"
        (
            if [ "$WAIT_FREE" = "1" ]; then
                wait_free "$gpu" || exit 0
            elif [ "$s" -lt "$NR" ]; then
                run_job "$gpu" "${RUN_IDX[$s]}"
            fi
            for k in "${!RUN_IDX[@]}"; do
                [ -e "$OUT_ROOT/stop_$NODE" ] && break   # no new jobs; running ones finish
                mkdir "$QUEUE_DIR/claim_$k" 2>/dev/null || continue
                run_job "$gpu" "${RUN_IDX[$k]}"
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
    if [ -n "${MGNV_PYTHON:-}" ]; then
        "$MGNV_PYTHON" -B "$SCRIPT_DIR/ensemble.py" > "$LOG_ROOT/_ensemble.out" 2>&1 \
            || echo "  ensemble.py failed -- $LOG_ROOT/_ensemble.out"
        # Every job's W2 (cached ones are reused) and the noise-floor figure.
        "$MGNV_PYTHON" -B "$SCRIPT_DIR/../plots.py" "$SCRIPT_DIR" --no-loss > "$LOG_ROOT/_plots_all.out" 2>&1 \
            || echo "  plots over the round failed (the jobs still count) -- $LOG_ROOT/_plots_all.out"
    fi
    "$PYTHON" -B "$SCRIPT_DIR/brief.py"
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
    [ -n "$model_id" ] || die "jobs.txt names an unknown method '$m' (this sweep runs mgnv, sdfflow, sar and ldgn)."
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
if m in ('mgnv', 'sar', 'ldgn'):
    step('import torch_geometric, h5py')
    import torch_geometric, h5py
    from torch_geometric.utils import scatter
    extra = f'torch_geometric {torch_geometric.__version__}'
    if os.environ.get('PROBE_FIELDS') == '1':   # field_scores.py: Hungarian pairing, the figure
        step('import scipy, matplotlib (field_scores.py)')
        import scipy.optimize, matplotlib
else:
    step('import h5py, trimesh, skimage')
    import h5py, trimesh, skimage
    extra = f'trimesh {trimesh.__version__}'
step('CUDA init: count the GPUs')
n = torch.cuda.device_count() if torch.cuda.is_available() else 0
info = f'torch {torch.__version__} (CUDA {torch.version.cuda}), {extra}'
if n:
    major, minor = torch.cuda.get_device_capability(0)
    step(f'{n} x {torch.cuda.get_device_name(0)} (sm_{major}{minor}); kernels for: {\" \".join(torch.cuda.get_arch_list())}')
    step('bf16 matmul on GPU 0')
    x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16)
    (x @ x).float().sum().item()
    if m != 'sdfflow':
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
    if [ "$m" = "sdfflow" ]; then
        [ -f "$method_dir/scripts/gen_metrics.py" ] \
            || die "this checkout's $method_dir has no scripts/gen_metrics.py: the samples could not be scored. Pull first."
        grep -q "fm_latent_draws" "$method_dir/training_profiles/train_fm.py" \
            || die "this checkout's $method_dir has no fm_latent_draws (the fullres recipe's key). Pull first."
        continue
    fi
    if [ "$m" = "sar" ] || [ "$m" = "ldgn" ]; then
        grep -q "split_group_attr" "$method_dir/general_modules/mesh_dataset.py" \
            || die "this checkout's $method_dir has no split_group_attr: the train/test split would leak geometries. Pull first."
        continue
    fi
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
SDFFLOW_PYTHON="${SDFFLOW_PYTHON:-}"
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
SDF_LIST="$LOG_ROOT/sdfdata_$TS.txt"
: > "$CFG_LIST"
INFER_ONLY=""   # infer configs of '-' jobs whose checkpoint must exist now
for i in "${!JOB_IDS[@]}"; do
    # A checkpoint trained by this table's own job is checked when it is written.
    [ "${JOB_TRAIN[$i]}" = "-" ] && [ -z "$(producer_of "${JOB_INFER[$i]}")" ] && INFER_ONLY="$INFER_ONLY ${JOB_INFER[$i]}"
    need_train "$i" && echo "${JOB_METHOD[$i]} ${JOB_TRAIN[$i]}" >> "$CFG_LIST"
    need_infer "$i" && echo "${JOB_METHOD[$i]} ${JOB_INFER[$i]}" >> "$CFG_LIST"
    [ "${JOB_METHOD[$i]}" = "sdfflow" ] && need_infer "$i" && echo "sdfflow $(eval_cfg "$i")" >> "$CFG_LIST"
done
"$PYTHON" - "$CFG_LIST" "$HELDOUT_LIST" "$TRAINSET_LIST" "$SDF_LIST" $INFER_ONLY <<'PY' || die "missing configs, dataset files or checkpoints (listed above)."
import sys
from pathlib import Path
from ai_cae4all.config_parser import parse_config

DIRS = {"mgnv": "methods/MeshGraphNets_Variational", "sdfflow": "methods/SDFFlow",
        "sar": "methods/SAR", "ldgn": "methods/LDGN"}
missing_cfg, needed, heldout, trainsets, sdf = [], {}, set(), set(), set()
for line in Path(sys.argv[1]).read_text().splitlines():
    m, cfg = line.split(None, 1)
    cfg = Path(cfg)
    if not cfg.is_file():
        missing_cfg.append(cfg)
        continue
    values = parse_config(cfg).values
    if m == "sdfflow":
        # The training file, and beside it the held-out parents gen_metrics.py scores against.
        v = values.get("dataset_dir")
        if v:
            p = str((Path(DIRS[m]) / str(v)).resolve())
            for q in (p, p[:-3] + "_infer.h5"):
                needed.setdefault(q, cfg.name)
                sdf.add(q)
        continue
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
for cfg in map(Path, sys.argv[5:]):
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
    print(f"  {len(needed)} dataset files present" + (f", {len(sys.argv) - 5} earlier checkpoints present" if len(sys.argv) > 5 else ""))
Path(sys.argv[2]).write_text("".join(f"{p}\n" for p in sorted(heldout)))
Path(sys.argv[3]).write_text("".join(f"{p}\t{a}\n" for p, a in sorted(trainsets)))
Path(sys.argv[4]).write_text("".join(f"{p}\n" for p in sorted(sdf)))
sys.exit(1 if (missing_cfg or missing or missing_ck) else 0)
PY
if [ -s "$TRAINSET_LIST" ]; then
    "$MGNV_PYTHON" - "$TRAINSET_LIST" <<'PY' || die "the training file is not the augmented one (above): copy ex3_shell_buckling.h5 (10.08 GB, 210 geometries) to dataset/probabilistic/."
import sys
import h5py
bad = False
for line in open(sys.argv[1]).read().splitlines():
    p, attr = line.split("\t")
    with h5py.File(p, "r") as f:
        a = {k: f.attrs.get(k) for k in ("num_samples", "n_shapes_packed")}
        first = next(iter(f["data"]))
        has = attr in f["data"][first]["metadata"].attrs
    ok = a["num_samples"] == 13440 and a["n_shapes_packed"] == 210 and has
    print(f"  training {p}: num_samples {a['num_samples']}, n_shapes_packed {a['n_shapes_packed']}, "
          f"{attr} on sample {first}: {'yes' if has else 'NO'}  {'ok' if ok else 'WRONG FILE'}")
    if not ok:
        print("    the file of rounds 8-14 has 150 geometries (num_samples 9600) and no split_group; this "
              "round trains on 210 and splits by split_group.")
    bad |= not ok
sys.exit(1 if bad else 0)
PY
fi
if [ -s "$HELDOUT_LIST" ]; then
    "$MGNV_PYTHON" - "$HELDOUT_LIST" <<'PY' || die "the held-out file is not the 16-geometry one (above): copy ex3_shell_buckling_infer.h5 (2.94 GB, 16 geometries x 256 draws) to dataset/probabilistic/."
import sys
import h5py
bad = False
for p in open(sys.argv[1]).read().split():
    with h5py.File(p, "r") as f:
        a = {k: f.attrs.get(k) for k in ("draws_per_shape", "num_samples", "n_shapes_packed")}
    ok = a["draws_per_shape"] == 256 and a["num_samples"] == 4096 and a["n_shapes_packed"] == 16
    print(f"  held-out {p}: draws_per_shape {a['draws_per_shape']}, num_samples {a['num_samples']}, "
          f"n_shapes_packed {a['n_shapes_packed']}  {'ok' if ok else 'WRONG FILE'}")
    if not ok:
        print("    the file of rounds 8-14 has 8 geometries (num_samples 2048); this round scores 16 "
              "(shape_idx 150-157 and 200-207), 1024 draws against 256 FE results per geometry.")
    bad |= not ok
sys.exit(1 if bad else 0)
PY
fi
if [ -s "$SDF_LIST" ]; then
    "$SDFFLOW_PYTHON" - "$SDF_LIST" <<'PY' || die "the SDFFlow files are not the fullres pair (above): copy ex1_deepjeb_fullres.h5 (2.71 GB) and ex1_deepjeb_fullres_infer.h5 (0.67 GB) to dataset/geometry_generation/."
import sys
import h5py
bad = False
for p in open(sys.argv[1]).read().split():
    with h5py.File(p, "r") as f:
        n = int(f.attrs.get("num_shapes", len(f["shapes"])))
    want = 424 if p.endswith("_infer.h5") else 1713
    print(f"  sdf {p}: num_shapes {n}  {'ok' if n == want else f'WRONG FILE (expected {want})'}")
    bad |= n != want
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
        case "$m" in sdfflow) py="$SDFFLOW_PYTHON" ;; sar) py="$SAR_PYTHON" ;; ldgn) py="$LDGN_PYTHON" ;; esac
        case "$(basename "$cfg")" in
            # The checkpoint does not exist until training ends; the real
            # launch re-runs the full preflight, path layer included.
            config_infer_*|config_evaluate_*) [ "$TRAIN" = "1" ] && extra="--skip-filesystem-check" ;;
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
    export PYTHON TRAIN CHECK_DIR INFER_ONLY MGNV_PYTHON SDFFLOW_PYTHON SAR_PYTHON LDGN_PYTHON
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
    "$PYTHON" -B "$SCRIPT_DIR/brief.py"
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
    echo "  result   : python $SWEEP_DIR/brief.py   (also the end of $RUN_LOG)"
    exit 0
fi
SWEEP_PHASE=run exec bash "$SCRIPT" "$NODE" >> "$RUN_LOG" 2>&1
