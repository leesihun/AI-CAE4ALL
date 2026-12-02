#!/usr/bin/env bash
# aarl job queue for the 1k-node control runs (copy of aarl_3090/run_queue.sh: own jobs.txt, queue dir, run dir).
#
# Starts the next job of jobs.txt whenever a card has room for it, one queue
# job per card. A card has room when its free memory is at least NEED_MIB; the
# cards are shared with other users' jobs, so the queue never assumes a card is
# idle. A job that fails (an OOM when a neighbour grows, a card fault) goes back
# to the queue and resumes from its .resume state (resume_training True), up to
# MAX_TRIES. Training then inference, per job.
#
#   nohup bash configs/MeshGraphNets_Variational/aarl_3090_1k/run_queue_1k.sh > output/aarl_3090_1k/queue.log 2>&1 &
#
# Run from the repo root. State: output/aarl_3090_1k/queue/<job>.{state,tries,gpu,rc}.
# Stop: touch output/aarl_3090_1k/queue/STOP (running jobs keep running).
set -u
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
HERE=configs/MeshGraphNets_Variational/aarl_3090_1k
Q=output/aarl_3090_1k/queue
mkdir -p "$Q"
PY=${PY:-/data/Lee/envs/mgn310/bin/python}
NEED_MIB=${NEED_MIB:-3000}       # local 2080S smoke run 12-01: torch peak 1.4 GB, ~2 GB on the card with the context
RAMP_S=${RAMP_S:-60}            # wait after a start before the next one (memory ramp, compile)
POLL_S=${POLL_S:-120}
MAX_TRIES=${MAX_TRIES:-5}
MIN_RAM_GB=${MIN_RAM_GB:-24}
MAX_LOAD=${MAX_LOAD:-160}        # 1-min load average ceiling (80 cores)
CARDS=${CARDS:-"0 1 2 3"}   # user 12-01: the 1k jobs are small; all four cards, one job each, beside other jobs

log() { echo "$(date '+%F %T') $*"; }

jobs_list() { grep -vE '^\s*(#|$)' "$HERE/jobs.txt" | awk '{print $1}'; }
job_line() { grep -E "^$1 " "$HERE/jobs.txt"; }
state() { cat "$Q/$1.state" 2>/dev/null || echo pending; }

job_alive() {            # does any process carry AARL3090_JOB=$1?
    local e
    for e in /proc/[0-9]*/environ; do
        tr '\0' '\n' < "$e" 2>/dev/null | grep -qx "AARL3090_JOB=$1" && return 0
    done
    return 1
}

card_free_mib() { nvidia-smi --id="$1" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }

card_busy_by_queue() {   # is one of our jobs on card $1?
    local j
    for j in $(jobs_list); do
        [ "$(state "$j")" = running ] && [ "$(cat "$Q/$j.gpu" 2>/dev/null)" = "$1" ] && return 0
    done
    return 1
}

setting_on_card() {      # does another seed of job $1's setting run on card $2?
    local base=${1%_s*} j
    for j in $(jobs_list); do
        [ "$j" = "$1" ] && continue
        [ "${j%_s*}" = "$base" ] && [ "$(state "$j")" = running ] && \
            [ "$(cat "$Q/$j.gpu" 2>/dev/null)" = "$2" ] && return 0
    done
    return 1
}

run_job() {              # job gpu  (runs in the background)
    local job=$1 gpu=$2 train infer rc vpid
    read -r _ train infer <<< "$(job_line "$job")"
    local out=output/aarl_3090_1k/$job
    mkdir -p "$out"
    (
        # peak memory of this job's processes, every 60 s
        while true; do
            nvidia-smi --id="$gpu" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
                | while IFS=', ' read -r p m; do
                    if [ -n "$p" ] && [ -r "/proc/$p/environ" ] && tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null \
                        | grep -qx "AARL3090_JOB=$job"; then echo "$(date '+%F %T') pid $p ${m} MiB"; fi
                  done
            sleep 60
        done
    ) >> "$out/vram.log" 2>&1 &
    vpid=$!
    export AARL3090_JOB=$job CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
           OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    rc=0
    if [ ! -f "$out/TRAIN_DONE" ]; then
        log "[$job] train on GPU $gpu" >> "$out/queue_job.log"
        nice -n ${NICE:-10} "$PY" AI_CAE4ALL_main.py --config "$train" >> "$out/train.stdout" 2>&1 || rc=$?
        [ "$rc" = 0 ] && touch "$out/TRAIN_DONE"
    fi
    if [ "$rc" = 0 ]; then
        log "[$job] inference on GPU $gpu" >> "$out/queue_job.log"
        nice -n ${NICE:-10} "$PY" AI_CAE4ALL_main.py --config "$infer" >> "$out/infer.stdout" 2>&1 || rc=$?
    fi
    kill "$vpid" 2>/dev/null
    echo "$rc" > "$Q/$job.rc"
}

log "queue start: repo $REPO, need ${NEED_MIB} MiB, cards $CARDS"
last_start=0
declare -A PIDS
for j in $(jobs_list); do   # a restarted queue re-queues what it no longer owns
    [ "$(state "$j")" = running ] || continue
    if job_alive "$j"; then log "[$j] still running from an earlier queue: left alone, state 'orphan'"; echo orphan > "$Q/$j.state"
    else log "[$j] was running under an earlier queue; re-queued"; echo pending > "$Q/$j.state"; fi
done
while true; do
    [ -f "$Q/STOP" ] && { log "STOP file: no new starts"; }
    # reap
    for j in "${!PIDS[@]}"; do
        if ! kill -0 "${PIDS[$j]}" 2>/dev/null; then
            rc=$(cat "$Q/$j.rc" 2>/dev/null || echo 99)
            if [ "$rc" = 0 ]; then
                echo done > "$Q/$j.state"; log "[$j] done"
            else
                t=$(( $(cat "$Q/$j.tries" 2>/dev/null || echo 0) ))
                if [ "$t" -ge "$MAX_TRIES" ]; then echo failed > "$Q/$j.state"; log "[$j] FAILED rc=$rc after $t tries"
                else echo pending > "$Q/$j.state"; log "[$j] exited rc=$rc (try $t); re-queued"; fi
            fi
            unset "PIDS[$j]"
        fi
    done
    # all finished?
    left=0
    for j in $(jobs_list); do case "$(state "$j")" in pending|running) left=$((left + 1));; esac; done
    [ "$left" = 0 ] && { log "queue empty"; break; }
    now=$(date +%s)
    if [ ! -f "$Q/STOP" ] && [ $((now - last_start)) -ge "$RAMP_S" ]; then
        next=""
        for j in $(jobs_list); do [ "$(state "$j")" = pending ] && { next=$j; break; }; done
        load=$(cut -d' ' -f1 /proc/loadavg); ram=$(free -g | awk '/^Mem:/{print $7}')
        if [ -n "$next" ] && awk "BEGIN{exit !($load < $MAX_LOAD)}" && [ "$ram" -ge "$MIN_RAM_GB" ]; then
            pick=""; pick_alt=""
            for c in $CARDS; do
                card_busy_by_queue "$c" && [ "${PER_CARD:-1}" = 1 ] && continue
                f=$(card_free_mib "$c"); [ -n "$f" ] && [ "$f" -ge "$NEED_MIB" ] || continue
                if setting_on_card "$next" "$c"; then [ -z "$pick_alt" ] && pick_alt=$c; else pick=$c; break; fi
            done
            [ -z "$pick" ] && pick=$pick_alt
            if [ -n "$pick" ]; then
                t=$(( $(cat "$Q/$next.tries" 2>/dev/null || echo 0) + 1 )); echo "$t" > "$Q/$next.tries"
                echo running > "$Q/$next.state"; echo "$pick" > "$Q/$next.gpu"; rm -f "$Q/$next.rc"
                run_job "$next" "$pick" &
                PIDS[$next]=$!
                last_start=$now
                log "[$next] started on GPU $pick (free $(card_free_mib "$pick") MiB, load $load, avail RAM ${ram} GB, try $t)"
            fi
        fi
    fi
    sleep "$POLL_S"
done
