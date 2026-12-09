#!/usr/bin/env bash
# B300 round 17: everything left after lanes a and b, in one command (node 135, after git pull).
# Run it any time, as often as you like; every step is safe to repeat:
#
#   bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/finish.sh
#
#   1. how long the earlier field runs took (status files): what step 3 will take.
#   2. rescores r16 and r17 on the CPU (minutes): ../plots.py --no-loss over both rounds (noise
#      block version 4: the k = 128 '|a/b'), r17/ensemble.py (the det ensemble's k = 128).
#   3. starts each of lane b (run_135_b.sh) and lane c (run_135_c.sh) that has a job left and is
#      not running already (a running one, e.g. run_135_c.sh started by hand, is left alone). No
#      JOBS=: run_node.sh skips what is done, resumes an interrupted training from its .resume
#      state (resume_training True) and never retrains a finished one.
#      Lane b's job left = the six fields_sar/ldgn_s4X, whose configs git pull rewrote
#      (make_histogram True: SAR/LDGN's k = 128 QoI needs their 256 draws per geometry). Lane c =
#      the posterior encoder of r16's hybrid_e120 x3 (GPUs 5, 6, 7; needs only r16's checkpoints).
#   4. prints the r16 and r17 briefs of what is done so far.
#   5. while a lane runs: a watcher in the background (nohup, survives the terminal) looks every
#      WATCH_MIN minutes (5); each time a job of lane a, b or c finishes it prints which one and the
#      r17 brief again. Lane a (run_135.sh: SDFFlow t256/t1024, det) and r16 (run_135.sh of r16,
#      e.g. e360) are waited for while their pid runs, never started. When none of r16, a, b, c
#      runs any more and a job of b or c is still left (a fields_sar/ldgn scored
#      without spread_values.npz under a lane b started before git pull, or a failed job) it starts
#      that lane once more on it; then it rescores once more and prints both briefs
#      under "==== FINAL ====", then exits. Its log: output/b300_r17/finish_watch.out, shown here
#      with tail -f (Ctrl-C closes only the view; the watcher goes on). One watcher at a time: a
#      second finish.sh only shows the running one's log.
#
# Interpreters as run_node.sh: PYTHON (launcher), MGNV_PYTHON (default: ai_cae4all.local.toml).
# Hand-written (not by make_sweep.py).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$HERE/$(basename "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$HERE/../../../.." && pwd)"
SWEEP="$(dirname "$HERE")"
cd "$REPO_ROOT" || exit 1

PYTHON="${PYTHON:-python}"
WATCH_MIN="${WATCH_MIN:-5}"
OUT="output/b300_r17"
STATUS="$OUT/run_logs/135/status"
LOG="$OUT/run_logs/135"
WATCH_LOG="$OUT/finish_watch.out"
WATCH_PID="$OUT/finish_watch.pid"
mkdir -p "$LOG"

grep -q "model_groups" "$SWEEP/plots.py" && grep -q "is_post" "$HERE/run_node.sh" \
    && [ -f "$HERE/run_135_c.sh" ] || { echo "this checkout predates the k = 128 / lane c changes: git pull first"; exit 2; }

if [ -z "${MGNV_PYTHON:-}" ]; then
    MGNV_PYTHON="$("$PYTHON" -c "
from pathlib import Path
from ai_cae4all.settings import LocalSettings
print(LocalSettings.load(Path('.')).resolve_python('meshgraphnets-v', 'meshgraphnets_variational'))
")" || { echo "could not resolve the MGN-V interpreter (ai_cae4all.local.toml); set MGNV_PYTHON"; exit 2; }
fi
export MGNV_PYTHON PYTHON WATCH_MIN

# ------------------------------------------------------------------ helpers
alive() {   # pid file -> 0 when its process runs
    [ -f "$1" ] && kill -0 "$(tr -dc '0-9' < "$1")" 2>/dev/null
}
running_lanes() {   # -> the runs still going, e.g. "r16 a b c" / "b" / ""
    # r16 (run_135.sh of r16, e.g. e360) and lane a (r17's run_135.sh: SDFFlow, det) are only waited
    # for, never started; lanes b and c are started / restarted by this script.
    local l r=""
    alive "output/b300_r16/run_135.pid" && r="$r r16"
    alive "$OUT/run_135.pid" && r="$r a"
    for l in b c; do alive "$OUT/run_135_$l.pid" && r="$r $l"; done
    echo "${r# }"
}
lane_jobs() {   # lane -> its jobs (jobs.txt)
    awk -v l="$1" '$1 == "135" && $6 == l { print $2 }' "$HERE/jobs.txt"
}
lane_left() {   # lane -> the jobs of that lane still to score (run_node.sh's need_infer, plus SAR/LDGN's npz)
    local node jid method train infer lane dir score
    while read -r node jid method train infer lane; do
        [ "$node" = "135" ] && [ "${lane:-}" = "$1" ] || continue
        dir="$(sed -n 's/^inference_output_dir[[:space:]]\{1,\}\([^[:space:]%#]*\).*/\1/p' "$infer" | head -1)"
        dir="${dir#../../}"
        case "$jid" in fields_*|post_*) score="$dir/field_scores.json" ;; *) score="$dir/spread_metrics.json" ;; esac
        if [ ! -f "$score" ] || [ "$infer" -nt "$score" ] || [ -f "$STATUS/$jid.inferfail" ]; then
            printf '%s ' "$jid"
        elif case "$jid" in fields_sar_*|fields_ldgn_*) true ;; *) false ;; esac                 && [ ! -f "$dir/spread_values.npz" ]; then
            printf '%s ' "$jid"   # scored before make_histogram was on (e.g. under a lane b already running)
        fi
    done < <(grep -v '^#' "$HERE/jobs.txt")
}
took() {   # job -> its last inference's wall time, or '-'
    local s="$STATUS/$1.infer_start" e="$STATUS/$1.infer_end"
    if [ -f "$s" ] && [ -f "$e" ]; then
        local d=$(( $(cat "$e") - $(cat "$s") ))
        [ "$d" -ge 0 ] && { printf '%d h %02d m' $(( d / 3600 )) $(( d % 3600 / 60 )); return; }
    fi
    printf -- '-'
}
rescore() {   # CPU: r16 (optional, $1 = all) and r17 through plots.py, the det ensemble
    local steps=() step name cmd
    [ "$1" = "all" ] && steps+=("r16|$SWEEP/plots.py $SWEEP/r16 --no-loss")
    steps+=("r17_ensemble|$HERE/ensemble.py" "r17|$SWEEP/plots.py $HERE --no-loss")
    for step in "${steps[@]}"; do
        name="${step%%|*}"; cmd="${step#*|}"
        printf '  [%s] rescore %-14s ' "$(date +%T)" "$name"
        # shellcheck disable=SC2086
        if "$MGNV_PYTHON" -B $cmd > "$LOG/_finish_$name.out" 2>&1; then
            echo "ok"
        else
            echo "FAILED -- $LOG/_finish_$name.out"
        fi
    done
}
briefs() {   # $1 = all: r16 too
    if [ "$1" = "all" ]; then
        echo "---- r16 brief ----"
        "$PYTHON" -B "$SWEEP/r16/brief.py"
    fi
    echo "---- r17 brief ----"
    "$PYTHON" -B "$HERE/brief.py"
}
job_states() {   # -> "job=state" for every job of lanes a, b and c
    local j
    for j in $(lane_jobs "") $(lane_jobs b) $(lane_jobs c); do
        printf '%s=%s\n' "$j" "$(cat "$STATUS/$j.state" 2>/dev/null || echo none)"
    done
}
progress() {   # -> one line: how many of the jobs the lanes started with are done
    local j s n=0 d=0 busy=""
    for j in $(printf '%s
' $TRACK | sort -u); do
        n=$((n + 1)); s="$(cat "$STATUS/$j.state" 2>/dev/null)"
        case "$s" in done) d=$((d + 1)) ;; queued|wait|"") ;; *) busy="$busy $j($s)" ;; esac
    done
    echo "  $d / $n done; running:${busy:- none}"
}

start_lane() {   # lane, jobs (lane_left) -> start that lane, detached, on the jobs run_node.sh finds left
    # No JOBS=: run_node.sh trains a job named in JOBS again from scratch even when its training is
    # done (e.g. a SAR whose days of training finished but whose inference died), and its resume state
    # is gone by then. Without JOBS it skips what is trained, resumes an interrupted training from
    # its .resume state, and infers what has no score. The one job lane_left adds beyond that (a
    # fields_sar/ldgn scored without spread_values.npz) gets its infer config touched, so run_node.sh
    # sees the score as stale and infers it again (an mtime change; git sees no diff).
    local node jid method train infer lane dir
    while read -r node jid method train infer lane; do
        [ "$node" = "135" ] && [ "${lane:-}" = "$1" ] || continue
        case " $2 " in *" $jid "*) ;; *) continue ;; esac
        case "$jid" in fields_sar_*|fields_ldgn_*) ;; *) continue ;; esac
        dir="$(sed -n 's/^inference_output_dir[[:space:]]\{1,\}\([^[:space:]%#]*\).*/\1/p' "$infer" | head -1)"
        dir="${dir#../../}"
        [ -f "$dir/field_scores.json" ] && [ ! -f "$dir/spread_values.npz" ] && touch "$infer"
    done < <(grep -v '^#' "$HERE/jobs.txt")
    DETACH=1 bash "$HERE/run_135_$1.sh" || echo "  lane $1 did not start (its checks above say why)"
}

# ------------------------------------------------------------------ the watcher (background)
if [ "${FINISH_WATCH:-0}" = "1" ]; then
    echo $$ > "$WATCH_PID"
    TRACK="$FINISH_TRACK"
    RESTARTED=""
    echo "==== watcher started $(date '+%F %T'), every ${WATCH_S:-$(( WATCH_MIN * 60 ))} s; tracking: $TRACK"
    prev="$(job_states)"
    while :; do
        sleep "${WATCH_S:-$(( WATCH_MIN * 60 ))}"
        now="$(job_states)"
        fresh="$(comm -13 <(echo "$prev" | sort) <(echo "$now" | sort) | grep -E '=(done|failed|.*fail.*)$' | cut -d= -f1 | tr '\n' ' ')"
        prev="$now"
        lanes="$(running_lanes)"
        if [ -n "$fresh" ]; then
            echo
            echo "==== $(date '+%m-%d %H:%M') finished: $fresh"
            progress
            for j in $fresh; do printf '  %-26s %s\n' "$j" "$(took "$j")"; done
            briefs r17
        fi
        if ! alive "$OUT/run_135_b.pid" && ! alive "$OUT/run_135_c.pid"; then
            # A job still left (it ran under a lane started before git pull, or failed): start its
            # lane once more on it, at most once per lane, and keep watching. Does not wait for
            # lane a or r16.
            again=""
            for lane in b c; do
                case " $RESTARTED " in *" $lane "*) continue ;; esac
                left="$(lane_left "$lane")"
                [ -n "$left" ] || continue
                echo
                echo "==== $(date '+%m-%d %H:%M') lane $lane ended with jobs left: $left -- starting it again on them"
                RESTARTED="$RESTARTED $lane"
                TRACK="$TRACK $left"
                start_lane "$lane" "$left"
                again=1
            done
            if [ -n "$again" ]; then
                sleep 30
                [ -n "$(running_lanes)" ] && { prev="$(job_states)"; continue; }
            fi
        fi
        if [ -z "$(running_lanes)" ]; then
            echo
            echo "==== $(date '+%m-%d %H:%M') no lane runs any more: last rescoring"
            rescore all
            echo
            echo "==== FINAL ===="
            progress
            briefs all
            echo "==== END (type both briefs back) ===="
            rm -f "$WATCH_PID"
            exit 0
        fi
    done
fi

# ------------------------------------------------------------------ the command
if alive "$WATCH_PID"; then
    echo "a watcher runs already (pid $(tr -dc '0-9' < "$WATCH_PID")); its log follows (Ctrl-C closes the view only)"
    exec tail -n 80 -f "$WATCH_LOG"
fi

echo "==== 1. inference wall time of the last runs (status files) ===="
for j in fields_sar_s42 fields_sar_s43 fields_sar_s44 fields_ldgn_s42 fields_ldgn_s43 fields_ldgn_s44 \
         fields_hybrid_e120_s42 fields_hybrid_e120_s43 fields_hybrid_e120_s44 \
         post_hybrid_e120_s42 post_hybrid_e120_s43 post_hybrid_e120_s44; do
    printf '  %-26s %s\n' "$j" "$(took "$j")"
done
echo

echo "==== 2. rescoring r16 and r17 (CPU, minutes) ===="
rescore all
echo

TRACK=""
STARTED=""
if alive "$OUT/run_135.pid"; then   # lane a: waited for, its jobs reported as they finish
    echo "==== 3a. lane a running (pid $(tr -dc '0-9' < "$OUT/run_135.pid")): waited for, not touched ===="
    TRACK="$TRACK $(lane_left "")"
fi
alive "output/b300_r16/run_135.pid" \
    && echo "==== r16 still running (pid $(tr -dc '0-9' < output/b300_r16/run_135.pid)): waited for, not touched ===="
for lane in b c; do
    echo "==== 3$lane. lane $lane ===="
    if alive "$OUT/run_135_$lane.pid"; then
        echo "  running already (pid $(tr -dc '0-9' < "$OUT/run_135_$lane.pid")): tail -f $OUT/run_135_$lane.out"
        TRACK="$TRACK $(lane_left "$lane")"
        continue
    fi
    left="$(lane_left "$lane")"
    if [ -z "$left" ]; then
        echo "  every job done"
        continue
    fi
    echo "  to run: $left"
    TRACK="$TRACK $left"
    start_lane "$lane" "$left"
    STARTED=1
    echo
done
echo

echo "==== 4. briefs of what is done so far ===="
briefs all
[ -n "$STARTED" ] && sleep 10   # a lane just detached writes its pid file from the background
lanes="$(running_lanes)"
if [ -z "$lanes" ] && [ -z "$(lane_left b)$(lane_left c)" ]; then
    echo
    echo "nothing running and nothing left: these are the final briefs. Type both back."
    exit 0
fi

echo
echo "==== 5. lane(s) ${lanes:-none (jobs left)} running: a watcher reports each finished job, then the final briefs ===="
: > "$WATCH_LOG"
SETSID=""
command -v setsid >/dev/null 2>&1 && SETSID="setsid"
FINISH_WATCH=1 FINISH_TRACK="$(echo $TRACK)" nohup $SETSID bash "$SELF" >> "$WATCH_LOG" 2>&1 < /dev/null &
sleep 2
echo "  watcher pid $!, log $WATCH_LOG"
echo "  Ctrl-C closes only this view; see it again any time with the same finish.sh command,"
echo "  or: tail -f $WATCH_LOG"
echo
exec tail -n +1 -f "$WATCH_LOG"
