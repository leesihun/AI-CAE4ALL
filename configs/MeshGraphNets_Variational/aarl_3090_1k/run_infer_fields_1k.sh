#!/usr/bin/env bash
# After a queue job has trained: its extra inference runs, by hand, one card.
#
#   bash configs/MeshGraphNets_Variational/aarl_3090_1k/run_infer_fields_1k.sh JOB GPU
#   e.g. ... run_infer_fields.sh n1k_hybrid_s42 0
#
# 1. The prior ablation (config_infer_<JOB>_noprior.txt, hybrid jobs only): spread
#    histograms with z ~ N(0, I) from the same checkpoint.
# 2. Field-level inference for JOB (and JOB_noprior): one draw per held-out scene,
#    whole fields saved (fields/config_infer_*.txt, from make_configs.py).
# 3. hyperparameter_sweep/field_scores.py on them: paper (a) sample realism and
#    (b) field W2 per geometry -> <inference_output_dir>/field_scores.json + .png.
# 4. The rollout files (~6 MB x 4096 per run) are deleted once field_scores.json
#    exists, except for himgn_det_* (their three seeds are pooled later as the
#    deterministic ensemble). KEEP_ROLLOUTS=1 keeps them for any job.
#
# Not part of run_queue.sh (do not edit that while it runs). Run from anywhere.
set -u
JOB=${1:?job}; GPU=${2:?gpu}
cd "$(dirname "$0")/../../.."
HERE=configs/MeshGraphNets_Variational/aarl_3090_1k
PY=${PY:-/data/Lee/envs/mgn310/bin/python}
KEEP=${KEEP_ROLLOUTS:-0}
case "$JOB" in himgn_det_*) KEEP=1;; esac
log() { echo "$(date '+%F %T') [$JOB] $*"; }

line=$(grep -E "^aarl $JOB " "$HERE/fields/jobs.txt") || { echo "no $JOB in $HERE/fields/jobs.txt"; exit 2; }
read -r _ _ method train _ <<< "$line"
case "$method" in
    mgnv) mdir=methods/MeshGraphNets_Variational;; ldgn) mdir=methods/LDGN;; sar) mdir=methods/SAR;;
    *) echo "unknown method $method"; exit 2;;
esac
out=output/aarl_3090_1k/$JOB
[ -f "$out/TRAIN_DONE" ] || { echo "$out/TRAIN_DONE missing: train $JOB first"; exit 2; }

export AARL3090_JOB=${JOB}_fields CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
       OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() {   # config stdout-file
    log "launch $1"
    nice -n -5 "$PY" AI_CAE4ALL_main.py --config "$1" >> "$2" 2>&1 || { log "FAILED rc=$? ($1)"; return 1; }
}

out_dir_of() {   # config -> absolute inference_output_dir
    local v; v=$(awk '$1 == "inference_output_dir" {print $2; exit}' "$1")
    realpath -m "$mdir/$v"
}

rc=0
noprior=$HERE/config_infer_${JOB}_noprior.txt
if [ -f "$noprior" ] && [ ! -f "$(out_dir_of "$noprior")/spread_metrics.json" ]; then
    run "$noprior" "$out/infer_noprior.stdout" || rc=1
fi
for j in "$JOB" "${JOB}_noprior"; do
    l=$(grep -E "^aarl $j " "$HERE/fields/jobs.txt") || continue
    read -r _ _ _ _ cfg <<< "$l"
    dir=$(out_dir_of "$cfg")
    if [ ! -f "$dir/field_scores.json" ]; then
        run "$cfg" "$out/infer_fields.stdout" || { rc=1; continue; }
        log "field scores"
        "$PY" -B "$HERE/../hyperparameter_sweep/field_scores.py" "$HERE/fields" "$j" >> "$out/field_scores.txt" 2>&1
    fi
    if [ -f "$dir/field_scores.json" ]; then
        if [ "$KEEP" = 1 ]; then log "rollouts kept in $dir"
        else n=$(find "$dir" -maxdepth 1 -name 'rollout_sample*.h5' | wc -l)
             find "$dir" -maxdepth 1 -name 'rollout_sample*.h5' -delete; log "deleted $n rollout files in $dir"; fi
    else
        log "no field_scores.json in $dir; rollouts kept"; rc=1
    fi
done
log "done rc=$rc"
exit $rc
