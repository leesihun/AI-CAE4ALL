#!/usr/bin/env bash
# B300 round 17 (r16 hybrid_e120 prior ablation, HI-MGN deterministic x3 + ensemble, SDFFlow fullres
# 256 vs 1024 tokens x3), node 135: see run_node.sh (order of work, overrides) and README.md (the jobs).
# WRITTEN BY make_sweep.py: 12 jobs over 11 slots on GPUs 0, 1, 2, 3, 4, 5, 6, 7, the card of job k at position k of GPUS.
# Per card at the start: 0: noprior_s42; 1: noprior_s43; 2: noprior_s44; 3: sdf_t1024_s42 + himgn_det_s42; 4: sdf_t1024_s43 + himgn_det_s43; 5: sdf_t1024_s44 + himgn_det_s44; 6: sdf_t256_s42; 7: sdf_t256_s43.
# Then, in the first slots that free up: sdf_t256_s44
# Each job gets 6 torch threads. MPS is OFF.
# The result: python configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/brief.py (two lines to type back).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MPS=0 \
THREADS_PER_JOB="${THREADS_PER_JOB:-6}" \
GPUS="${GPUS:-0 1 2 3 4 5 3 4 5 6 7}" \
    bash "$HERE/run_node.sh" 135 "$@"
