#!/usr/bin/env bash
# B300 round 18 (HI-MGN-V paper: EllipseFlow x {HI-MGN det, LDGN, SAR, HI-MGN-V hybrid} x 3 seeds,
# plus the Shell rows of rounds 16-17 where their results are missing), node 135: see run_node.sh
# (order of work, overrides) and README.md (the jobs).
# WRITTEN BY make_sweep.py: 48 jobs over 32 slots (4 per card) on GPUs 0, 1, 2, 3, 4, 5, 6, 7.
# Per card at the start: 0: eflow_hybrid_s42 + eflow_sar_s44 + himgn_det_s43 + fields_hybrid_e120_s42; 1: eflow_himgn_det_s42 + eflow_ldgn_s44 + himgn_det_s44 + fields_hybrid_e120_s43; 2: eflow_sar_s42 + hybrid_e120_s42 + sar_s42 + fields_hybrid_e120_s44; 3: eflow_ldgn_s42 + eflow_hybrid_s43 + sar_s43 + fields_himgn_det_s42; 4: eflow_himgn_det_s43 + hybrid_e120_s43 + sar_s44 + fields_himgn_det_s43; 5: eflow_sar_s43 + hybrid_e120_s44 + ldgn_s42 + fields_himgn_det_s44; 6: eflow_ldgn_s43 + eflow_hybrid_s44 + ldgn_s43 + fields_sar_s42; 7: eflow_himgn_det_s44 + himgn_det_s42 + ldgn_s44 + fields_sar_s43.
# Then, in the first slots that free up: the rest of jobs.txt in order (skipped when already done).
# Each job gets 2 torch threads. MPS is OFF.
# The result: python configs/MeshGraphNets_Variational/hyperparameter_sweep/r18/brief.py (the lines to type back).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MPS=0 \
THREADS_PER_JOB="${THREADS_PER_JOB:-2}" \
GPUS="${GPUS:-0 1 2 3 3 4 5 6 6 7 0 1 2 4 5 7 0 1 2 3 4 5 6 7 0 1 2 3 4 5 6 7}" \
    bash "$HERE/run_node.sh" 135 "$@"
