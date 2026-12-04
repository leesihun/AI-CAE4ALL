#!/usr/bin/env bash
# B300 round 17, lane b (field scores of r16 e120 / noprior / himgn_det, SAR and LDGN x3 with their
# field scores), node 135, beside lane a (run_135.sh): see run_node.sh and README.md.
# WRITTEN BY make_sweep.py: 27 jobs over 20 slots on GPUs 3, 4, 5, 6, 7 (4 each),
# the rest queued. fields_himgn_det_* waits for lane a's det training, fields_sar/ldgn_* for lane b's.
# Each job gets 3 torch threads. MPS is OFF.
# The result: python configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/brief.py (lane a and b together).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LANE=b \
MPS=0 \
THREADS_PER_JOB="${THREADS_PER_JOB:-3}" \
GPUS="${GPUS:-3 4 5 6 7 3 4 5 6 7 3 4 5 6 7 3 4 5 6 7}" \
    bash "$HERE/run_node.sh" 135 "$@"
