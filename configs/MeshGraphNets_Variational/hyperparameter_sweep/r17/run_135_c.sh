#!/usr/bin/env bash
# B300 round 17, lane c (the posterior encoder's fields of r16 hybrid_e120 x3, forward only), node 135,
# beside lanes a and b: see run_node.sh and README.md.
# WRITTEN BY make_sweep.py: 3 jobs on GPUs 5, 6, 7, one each. MPS is OFF.
# The result: python configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/brief.py (every lane together).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LANE=c \
MPS=0 \
THREADS_PER_JOB="${THREADS_PER_JOB:-3}" \
GPUS="${GPUS:-5 6 7}" \
    bash "$HERE/run_node.sh" 135 "$@"
