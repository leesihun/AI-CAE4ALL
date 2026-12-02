#!/usr/bin/env bash
# B300 round 16 (the aarl 3090 recipe, batch 6: the epoch budget 60/120/240/360 for hybrid and a
# Table 2 preview, hybrid/global/local at 120 epochs; three seeds each), node 135: see run_node.sh
# (order of work, overrides) and README.md (the jobs).
# WRITTEN BY make_sweep.py: 18 jobs over 15 slots on GPUs 0, 1, 2, 3, 4, 5, 6, 7, the card of job k at position k of GPUS.
# Per card at the start: 0: hybrid_e360_s42; 1: hybrid_e360_s43; 2: hybrid_e360_s44; 3: hybrid_e240_s42 + hybrid_e60_s42; 4: hybrid_e240_s43 + hybrid_e60_s43; 5: hybrid_e240_s44 + hybrid_e60_s44; 6: hybrid_e120_s42 + global_e120_s42 + local_e120_s42; 7: hybrid_e120_s43 + global_e120_s43 + local_e120_s43.
# Then, in the first slots that free up (a 60-epoch run's): hybrid_e120_s44, global_e120_s44, local_e120_s44.
# Each job gets 4 torch threads + 4 DataLoader workers. MPS is OFF (MPS=0 is not an override).
# The result: python configs/MeshGraphNets_Variational/hyperparameter_sweep/r16/brief.py (two lines to type back).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MPS=0 \
THREADS_PER_JOB="${THREADS_PER_JOB:-4}" \
GPUS="${GPUS:-0 1 2 3 4 5 6 7 3 4 5 6 7 6 7}" \
    bash "$HERE/run_node.sh" 135 "$@"
