#!/usr/bin/env bash
# B300 round 19, node 135: Shell (ex3) x {HI-MGN-V hybrid, HI-MGN det, SAR, LDGN} x 3 seeds, the Shell HI-MGN-V
# ablation (local, global, kl) and epoch rows (60, 240, 360 epochs) x 3 seeds, their
# whole-field / prior-free (noprior) / posterior (post) inference + the low-priority
# HI-MGN-V recipe sweep (hs_*, EllipseFlow and Wing).
# All trained on 100 % of the training files; the other node runs the rest (jobs.txt column 1).
# See run_node.sh (order of work, overrides) and README.md (the jobs).
# WRITTEN BY make_sweep.py: 93 jobs over 24 slots (3 per card) on GPUs 0, 1, 2, 3, 4, 5, 6, 7.
# Per card at the start: 0: shell_sar_s42 + shell_hybrid_s44 + shell_hybrid_e240_s43; 1: shell_sar_s43 + shell_himgn_det_s42 + shell_hybrid_e240_s44; 2: shell_sar_s44 + shell_himgn_det_s43 + shell_local_s42; 3: shell_ldgn_s42 + shell_himgn_det_s44 + shell_local_s43; 4: shell_ldgn_s43 + shell_hybrid_e360_s42 + shell_local_s44; 5: shell_ldgn_s44 + shell_hybrid_e360_s43 + shell_global_s42; 6: shell_hybrid_s42 + shell_hybrid_e360_s44 + shell_global_s43; 7: shell_hybrid_s43 + shell_hybrid_e240_s42 + shell_global_s44.
# Then, in the slots that free up: the rest of this node's jobs.txt rows in order (skipped when done;
# an inference-only Shell row runs right after its training, in that slot).
# Every generated field is kept (KEEP_ROLLOUTS=1; KEEP_ROLLOUTS=0 deletes them once scored).
# Data on this node (dataset/probabilistic/): ex3_shell_buckling.h5, ex3_shell_buckling_infer.h5, ex4_ellipseflow.h5, ex4_ellipseflow_infer.h5, ex5_wing.h5, ex5_wing_infer.h5.
# Each job gets 2 torch threads. MPS is OFF.
# The result: python configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/brief.py 135 (the lines to type back).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MPS=0 \
THREADS_PER_JOB="${THREADS_PER_JOB:-2}" \
GPUS="${GPUS:-0 1 2 3 4 5 6 7 0 1 2 3 4 5 6 7 0 1 2 3 4 5 6 7}" \
    bash "$HERE/run_node.sh" 135 "$@"
