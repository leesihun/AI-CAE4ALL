#!/bin/bash
# joint_dml_vol.sh <first part> [python] : DrivAerML volume runs, parts <first>..<first+3> of 8 (PC 0, server 4). Finished runs are
# skipped; a process that fails starts again (at most 6 times).
k0=${1:?first part}; PY=${2:-python}; SRC=$(cd "$(dirname "$0")" && pwd)
if [ -d /data/Lee ]; then . /data/Lee/ucae_v1/code_joint/env.sh; L=$JOINT_RAW/logs; NICE=15; else L=/g/CAE_datasets/ariadne_raw/logs; SRC=C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/methods/UCAE/scripts/joint; NICE=10; fi
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
echo "start $(date)"
for i in 0 1 2 3; do ( for t in 1 2 3 4 5 6; do
    nice -n $NICE $PY -I -B -u -X utf8 $SRC/joint_missing_heldout.py fetch drivaerml_vol --part $((k0 + i))/8 --conn 8; r=$?
    echo "part $((k0 + i)) try $t exit $r $(date)"; [ $r = 0 ] && break; sleep 60; done ) > $L/dml_vol_$((k0 + i)).log 2>&1 & done; wait; echo "END OF DML $(date)"
