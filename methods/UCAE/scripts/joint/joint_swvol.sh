#!/bin/bash
# joint_swvol.sh: on the PC, waits until the 620 SuperWing volume samples are fetched, checked (zmax) and packed
# (superwing_vol_fetch.log ends with "exit N"), then plan -> convert -> finalize -> compare -> slim.
# The comparison is only recorded: these values are known to differ from Ariadne's (see joint_missing_superwing_vol.py).
U=/c/Users/Lee/Desktop/Huni/AI-CAE4ALL/methods/UCAE/scripts/joint; L=/g/CAE_datasets/ariadne_raw/logs; d=superwing_vol
cd /c/tmp || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_AFFINITY=disabled CUDA_VISIBLE_DEVICES=-1
say() { echo "[$d] $* $(date '+%m-%d %T')"; }
until grep -q "^exit" $L/superwing_vol_fetch.log; do sleep 60; done
grep -q "^exit 0" $L/superwing_vol_fetch.log || { say FAILED fetch; tail -n 5 $L/superwing_vol_fetch.log; exit 1; }
say convert
for c in plan convert finalize; do
  python -I -X utf8 $U/joint_missing_superwing_vol.py convert $c --dataset $d || { say FAILED $c; exit 1; }
done
python -I -X utf8 $U/joint_norm.py compare G:/CAE_datasets/ariadne_joint $d | tee $L/cmp_$d.txt
python -I -X utf8 $U/joint_convert.py check $d
python -I -X utf8 $U/joint_convert.py slim $d && { touch $L/approx_$d; say DONE; } || say FAILED slim
