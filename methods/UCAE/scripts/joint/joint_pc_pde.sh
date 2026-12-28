#!/bin/bash
# joint_pc_pde.sh: pdebench_cns2d from the public mirror (joint_missing_pde.py): fetch -> zmax -> pack -> shards -> SAME check -> slim
U=/c/Users/Lee/Desktop/Huni/AI-CAE4ALL/methods/UCAE/scripts/joint; L=/g/CAE_datasets/ariadne_raw/logs; d=pdebench_cns2d
cd /c/tmp || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_AFFINITY=disabled CUDA_VISIBLE_DEVICES=-1
py() { python -I -X utf8 "$@"; }
say() { echo "[$d] $* $(date '+%m-%d %T')"; }
P=$U/joint_missing_pde.py
if [ ! -f $L/fetched_$d ]; then
  ok=0
  for try in 1 2 3 4 5; do
    say fetch, try $try
    if py $P index $d && py $P fetch $d --workers 8; then ok=1; break; fi
    [ $try -lt 5 ] && sleep 60
  done
  [ $ok = 1 ] || { say FAILED fetch; exit 1; }
  touch $L/fetched_$d; say fetched
fi
py $P zmax || say zmax reported a problem
py $P pack $d --move || { say FAILED pack; exit 1; }
bash $U/joint_local.sh $d 2 || { say FAILED convert; exit 1; }
if grep -q DIFFERENT $L/cmp_$d.txt || ! grep -q SAME $L/cmp_$d.txt; then say NOT THE SAME DATA; exit 1; fi
touch $L/same_$d; say DONE
