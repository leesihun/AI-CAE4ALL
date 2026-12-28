#!/bin/bash
# joint_local.sh <dataset> [tasks] [norm json]: on the PC, one dataset whose raw files are complete:
# plan -> convert -> finalize -> compare with Ariadne's records -> slim copy.
# norm json: Ariadne's released center / scale (needed where our point order inside a sample differs from Ariadne's).
U=/c/Users/Lee/Desktop/Huni/AI-CAE4ALL/methods/UCAE/scripts/joint; L=/g/CAE_datasets/ariadne_raw/logs
cd /c/tmp || exit 1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
d=$1; n=${2:-1}; py() { python -I -X utf8 "$@"; }
if [ ! -f /g/CAE_datasets/ariadne_joint/$d/_COMPLETE ]; then
  py $U/joint_convert.py plan --dataset $d || exit 1
  rc=0; pids=()
  for t in $(seq 0 $((n - 1))); do py $U/joint_convert.py convert --dataset $d --task $t --n-tasks $n > $L/conv_${d}_$t.log 2>&1 & pids+=($!); done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  [ $rc = 0 ] || { echo "[$d] FAILED convert"; tail -n 5 $L/conv_${d}_*.log; exit 1; }
  py $U/joint_convert.py finalize --dataset $d ${3:+--norm-from $3} || exit 1
fi
py $U/joint_norm.py compare G:/CAE_datasets/ariadne_joint $d | tee $L/cmp_$d.txt
grep -q DIFFERENT $L/cmp_$d.txt && { echo "[$d] FAILED: not the same data as Ariadne"; exit 1; }
py $U/joint_convert.py check $d
py $U/joint_convert.py slim $d && echo "[$d] slim done"
