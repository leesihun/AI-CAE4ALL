#!/bin/bash
# joint_pipe.sh <dataset> [order] [workers] [convert tasks]: on the server, one dataset from its public source to the
# training shards: index -> fetch -> pack -> convert -> compare with Ariadne's records -> slim copy.
# The raw file is deleted only if every channel is the SAME as in Ariadne's released records.
# joint_convert.py lets at most 2 converter processes run on the server at a time (JOINT_PROCS).
. /data/Lee/ucae_v1/code_joint/env.sh
cd /data/Lee/ucae_v1/joint_raw || exit 1
d=$1; o=${2:-num}; w=${3:-24}; n=${4:-2}; F=${FETCH:-$C/joint_fetch.py}
room() {              # before each step: wait (at most 12 h) until /data has 70 GB + $1 GB free and 50 GB of memory is available
  local f m i
  for i in $(seq 0 720); do
    f=$(df --output=avail -B1000000000 /data | tail -1)
    m=$(awk '/MemAvailable/{print int($2 / 1048576)}' /proc/meminfo)
    [ "$f" -ge $((70 + $1)) ] && [ "$m" -ge 50 ] && return 0
    [ $((i % 30)) = 0 ] && echo "[$d] WAITING: $f GB free on /data ($1 GB needed above the 70 GB floor), $m GB memory (50 needed) $(date +%T)"
    sleep 60
  done
  echo "[$d] STOP: waited 12 h"; exit 75
}
say() { echo "[$d] $* $(date +%T)"; }
if [ ! -f $JOINT_ROOT/$d/_COMPLETE ]; then
  room ${NEED:-50}
  say fetch; py $F index $d && py $F fetch $d --order $o --workers $w || { say "FAILED fetch"; exit 1; }
  src=$(ls $JOINT_RAW/$d/*.nc $JOINT_RAW/$d/*.hdf5 2>/dev/null | head -1)
  room 5
  if [ -z "$src" ]; then say pack; py $F pack $d --order $o --move || { say "FAILED pack"; exit 1; }; fi
  room 20
  py $C/joint_convert.py registry || exit 1
  say plan; py $C/joint_convert.py plan --dataset $d || { say "FAILED plan"; exit 1; }
  room 20
  say "convert with $n processes"; rc=0; pids=()
  for t in $(seq 0 $((n - 1))); do py $C/joint_convert.py convert --dataset $d --task $t --n-tasks $n > $L/conv_${d}_$t.log 2>&1 & pids+=($!); done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  [ $rc = 0 ] || { say "FAILED convert"; tail -n 3 $L/conv_${d}_*.log; exit 1; }
  py $C/joint_convert.py finalize --dataset $d || { say "FAILED finalize"; exit 1; }
fi
py $C/joint_norm.py compare $JOINT_ROOT $d | tee $L/cmp_$d.txt
py $C/joint_convert.py check $d
if grep -q DIFFERENT $L/cmp_$d.txt || ! grep -q SAME $L/cmp_$d.txt; then say "NOT THE SAME DATA, raw file kept"; exit 2; fi
rm -rf "$JOINT_RAW/$d"/*.nc "$JOINT_RAW/$d"/*.hdf5 "$JOINT_RAW/$d/parts"
[ -n "$RAWDIR" ] && rm -rf "${JOINT_RAW:?}/$RAWDIR"      # one-file-per-sample sources: the folder to delete after success
room 20
say slim; py $C/joint_convert.py slim $d && rm -rf "${JOINT_ROOT:?}/$d" && say "DONE" && du -sm $JOINT_SLIM/$d && df -h /data | tail -1
