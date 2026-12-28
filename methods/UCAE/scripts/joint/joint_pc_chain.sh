#!/bin/bash
# joint_pc_chain.sh fetch|convert <dataset ...>: on the PC, sources on Hugging Face. Two lanes run side by side:
# `fetch` downloads one set after the other, `convert` waits for each set and turns it into the shards (joint_local.sh).
# Raw files are kept; a set counts as done only if every channel is the SAME as in Ariadne's released records.
U=/c/Users/Lee/Desktop/Huni/AI-CAE4ALL/methods/UCAE/scripts/joint; R=/g/CAE_datasets/ariadne_raw; L=$R/logs
cd /c/tmp || exit 1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
py() { python -I -X utf8 "$@"; }
say() { echo "[$1] ${*:2} $(date '+%m-%d %T')"; }
prog() { case $1 in superwing|emmi_wing_*|well_tgc64) echo joint_fetch_hf.py ;; *) echo joint_fetch.py ;; esac; }
lane=$1; shift
for d in "$@"; do
  p=$U/$(prog $d)
  if [ $lane = fetch ]; then
    [ -f $L/fetched_$d ] && continue
    say $d fetch
    for try in 1 2 3 4 5; do
      if py $p index $d && py $p fetch $d --order num --workers 12; then touch $L/fetched_$d; say $d fetched; break; fi
      say $d "fetch failed, try $try"; sleep 120
    done
  else
    [ -f $L/same_$d ] && continue
    while [ ! -f $L/fetched_$d ]; do sleep 30; done
    say $d pack
    ls $R/$d/*.nc > /dev/null 2>&1 || py $p pack $d --order num --move || { say $d FAILED pack; continue; }
    bash $U/joint_local.sh $d 2 || { say $d FAILED convert; continue; }
    if grep -q DIFFERENT $L/cmp_$d.txt || ! grep -q SAME $L/cmp_$d.txt; then say $d NOT THE SAME DATA; continue; fi
    touch $L/same_$d; say $d DONE
  fi
done
say $lane end of lane
