#!/bin/bash
# joint_upload_queue.sh <dataset ...>: PC -> server, one finished set after the other. Waits for the marker of each set
# (same_* or approx_*, written after its slim copy). Can be stopped and started again: complete files are not sent twice.
export MSYS_NO_PATHCONV=1; H=root@100.91.92.59; R=/data/Lee/ucae_v1/joint_data; S=/g/CAE_datasets/ariadne_slim; L=/g/CAE_datasets/ariadne_raw/logs
cd /c/tmp || exit 1
there() { timeout 60 ssh -o BatchMode=yes $H "test -f $R/$1/_COMPLETE"; }
if [ -n "$AFTER" ]; then until there $AFTER; do sleep 120; done; fi            # another queue runs until this set is there
for d in "$@"; do
  until [ -f $L/same_$d ] || [ -f $L/approx_$d ]; do sleep 60; done
  free=$(timeout 60 ssh -o BatchMode=yes $H "df --output=avail -B1000000000 /data | tail -1" | tr -d ' \r'); need=$(( $(du -sm $S/$d | cut -f1) / 1000 + 75 ))
  [ "${free:-0}" -ge $need ] || { echo "[$d] only ${free:-?} GB free on the server, $need needed: stop"; exit 1; }
  for t in 1 2 3; do
    python -X utf8 C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/methods/UCAE/scripts/joint/joint_upload.py G:/CAE_datasets/ariadne_slim/$d $R/$d --workers 6 2>&1 | tail -n 3
    there $d && break; echo "[$d] not complete, try $t"; sleep 60
  done
  there $d && echo "[$d] on the server $(date '+%m-%d %T')" || echo "[$d] FAILED upload"
done
echo "end of the upload queue"
