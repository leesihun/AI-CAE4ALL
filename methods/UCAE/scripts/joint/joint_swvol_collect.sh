#!/bin/bash
# joint_swvol_collect.sh: collects the SuperWing volume samples that the server fetches until all 620 are here (or both server parts have
# ended), fetches what is still missing, then zmax and pack. "exit 0" at the end of the log starts joint_swvol.sh.
export MSYS_NO_PATHCONV=1 OMP_NUM_THREADS=1 KMP_AFFINITY=disabled
U=C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/methods/UCAE/scripts/joint; S=$U/joint_missing_superwing_vol.py; A=G:/CAE_datasets/ariadne_raw/superwing_vol
R=/data/Lee/ucae_v1/joint_raw; cd /c/tmp || exit 1
here() { ls /g/CAE_datasets/ariadne_raw/superwing_vol | grep -cE '^superwing_[0-9]{5}\.h5$'; }
while :; do
  e=$(timeout 60 ssh -o BatchMode=yes root@100.91.92.59 "cat $R/logs/swvol_fetch.log $R/logs/swvol_fetch2.log | grep -cE '^END'" | tr -d '\r')      # before the copy
  python -X utf8 $U/joint_pull.py $R/superwing_vol $A --match 'superwing_[0-9]{5}\.h5' --workers 24; r=$?
  n=$(here); echo "$n of 620 here, server parts ended: ${e:-?} $(date +%T)"
  [ "$n" -ge 620 ] && break; [ $r = 0 ] && [ "${e:-0}" = 2 ] && break
  sleep 60
done
for k in 1 2 3; do python -I -X utf8 $S fetch --workers 6 && break; done        # anything still missing or damaged
python -I -X utf8 $S zmax && python -I -X utf8 $S pack; echo "exit $?"
