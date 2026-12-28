#!/bin/bash
# joint_after_fetch.sh surf|swvol: waits for the running unit correction (HiLift surface) or download (SuperWing volume), then
# Ariadne's converter -> comparison with the released centre, scale and zmax -> counts -> slim copy. Stops at the first error.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_AFFINITY=disabled CUDA_VISIBLE_DEVICES=-1
set -o pipefail; cd /c/tmp || exit 1
U=C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/methods/UCAE/scripts/joint; A=G:/CAE_datasets/ariadne_raw; py="nice -n 10 python -I -u -X utf8"
step() { echo "== $* $(date '+%T')"; "$@" || { echo "FAILED: $*"; exit 1; }; }
case $1 in
surf)
  n=0; until [ $n -ge 620 ]; do n=$(ls $A/hiliftaeroml_surf_units | grep -c '^hiliftaeroml_geo_.*\.h5$'); [ $n -ge 620 ] || sleep 20; done
  sleep 15; ls $A/hiliftaeroml_surf_units | grep -v '^hiliftaeroml_geo_LHC[0-9]*_AoA_[0-9]*\.h5$'       # leftovers would show here
  step $py $U/joint_missing_hilift.py shards --data hiliftaeroml_surf --out $A/hiliftaeroml_surf_units --joint G:/CAE_datasets/ariadne_joint_units
  step $py $U/joint_norm.py compare G:/CAE_datasets/ariadne_joint_units hiliftaeroml_surf;;
swvol)
  until grep -q "samples, .* GB in .* failed" $A/logs/swvol_fix_fetch.log; do sleep 20; done
  grep "samples, .* GB in .* failed" $A/logs/swvol_fix_fetch.log
  F=$U/joint_fix_superwing_vol.py; export JOINT_ROOT=$A/superwing_vol_try/joint JOINT_SLIM=$A/superwing_vol_try/slim
  step $py $F fetch --workers 4 --splits train,test,val                  # finds nothing to do when all are here
  step $py $F zmax; step $py $F pack
  step $py $F convert plan --dataset superwing_vol
  step $py $F convert convert --dataset superwing_vol
  step $py $F convert finalize --dataset superwing_vol
  step $py $U/joint_norm.py compare $JOINT_ROOT superwing_vol
  step $py $U/joint_convert.py check superwing_vol; step $py $U/joint_convert.py slim superwing_vol;;
esac
echo "DONE $1 $(date '+%T')"
