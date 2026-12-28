#!/bin/bash
# joint_hilift_finish.sh: on the PC. Collects the HiLift volume cases that the server has finished (every 10 minutes) until all 620 are
# here, and at the same time makes the values equal to Ariadne's (units; density read where it was still from the gas law) in
# hiliftaeroml_vol_units. Then: count -> statistics -> Ariadne's converter -> comparison (only recorded: other random nodes than
# Ariadne's) -> slim copy in ariadne_joint_units_slim. Can be stopped and started again.
export MSYS_NO_PATHCONV=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_AFFINITY=disabled CUDA_VISIBLE_DEVICES=-1
set -o pipefail
P=C:/Users/Lee/Desktop/Huni/AI-CAE4ALL; U=$P/methods/UCAE/scripts/joint; A=G:/CAE_datasets/ariadne_raw; d=hiliftaeroml_vol
D=/g/CAE_datasets/ariadne_raw; L=$D/logs; R=/data/Lee/ucae_v1/joint_raw/$d; W=${1:-3}; J=G:/CAE_datasets/ariadne_joint_units
N='^hiliftaeroml_geo_LHC[0-9]+_AoA_[0-9]+\.h5$'; cd /c/tmp || exit 1
say() { echo "[$d] $* $(date '+%m-%d %T')"; }
n() { ls "$D/$1" 2>/dev/null | grep -cE "$N"; }
copy() { python -X utf8 $U/joint_pull.py $R $A/$d --match 'hiliftaeroml_geo_LHC[0-9]+_AoA_[0-9]+\.h5' --workers 8; }
units() { local p=(); for ((i = 0; i < W; i++)); do nice -n 15 python -I -u -X utf8 $U/joint_hilift_units.py density --src $A/$d --out $A/${d}_units --part $i/$W >> $L/hl_vol_units_$i.log 2>&1 & p+=($!); done
    local r=0; for q in "${p[@]}"; do wait $q || r=1; done; return $r; }
until [ "$(n ${d}_units)" -ge 620 ]; do
    [ "$(n $d)" -ge 620 ] || copy; units || say "a unit correction failed, will be repeated"
    say "$(n $d) cases here, $(n ${d}_units) corrected"; [ "$(n ${d}_units)" -ge 620 ] || sleep 600; done
[ "$(n ${d}_units)" = 620 ] || { say FAILED count; exit 1; }
python -I -X utf8 $U/joint_missing_hilift.py stats --out $A/${d}_units --config $P/dataset/foundation_model/_ariadne_repo/weights/config.json || { say FAILED stats; exit 1; }
nice -n 10 python -I -X utf8 $U/joint_missing_hilift.py shards --data $d --out $A/${d}_units --joint $J || { say FAILED shards; exit 1; }
python -I -X utf8 $U/joint_norm.py compare $J $d | tee $L/cmp_$d.txt
say DONE
