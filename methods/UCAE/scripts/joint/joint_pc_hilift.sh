#!/bin/bash
# joint_pc_hilift.sh <processes>: the PC's half of the HiLift volume cases (parts 0/8 to 3/8), density read too. Finished cases are
# skipped, a case that stopped half-way goes on; repeats until nothing is missing (at most 4 times).
U=C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/methods/UCAE/scripts/joint; L=/g/CAE_datasets/ariadne_raw/logs; n=${1:-8}; cd /c/tmp || exit 1
echo "start $(date '+%m-%d %T')"
for ((i = 0; i < n; i++)); do ( for t in 1 2 3 4; do
    OMP_NUM_THREADS=1 nice -n 15 python -I -X utf8 $U/joint_missing_hilift.py vol --out G:/CAE_datasets/ariadne_raw/hiliftaeroml_vol --part $((i % 4 + 8 * (i / 4)))/$((2 * n)); r=$?
    echo "part $i try $t exit $r $(date '+%m-%d %T')"; [ $r = 0 ] && break; done ) > $L/hilift_vol_pc2_$i.log 2>&1 & done; wait
echo "END OF HILIFT $(date '+%m-%d %T')"
