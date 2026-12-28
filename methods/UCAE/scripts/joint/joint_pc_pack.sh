#!/bin/bash
# joint_pc_pack.sh: on the PC, waits for the 20 training sets and writes them into ONE file for the B300 nodes, checks every
# array (checksums, and byte by byte against the folders) and rebuilds the bundle in output/b300_ucae.
# Not in the file: hiliftaeroml_vol (still downloading, added for the final run) and shift_crash (needs the user's access).
set -o pipefail
U=C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/methods/UCAE/scripts/joint; R=G:/CAE_datasets/ariadne_slim; L=/g/CAE_datasets/ariadne_raw/logs
O=G:/CAE_datasets/ariadne_pack/ucae_data.h5; cd /c/tmp || exit 1
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
SETS="riemann2d ieu2d_gauss awa2d_layer awa2d_csin pdebench_cns2d shear3d gencfd_tg3d gencfd_cloudshock3d well_tgc64 olbc_sqh_linear olbc_sqh_rubber airfrans gaot_naca2412 nasa_crm drivaernet superwing emmi_wing_surf hiliftaeroml_surf emmi_wing_vol superwing_vol"
for d in $SETS; do                                 # the older sets have no marker file: their folder was finished before
  case $d in ieu2d_gauss|riemann2d|pdebench_cns2d|shear3d|gencfd_*|well_tgc64|superwing|emmi_wing_*|superwing_vol)
    until [ -f $L/same_$d ] || [ -f $L/approx_$d ]; do sleep 60; done ;; esac
  [ -f $R/$d/_COMPLETE ] || { echo "$d is not complete"; exit 1; }
done
echo "all 20 sets are there $(date '+%m-%d %T')"
rm -f $O.partial
python -X utf8 $U/joint_store.py pack $O $SETS --root $R | tail -n 25 || exit 1
[ -f $O ] || { echo FAILED pack; exit 1; }
python -X utf8 $U/joint_store.py verify $O --workers 6 | tail -n 3 || echo "FAILED verify"
python -X utf8 $U/joint_store.py compare $O --root $R | tail -n 3 || echo "FAILED compare"
python -X utf8 $U/b300/make_bundle.py --data $O | tail -n 5
ls -la $O; echo "PACK END $(date '+%m-%d %T')"
