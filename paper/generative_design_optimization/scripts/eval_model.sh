#!/bin/bash
# eval_model.sh TAG MODELPATH  (run from /data/Lee/lee_scratch/mgn_ft on aarl, GPU 1)
# Inference of one checkpoint on: held-out 424 shapes (label mesh + MC h0.8/1.29/1.6) and the 26 verified
# designs (FEA-surface mesh test26, search MC mesh test26_mc); then per-shape scores.
set -u
TAG=$1; MP=$2
ROOT=/data/Lee/lee_scratch/mgn_ft; PY=/data/Lee/envs/mgn310/bin/python
OUT=$ROOT/output/eval/$TAG; mkdir -p $OUT
cd $ROOT/methods/MeshGraphNets
declare -A DS=([orig]=ex13_infer.h5 [mc0.8]=ex13_deepjeb_ver_infer_mc0.8.h5 [mc1.29]=ex13_deepjeb_ver_infer_mc1.29.h5
               [mc1.6]=ex13_deepjeb_ver_infer_mc1.6.h5 [test26]=test26.h5 [test26_mc]=test26_mc.h5)
for v in orig mc0.8 mc1.29 mc1.6 test26 test26_mc; do
  [ -n "$(ls $OUT/$v/infer/rollout_sample*_steps1.h5 2>/dev/null | head -1)" ] && { echo "skip $v"; continue; }
  sed -e "s#^mode .*#mode                             inference#" \
      -e "s#^modelpath .*#modelpath                        $MP#" \
      -e "s#^infer_dataset .*#infer_dataset                    ../../dataset/${DS[$v]}#" \
      -e "s#^log_file_dir .*#log_file_dir                     $OUT/$v/infer.log#" \
      -e "s#^inference_output_dir .*#inference_output_dir             $OUT/$v/infer#" \
      -e "/^init_modelpath/d" ft0_config.txt > $OUT/cfg_$v.txt
  mkdir -p $OUT/$v
  echo "$(date +%T) $TAG $v"
  CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 $PY MeshGraphNets_main.py --config $OUT/cfg_$v.txt > $OUT/$v/stdout.log 2>&1 || echo "FAIL $v"
done
cd $ROOT
D=$ROOT/dataset
$PY score_rows.py $TAG $OUT/heldout.csv orig=$D/ex13_infer.h5:$OUT/orig/infer   mc0.8=$D/ex13_deepjeb_ver_infer_mc0.8.h5:$OUT/mc0.8/infer mc1.29=$D/ex13_deepjeb_ver_infer_mc1.29.h5:$OUT/mc1.29/infer   mc1.6=$D/ex13_deepjeb_ver_infer_mc1.6.h5:$OUT/mc1.6/infer
for v in test26 test26_mc; do $PY score_roll.py $OUT/$v/infer $OUT/$v.csv; done
echo "$(date +%T) DONE $TAG"
