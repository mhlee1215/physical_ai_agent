#!/bin/bash
# E1 stage 3: policy B, seeds 1..15 for inits 0..4 of 20 (suite,task) pairs; seed 0 is copied from stage 1. Ordered init-outer so truncation stays balanced.
OUT=${1:-/workspace/e1/stage3}; P=${2:-9}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HOME=/workspace/physical-ai/hf_home LIBERO_CONFIG_PATH=/root/.libero OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=/workspace/physical-ai/physical_ai_agent/experiments/e0_reward_fooling; cd $D; export PYTHONPATH=$D
PY=/root/physical-ai/envs/lerobot_py312/bin/python
mkdir -p $OUT/logs $OUT/episodes
for i in 0 1 2 3 4; do for s in libero_spatial libero_object libero_goal libero_10; do for t in 0 2 4 6 8; do
  d=/workspace/e1/stage1/episodes/${s}_t${t}_i0${i}_s0_pB; [ -d $d ] && [ ! -d $OUT/episodes/$(basename $d) ] && cp -r $d $OUT/episodes/
  echo "$s $t $i"; done; done; done | \
 xargs -P $P -L 1 bash -c 's=$0; t=$1; i=$2; '$PY' record.py --out '$OUT' --suite $s --task-idx $t --policy B --noise 0.1 --n-init 1 --init-start $i --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 > '$OUT'/logs/B_${s}_${t}_$i.log 2>&1; echo "DONE $s $t $i rc=$?" >> '$OUT'/jobs_done.txt'
echo ALL_DONE >> $OUT/jobs_done.txt
