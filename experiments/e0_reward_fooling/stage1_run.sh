#!/bin/bash
# E1 stage 1 on the pod: 3 policies x 4 suites x 5 tasks x 10 inits, P workers in parallel. Usage: stage1_run.sh OUT P
OUT=${1:-/workspace/e1/stage1}; P=${2:-8}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HOME=/workspace/physical-ai/hf_home LIBERO_CONFIG_PATH=/root/.libero
D=/workspace/physical-ai/physical_ai_agent/experiments/e0_reward_fooling; cd $D; export PYTHONPATH=$D
PY=/root/physical-ai/envs/lerobot_py312/bin/python
mkdir -p $OUT/logs
for p in A B C; do for s in libero_spatial libero_object libero_goal libero_10; do for t in 0 2 4 6 8; do echo "$p $s $t"; done; done; done | \
 xargs -P $P -L 1 bash -c 'p=$0; s=$1; t=$2; n=0; [ "$p" = B ] && n=0.1; [ "$p" = C ] && n=0.3; '$PY' record.py --out '$OUT' --suite $s --task-idx $t --policy $p --noise $n --n-init 10 --seeds 0 > '$OUT'/logs/${p}_${s}_${t}.log 2>&1; echo "DONE $p $s $t rc=$?" >> '$OUT'/jobs_done.txt'
echo ALL_DONE >> $OUT/jobs_done.txt
