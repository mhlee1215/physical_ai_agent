#!/bin/bash
# E2: policy A + noise 0.05, libero_10 tasks 0,2,6, inits 0-7, seeds 0-15 (two 8-seed halves per job for balance). Init-outer order.
OUT=${1:-/workspace/e1/e2}; P=${2:-9}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HOME=/workspace/physical-ai/hf_home LIBERO_CONFIG_PATH=/root/.libero OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=/workspace/physical-ai/physical_ai_agent/experiments/e0_reward_fooling; cd $D; export PYTHONPATH=$D
PY=/root/physical-ai/envs/lerobot_py312/bin/python
mkdir -p $OUT/logs
for i in 0 1 2 3 4 5 6 7; do for t in 0 2 6; do for h in "0 1 2 3 4 5 6 7" "8 9 10 11 12 13 14 15"; do echo "$t $i $h"; done; done; done | \
 xargs -P $P -L 1 bash -c 't=$0; i=$1; shift; '$PY' record.py --out '$OUT' --suite libero_10 --task-idx $t --policy A --noise 0.05 --n-init 1 --init-start $i --seeds "$@" > '$OUT'/logs/A_${t}_${i}_$1.log 2>&1; echo "DONE $t $i $1 rc=$?" >> '$OUT'/jobs_done.txt'
echo ALL_DONE >> $OUT/jobs_done.txt
