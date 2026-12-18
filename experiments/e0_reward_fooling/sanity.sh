#!/bin/bash
# lerobot-eval sanity: smolvla_libero on one LIBERO-Object task, 2 episodes.
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HOME=/workspace/physical-ai/hf_home
/root/physical-ai/envs/lerobot_py312/bin/lerobot-eval --policy.path=HuggingFaceVLA/smolvla_libero \
  --env.type=libero --env.task=libero_object --env.task_ids='[0]' --eval.batch_size=1 --eval.n_episodes=2 \
  --output_dir=/workspace/e0/sanity
