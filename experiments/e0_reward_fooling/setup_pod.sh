#!/bin/bash
# Run ON the pod (via pod_agent). Reuses the repo's RunPod LIBERO+LeRobot bootstrap, then adds reward-model extras.
set -eu
export WORK_ROOT=/workspace/physical-ai PROJECT_DIR=/workspace/physical-ai/physical_ai_agent LEROBOT_REF=main MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sh $PROJECT_DIR/scripts/install/recipes/bootstrap_runpod_libero_smolvla_env.sh
PY=/root/physical-ai/envs/lerobot_py312/bin/python
$PY -m pip install -e "$WORK_ROOT/vendor/lerobot[robometer,topreward]" --constraint $WORK_ROOT/torch-cu124-constraints.txt || \
$PY -m pip install -e "$WORK_ROOT/vendor/lerobot[robometer,topreward]"
$PY -m pip uninstall -y torchaudio >/dev/null 2>&1 || true
$PY -c "import torch,lerobot;print('torch',torch.__version__,torch.cuda.is_available(),'lerobot',lerobot.__version__)"
$PY -c "from lerobot.rewards.robometer import RobometerRewardModel; from lerobot.rewards.topreward import TOPRewardModel; print('reward imports ok')"
