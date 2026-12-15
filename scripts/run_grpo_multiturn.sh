#!/usr/bin/env bash
# Scheme 2 (Multi-Turn User-Interactive): veRL online GRPO with SGLang async rollout
# + PiShopMultiTurnUserAgentLoop + ShopperServer + ShopSimulator.
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/content/pi-slime-work}"
REPO_ROOT="${REPO_ROOT:-/content/shopsimulator-verl-agent}"
[ -f "${WORK_ROOT}/env.sh" ] && source "${WORK_ROOT}/env.sh"
VERL_PYTHON="${VERL_PYTHON:-${MAMBA_ROOT_PREFIX:-${WORK_ROOT}/micromamba}/envs/slime/bin/python}"

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to Multi-Turn SFT HuggingFace checkpoint}"
TRAIN_PARQUET="${TRAIN_PARQUET:?set TRAIN_PARQUET}"
VAL_PARQUET="${VAL_PARQUET:?set VAL_PARQUET}"
SAVE_DIR="${SAVE_DIR:?set SAVE_DIR}"
TOTAL_STEPS="${TOTAL_STEPS:-5}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"
ROLLOUT_N="${ROLLOUT_N:-4}"
PROMPT_LENGTH="${PROMPT_LENGTH:-1024}"
RESPONSE_LENGTH="${RESPONSE_LENGTH:-6144}"
SGLANG_MEM="${SGLANG_MEM:-0.45}"
OFFLOAD="${OFFLOAD:-1}"
LR="${LR:-1e-6}"

if [ "${OFFLOAD}" = "0" ]; then
  PARAM_OFFLOAD=false
  OPTIM_OFFLOAD=false
else
  PARAM_OFFLOAD=true
  OPTIM_OFFLOAD=true
fi

mkdir -p "${SAVE_DIR}"
SLIME_ENV="$(dirname "$(dirname "${VERL_PYTHON}")")"
export CUDA_HOME="${CUDA_HOME:-${SLIME_ENV}}"
export PATH="${SLIME_ENV}/bin:${PATH}"
export LD_LIBRARY_PATH="${SLIME_ENV}/lib:${LD_LIBRARY_PATH:-/usr/local/cuda/lib64}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export SHOP_ENV_URL="${SHOP_ENV_URL:-http://127.0.0.1:5000/api/shop_agent}"
export SHOPPER_URL="${SHOPPER_URL:-http://127.0.0.1:5001/api/shopper}"
export SHOP_MAX_TURNS="${SHOP_MAX_TURNS:-24}"
export SHOP_MAX_SHOPPER_TURNS="${SHOP_MAX_SHOPPER_TURNS:-8}"
export SHOP_MAX_OBS_CHARS="${SHOP_MAX_OBS_CHARS:-1800}"
export SHOP_ROLLOUT_TIMEOUT_SEC="${SHOP_ROLLOUT_TIMEOUT_SEC:-300}"
export PI_BIN="${PI_BIN:-$(command -v pi)}"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

"${VERL_PYTHON}" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=false \
  data.train_files="${TRAIN_PARQUET}" \
  data.val_files="${VAL_PARQUET}" \
  data.train_batch_size="${TRAIN_BATCH_SIZE}" \
  data.val_batch_size="${TRAIN_BATCH_SIZE}" \
  data.max_prompt_length="${PROMPT_LENGTH}" \
  data.max_response_length="${RESPONSE_LENGTH}" \
  data.filter_overlong_prompts=true \
  data.truncation=error \
  data.return_raw_chat=true \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.trust_remote_code=true \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.model.use_remove_padding=false \
  actor_rollout_ref.actor.optim.lr="${LR}" \
  actor_rollout_ref.actor.ppo_mini_batch_size="${TRAIN_BATCH_SIZE}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.fsdp_config.param_offload="${PARAM_OFFLOAD}" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="${OPTIM_OFFLOAD}" \
  actor_rollout_ref.actor.checkpoint.save_contents='["model","hf_model"]' \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.fsdp_config.param_offload="${PARAM_OFFLOAD}" \
  actor_rollout_ref.rollout.name=sglang \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization="${SGLANG_MEM}" \
  actor_rollout_ref.rollout.prompt_length="${PROMPT_LENGTH}" \
  actor_rollout_ref.rollout.response_length="${RESPONSE_LENGTH}" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.agent.default_agent_loop=pi_shop_multi_turn_user \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="${REPO_ROOT}/configs/agent_loop_multiturn.yaml" \
  actor_rollout_ref.rollout.agent.num_workers=1 \
  custom_reward_function.path="${REPO_ROOT}/pi_verl_shop/reward.py" \
  custom_reward_function.name=compute_score \
  trainer.critic_warmup=0 \
  trainer.logger='["console"]' \
  trainer.project_name="shopsimulator-verl-agent" \
  trainer.experiment_name="grpo_multi_turn_user" \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.save_freq="${SAVE_FREQ:-${TOTAL_STEPS}}" \
  trainer.test_freq=-1 \
  trainer.val_before_train=false \
  trainer.total_training_steps="${TOTAL_STEPS}" \
  trainer.default_local_dir="${SAVE_DIR}" \
  2>&1 | tee "${SAVE_DIR}/train.log"
