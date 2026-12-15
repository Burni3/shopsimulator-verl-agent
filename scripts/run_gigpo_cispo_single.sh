#!/usr/bin/env bash
# Strict 1-to-1 veRL reproduction of Slime R2 (`cispo_v2_credit_g8_vocab49k`):
# - Starting checkpoint: identical 49k SFT v2 (`sft_v2_clean_vocab49k_best_hf`)
# - Policy loss: CISPO (`clip_ratio_low=0.2, clip_ratio_high=0.28, loss_agg_mode=token-mean`)
# - Advantage: Phase-Decomposed + GiGPO Same-ASIN Turn-Level Credit Assignment
#   (`SHOP_CREDIT_PHASE_BLEND=0.70, SHOP_CREDIT_USE_STD=0`)
# - Rollout/optim: rl_500 (1 ep = 125 steps * batch 4 * group 8 = 4,000 rollouts),
#   lr=1e-6 constant, kl_loss_coef=0.0005 low_var_kl, weight_decay=0.1, betas=[0.9, 0.98]
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/content/pi-slime-work}"
REPO_ROOT="${REPO_ROOT:-/content/shopsimulator-verl-agent}"
[ -f "${WORK_ROOT}/env.sh" ] && source "${WORK_ROOT}/env.sh"
VERL_PYTHON="${VERL_PYTHON:-${MAMBA_ROOT_PREFIX:-${WORK_ROOT}/micromamba}/envs/slime/bin/python}"

MODEL_PATH="${MODEL_PATH:-${WORK_ROOT}/models/sft_v2_clean_vocab49k_best_hf}"
TRAIN_PARQUET="${TRAIN_PARQUET:-/content/verl_data/rl_single/train.parquet}"
VAL_PARQUET="${VAL_PARQUET:-/content/verl_data/rl_single/val.parquet}"
SAVE_DIR="${SAVE_DIR:-/content/verl_runs/r2_cispo_credit_g8_vocab49k}"
TOTAL_STEPS="${TOTAL_STEPS:-125}"
SAVE_FREQ="${SAVE_FREQ:-25}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"
ROLLOUT_N="${ROLLOUT_N:-8}"
PROMPT_LENGTH="${PROMPT_LENGTH:-1024}"
RESPONSE_LENGTH="${RESPONSE_LENGTH:-12288}"
MAX_TOK_PER_GPU="${MAX_TOK_PER_GPU:-16384}"
SGLANG_MEM="${SGLANG_MEM:-0.45}"
OFFLOAD="${OFFLOAD:-1}"
LR="${LR:-1e-6}"
KL_COEF="${KL_COEF:-0.0005}"
RESUME_MODE="${RESUME_MODE:-auto}"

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
export SHOP_MAX_TURNS="${SHOP_MAX_TURNS:-40}"
export SHOP_MAX_OBS_CHARS="${SHOP_MAX_OBS_CHARS:-0}"
export SHOP_ROLLOUT_TIMEOUT_SEC="${SHOP_ROLLOUT_TIMEOUT_SEC:-300}"
export SHOP_MAX_CONCURRENT_ROLLOUTS="${SHOP_MAX_CONCURRENT_ROLLOUTS:-18}"
export SHOP_CREDIT_PHASE_BLEND="${SHOP_CREDIT_PHASE_BLEND:-0.70}"
export SHOP_CREDIT_USE_STD="${SHOP_CREDIT_USE_STD:-0}"
export PI_BIN="${PI_BIN:-$(command -v pi)}"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

# Clean any leaked ShopSimulator sessions before launch
curl -sf -X POST "${SHOP_ENV_URL}" -H 'content-type: application/json' --data '{"action":"release_all"}' >/dev/null || true

"${VERL_PYTHON}" -m pi_verl_shop.main_ppo_gigpo \
  algorithm.adv_estimator=grpo \
  algorithm.norm_adv_by_std_in_grpo=false \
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
  actor_rollout_ref.model.use_fused_kernels=true \
  actor_rollout_ref.actor.use_fused_kernels=true \
  actor_rollout_ref.actor.policy_loss.loss_mode=cispo \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.optim.lr="${LR}" \
  actor_rollout_ref.actor.optim.lr_scheduler_type=constant \
  actor_rollout_ref.actor.optim.weight_decay=0.1 \
  actor_rollout_ref.actor.optim.betas='[0.9,0.98]' \
  actor_rollout_ref.actor.grad_clip=1.0 \
  actor_rollout_ref.actor.ppo_mini_batch_size="${TRAIN_BATCH_SIZE}" \
  actor_rollout_ref.actor.use_dynamic_bsz=true \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_TOK_PER_GPU}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef="${KL_COEF}" \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.fsdp_config.param_offload="${PARAM_OFFLOAD}" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="${OPTIM_OFFLOAD}" \
  actor_rollout_ref.actor.checkpoint.save_contents='["model","hf_model"]' \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${MAX_TOK_PER_GPU}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.fsdp_config.param_offload="${PARAM_OFFLOAD}" \
  actor_rollout_ref.rollout.name=sglang \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization="${SGLANG_MEM}" \
  actor_rollout_ref.rollout.prompt_length="${PROMPT_LENGTH}" \
  actor_rollout_ref.rollout.response_length="${RESPONSE_LENGTH}" \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${MAX_TOK_PER_GPU}" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.seed=42 \
  actor_rollout_ref.rollout.agent.default_agent_loop=pi_shop_single_turn \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="${REPO_ROOT}/configs/agent_loop_single.yaml" \
  actor_rollout_ref.rollout.agent.num_workers=1 \
  custom_reward_function.path="${REPO_ROOT}/pi_verl_shop/reward.py" \
  custom_reward_function.name=compute_score \
  trainer.critic_warmup=0 \
  trainer.logger='["console"]' \
  trainer.project_name="shopsimulator-verl-agent" \
  trainer.experiment_name="r2_cispo_credit_g8_vocab49k" \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.resume_mode="${RESUME_MODE}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.test_freq=-1 \
  trainer.val_before_train=false \
  trainer.total_training_steps="${TOTAL_STEPS}" \
  trainer.default_local_dir="${SAVE_DIR}" \
  2>&1 | tee -a "${SAVE_DIR}/train.log"
