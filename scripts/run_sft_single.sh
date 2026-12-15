#!/usr/bin/env bash
# Scheme 1 (Single-Turn): veRL 0.10 FSDP SFT on prepared ShopSimulator tool trajectories.
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/content/pi-slime-work}"
REPO_ROOT="${REPO_ROOT:-/content/shopsimulator-verl-agent}"
[ -f "${WORK_ROOT}/env.sh" ] && source "${WORK_ROOT}/env.sh"
VERL_PYTHON="${VERL_PYTHON:-${MAMBA_ROOT_PREFIX:-${WORK_ROOT}/micromamba}/envs/slime/bin/python}"
TORCHRUN_BIN="$(dirname "${VERL_PYTHON}")/torchrun"

MODEL_PATH="${MODEL_PATH:-${WORK_ROOT}/models/Qwen3.5-2B}"
TRAIN_PARQUET="${TRAIN_PARQUET:?set TRAIN_PARQUET}"
VAL_PARQUET="${VAL_PARQUET:?set VAL_PARQUET}"
SAVE_DIR="${SAVE_DIR:?set SAVE_DIR}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
MAX_LENGTH="${MAX_LENGTH:-8192}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
LR="${LR:-2e-5}"
LORA_RANK="${LORA_RANK:-0}"

GPU_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo 0)"
# Qwen3.5 GatedDeltaNet linear-attn activations exceed 95GB on 16k-token trajectories without grad_ckpt.
# On >=70GB GPUs, keep grad_ckpt=true and pack up to 3x MAX_LENGTH tokens per micro-batch (~60-75GB VRAM, fast & OOM-safe).
GRAD_CKPT="${GRAD_CKPT:-true}"
if [ -z "${MAX_TOKEN_LEN_PER_GPU:-}" ]; then
  if [ "${GPU_MIB:-0}" -ge 70000 ]; then
    MAX_TOKEN_LEN_PER_GPU=$((MAX_LENGTH * 3))
  else
    MAX_TOKEN_LEN_PER_GPU="${MAX_LENGTH}"
  fi
fi
echo "SFT_MEM_PROFILE: gpu_mib=${GPU_MIB} grad_ckpt=${GRAD_CKPT} max_token_len_per_gpu=${MAX_TOKEN_LEN_PER_GPU}"

mkdir -p "${SAVE_DIR}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

EXTRA_ARGS=()
if [ "${LORA_RANK}" != "0" ]; then
  EXTRA_ARGS+=(model.lora_rank="${LORA_RANK}" model.lora_alpha=$((LORA_RANK * 2)) model.target_modules=all-linear)
fi

"${TORCHRUN_BIN}" --standalone --nnodes=1 --nproc_per_node=1 \
  -m verl.trainer.sft_trainer \
  data.train_files="${TRAIN_PARQUET}" \
  data.val_files="${VAL_PARQUET}" \
  data.messages_key=messages \
  data.tools_key=tools \
  data.enable_thinking_key=enable_thinking \
  data.ignore_input_ids_mismatch=true \
  data.custom_cls.path="${REPO_ROOT}/pi_verl_shop/sft_dataset.py" \
  data.custom_cls.name=ShopMultiTurnSFTDataset \
  data.pad_mode=no_padding \
  data.max_length="${MAX_LENGTH}" \
  data.max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
  data.truncation=right \
  data.use_dynamic_bsz=true \
  data.train_batch_size="${BATCH_SIZE}" \
  data.micro_batch_size_per_gpu="${MICRO_BATCH_SIZE}" \
  data.num_workers=2 \
  model.path="${MODEL_PATH}" \
  model.trust_remote_code=true \
  model.enable_gradient_checkpointing="${GRAD_CKPT}" \
  model.use_remove_padding=false \
  engine=fsdp \
  engine.model_dtype=bf16 \
  optim.lr="${LR}" \
  optim.lr_warmup_steps_ratio=0.05 \
  optim.clip_grad=1.0 \
  checkpoint.save_contents='["hf_model"]' \
  trainer.default_local_dir="${SAVE_DIR}" \
  trainer.project_name="shopsimulator-verl-agent" \
  trainer.experiment_name="sft_single_turn" \
  trainer.total_epochs="${TOTAL_EPOCHS}" \
  trainer.test_freq=999999 \
  trainer.save_freq=999999 \
  trainer.resume_mode=disable \
  trainer.logger='["console"]' \
  "${EXTRA_ARGS[@]}" 2>&1 | tee "${SAVE_DIR}/train.log"
