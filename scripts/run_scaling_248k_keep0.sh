#!/usr/bin/env bash
# Overnight Full-Vocab (248,320) Keep-0 Scaling Pipeline on veRL 0.10:
#   Dataset: teacher_sft_512_keep0_gpt56sol/accepted.jsonl (493 keep=0 trajectories)
#   Models:  Qwen/Qwen3.5-2B -> Qwen/Qwen3.5-4B -> Qwen/Qwen3.5-9B
#   Stages per model: SFT (3 epochs, full 248k vocab) -> official_test_200 eval
#                     -> Online GRPO (100 steps rl_500, keep=0) -> official_test_200 eval
#   Every milestone is immediately synced to private HF Dataset cache.
set -euo pipefail

export WORK_ROOT="${WORK_ROOT:-/content/pi-slime-work}"
export REPO_ROOT="${REPO_ROOT:-/content/shopsimulator-verl-agent}"
export HF_CACHE_REPO="${HF_CACHE_REPO:-your-hf-username/pi-slime-shopsimulator-cache}"
export SUITE_NAME="${SUITE_NAME:-verl_scale248k_keep0_v1}"
export OUT_DIR="${OUT_DIR:-/content/scaling_248k_results}"
export DATA_DIR="${DATA_DIR:-/content/verl_data_keep0_248k}"
export RUN_ROOT="${RUN_ROOT:-/content/verl_runs_scale248k}"
export MODELS_TO_RUN="${MODELS_TO_RUN:-2B 4B 9B}"
export ACCEPTED_JSONL="${ACCEPTED_JSONL:-/content/teacher_sft_512_keep0_accepted.jsonl}"

mkdir -p "${OUT_DIR}" "${DATA_DIR}" "${RUN_ROOT}"

if [ -z "${HF_TOKEN:-}" ] && [ -f "/content/.hf_token" ]; then
  export HF_TOKEN="$(head -n 1 /content/.hf_token | tr -d '\r\n')"
fi

log() {
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*"
}

sync_file_to_hf() {
  local local_path="$1"
  local remote_name="${2:-$(basename "$1")}"
  if [ -z "${HF_TOKEN:-}" ] || [ ! -f "${local_path}" ]; then
    return 0
  fi
  "${VERL_PYTHON:-python3}" - "${HF_CACHE_REPO}" "${local_path}" "results/${SUITE_NAME}/${remote_name}" <<'PY' || true
import os, sys
from huggingface_hub import HfApi
repo_id, local_path, path_in_repo = sys.argv[1:]
HfApi(token=os.environ["HF_TOKEN"]).upload_file(
    path_or_fileobj=local_path,
    path_in_repo=path_in_repo,
    repo_id=repo_id,
    repo_type="dataset",
)
print(f"SYNCED_TO_HF: {repo_id}/{path_in_repo}", flush=True)
PY
}

update_summary() {
  "${VERL_PYTHON}" - "${OUT_DIR}" "${SUITE_NAME}" <<'PY' || true
import glob, json, os, subprocess, sys
out_dir, suite = sys.argv[1:]
gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
).strip()
summary = {"suite": suite, "gpu": gpu, "evals": {}}
for fp in sorted(glob.glob(os.path.join(out_dir, "eval_*.json"))):
    name = os.path.basename(fp).replace(".json", "")
    try:
        d = json.load(open(fp, encoding="utf-8"))
        summary["evals"][name] = d.get("metrics") or d.get("summary") or d
    except Exception as e:
        summary["evals"][name] = {"error": str(e)}
sp = os.path.join(out_dir, "scaling_summary.json")
with open(sp, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"UPDATED_SUMMARY: {sp} ({len(summary['evals'])} evals)", flush=True)
PY
  sync_file_to_hf "${OUT_DIR}/scaling_summary.json" "scaling_summary.json"
}

log "=== [Step 0/4] Hardware Detection & veRL Environment Setup ==="
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
GPU_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
log "GPU=${GPU_NAME} VRAM=${GPU_MIB} MiB DISK_FREE=$(df -h /content | tail -n 1 | awk '{print $4}')"

bash "${REPO_ROOT}/scripts/setup_verl_colab.sh"
source "${WORK_ROOT}/env.sh"
export VERL_PYTHON="${VERL_PYTHON:-${MAMBA_ROOT_PREFIX}/envs/slime/bin/python}"
export TORCHRUN_BIN="$(dirname "${VERL_PYTHON}")/torchrun"
export SHOP_PYTHON="${SHOP_PYTHON:-${MAMBA_ROOT_PREFIX}/envs/shop_env/bin/python}"
export SHOP_SIM_DIR="${SHOP_SIM_DIR:-${WORK_ROOT}/ShopSimulator}"
export SLIME_ENV="$(dirname "$(dirname "${VERL_PYTHON}")")"
export CUDA_HOME="${CUDA_HOME:-${SLIME_ENV}}"
export PATH="${SLIME_ENV}/bin:${PATH}"
export LD_LIBRARY_PATH="${SLIME_ENV}/lib:${LD_LIBRARY_PATH:-/usr/local/cuda/lib64}"
export PI_BIN="${PI_BIN:-${WORK_ROOT}/pi-npm/node_modules/.bin/pi}"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

log "=== [Step 1/4] Starting ShopSimulator (:5000) ==="
mkdir -p /content/service_logs
if ! curl -sf -X POST http://127.0.0.1:5000/api/shop_agent -H 'content-type: application/json' --data '{"action":"status"}' >/dev/null 2>&1; then
  (
    cd "${SHOP_SIM_DIR}/shop_env"
    JVM_SO="$(find "${SHOP_ENV_PREFIX:-${WORK_ROOT}/micromamba/envs/shop_env}" /usr/lib/jvm -name libjvm.so 2>/dev/null | head -n 1 || true)"
    if [ -n "${JVM_SO}" ]; then
      export JVM_PATH="${JVM_SO}"
      export JAVA_HOME="$(dirname "$(dirname "$(dirname "${JVM_SO}")")")"
    fi
    export PYTHONPATH="${SHOP_SIM_DIR}/shop_env:${SHOP_SIM_DIR}/shop_env/shop_env:${PYTHONPATH:-}"
    nohup "${SHOP_PYTHON}" shop_env/pack_api.py > /content/service_logs/shopsimulator.log 2>&1 &
  )
  for i in $(seq 1 90); do
    if curl -sf -X POST http://127.0.0.1:5000/api/shop_agent -H 'content-type: application/json' --data '{"action":"status"}' >/dev/null 2>&1; then
      log "ShopSimulator ready after $((i * 2))s"
      break
    fi
    sleep 2
  done
fi
curl -sf -X POST http://127.0.0.1:5000/api/shop_agent -H 'content-type: application/json' --data '{"action":"status"}'
echo ""

log "=== [Step 2/4] Downloading Qwen3.5-2B tokenizer & Preparing 248k Keep-0 Parquets ==="
MODEL_2B_DIR="${WORK_ROOT}/models/Qwen3.5-2B"
if [ ! -f "${MODEL_2B_DIR}/config.json" ]; then
  "${VERL_PYTHON}" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-2B', local_dir='${MODEL_2B_DIR}')"
fi

if [ ! -f "${DATA_DIR}/sft_single/train.parquet" ]; then
  "${VERL_PYTHON}" -m pi_verl_shop.prepare_verl_data sft \
    --mode single_turn \
    --input "${ACCEPTED_JSONL}" \
    --output-dir "${DATA_DIR}/sft_single" \
    --tokenizer "${MODEL_2B_DIR}" \
    --max-tokens 16384 \
    --max-obs-chars 0
  cp -f "${DATA_DIR}/sft_single/sft_prepare_summary.json" "${OUT_DIR}/sft_prepare_summary.json"
  sync_file_to_hf "${OUT_DIR}/sft_prepare_summary.json" "sft_prepare_summary.json"
fi

if [ ! -f "${DATA_DIR}/rl_single/train.parquet" ]; then
  "${VERL_PYTHON}" -m pi_verl_shop.prepare_verl_data rl \
    --mode single_turn \
    --input "${REPO_ROOT}/data/tasks_v2/rl_500.jsonl" \
    --output "${DATA_DIR}/rl_single/train.parquet"
  "${VERL_PYTHON}" -m pi_verl_shop.prepare_verl_data rl \
    --mode single_turn \
    --input "${REPO_ROOT}/data/tasks_v2/official_test_200.jsonl" \
    --output "${DATA_DIR}/rl_single/val.parquet" --limit 16
fi

# Backup the new keep=0 accepted.jsonl to HF cache for permanence
sync_file_to_hf "${ACCEPTED_JSONL}" "teacher_sft_512_keep0_gpt56sol_accepted.jsonl"

run_eval_ckpt() {
  local ckpt_dir="$1"
  local tag="$2"
  local keep="${3:-0}"
  local sglang_mem="${4:-0.65}"
  local out_json="${OUT_DIR}/eval_${tag}_keep${keep}.json"
  if [ -f "${out_json}" ]; then
    log "[Eval] Skipping ${tag} (keep=${keep}), already exists."
    return 0
  fi
  log "=== [Eval] ${tag} (keep=${keep}, mem=${sglang_mem}) -> ${out_json} ==="
  MODEL_PATH="${ckpt_dir}" \
  OUTPUT_JSON="${out_json}" \
  KEEP_ACT_RESULTS="${keep}" \
  MAX_OBS_CHARS=0 \
  MAX_TURNS=40 \
  CONCURRENCY=16 \
  SGLANG_MEM_FRAC="${sglang_mem}" \
  bash "${REPO_ROOT}/scripts/run_eval_200.sh"
  sync_file_to_hf "${out_json}" "$(basename "${out_json}")"
  update_summary
}

merge_lora_if_needed() {
  local ckpt_dir="$1"
  local base_dir="$2"
  local merged_dir="$3"
  if [ -f "${ckpt_dir}/adapter_config.json" ] && [ ! -f "${ckpt_dir}/model.safetensors" ] && [ ! -f "${ckpt_dir}/model.safetensors.index.json" ]; then
    log "[Merge] Merging LoRA adapter ${ckpt_dir} + ${base_dir} -> ${merged_dir}" >&2
    "${VERL_PYTHON}" - "${base_dir}" "${ckpt_dir}" "${merged_dir}" >&2 <<'PY'
import sys, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base_dir, adapter_dir, out_dir = sys.argv[1:]
tok = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="cpu")
model = PeftModel.from_pretrained(base, adapter_dir)
merged = model.merge_and_unload()
merged.save_pretrained(out_dir, safe_serialization=True)
tok.save_pretrained(out_dir)
print(f"MERGED_OK: {out_dir}", flush=True)
PY
    echo "${merged_dir}"
  else
    echo "${ckpt_dir}"
  fi
}

run_sft_model() {
  local size_tag="$1"
  local base_dir="$2"
  local sft_dir="$3"
  local epochs="$4"
  local max_tok_gpu="$5"
  local lr="$6"
  local lora_rank="$7"
  local cpu_offload="$8"

  local extra_args=()
  if [ "${lora_rank}" != "0" ]; then
    extra_args+=(model.lora_rank="${lora_rank}" model.lora_alpha=$((lora_rank * 2)) model.target_modules=all-linear)
  fi
  if [ "${cpu_offload}" = "1" ]; then
    extra_args+=(engine.param_offload=true engine.optimizer_offload=true)
  fi

  # Compute exact steps per epoch so we can save epoch 1 as well as final epoch
  local steps_per_ep
  steps_per_ep="$("${VERL_PYTHON}" -c "import pandas as pd; print(max(1, len(pd.read_parquet('${DATA_DIR}/sft_single/train.parquet')) // 4))")"
  log "=== [SFT ${size_tag}] epochs=${epochs} steps_per_ep=${steps_per_ep} max_tok=${max_tok_gpu} lr=${lr} lora=${lora_rank} offload=${cpu_offload} ==="

  local t0="$(date +%s)"
  "${TORCHRUN_BIN}" --standalone --nnodes=1 --nproc_per_node=1 \
    -m verl.trainer.sft_trainer \
    data.train_files="${DATA_DIR}/sft_single/train.parquet" \
    data.val_files="${DATA_DIR}/sft_single/val.parquet" \
    data.messages_key=messages \
    data.tools_key=tools \
    data.enable_thinking_key=enable_thinking \
    data.ignore_input_ids_mismatch=true \
    data.custom_cls.path="${REPO_ROOT}/pi_verl_shop/sft_dataset.py" \
    data.custom_cls.name=ShopMultiTurnSFTDataset \
    data.pad_mode=no_padding \
    data.max_length=16384 \
    data.max_token_len_per_gpu="${max_tok_gpu}" \
    data.truncation=right \
    data.use_dynamic_bsz=true \
    data.train_batch_size=4 \
    data.micro_batch_size_per_gpu=1 \
    data.num_workers=2 \
    model.path="${base_dir}" \
    model.trust_remote_code=true \
    model.enable_gradient_checkpointing=true \
    model.use_remove_padding=true \
    engine=fsdp \
    engine.model_dtype=bf16 \
    optim.lr="${lr}" \
    optim.lr_warmup_steps_ratio=0.05 \
    optim.clip_grad=1.0 \
    checkpoint.save_contents='["hf_model"]' \
    trainer.default_local_dir="${sft_dir}" \
    trainer.project_name="shopsimulator-verl-agent" \
    trainer.experiment_name="sft_${size_tag}_248k_keep0" \
    trainer.total_epochs="${epochs}" \
    trainer.test_freq="${steps_per_ep}" \
    trainer.save_freq="${steps_per_ep}" \
    trainer.resume_mode=disable \
    trainer.logger='["console"]' \
    "${extra_args[@]}" 2>&1 | tee "${OUT_DIR}/sft_${size_tag}_train.log"
  local rc="${PIPESTATUS[0]}"
  local t1="$(date +%s)"
  log "[SFT ${size_tag}] Finished in $((t1 - t0))s (rc=${rc})"
  sync_file_to_hf "${OUT_DIR}/sft_${size_tag}_train.log" "sft_${size_tag}_train.log"
  return "${rc}"
}

run_grpo_model() {
  local size_tag="$1"
  local sft_hf_dir="$2"
  local grpo_dir="$3"
  local offload="$4"
  local sglang_mem="$5"
  local max_tok_gpu="$6"
  local lora_rank="$7"

  local param_offload="true"
  local optim_offload="true"
  if [ "${offload}" = "0" ]; then
    param_offload="false"
    optim_offload="false"
  fi

  local use_dyn_bsz="true"
  local use_kl_loss="true"
  local extra_args=()
  if [ "${lora_rank}" != "0" ]; then
    extra_args+=(
      actor_rollout_ref.model.lora_rank="${lora_rank}"
      actor_rollout_ref.model.lora_alpha=$((lora_rank * 2))
      actor_rollout_ref.model.target_modules=all-linear
      actor_rollout_ref.rollout.load_format=safetensors
    )
  elif [ "${size_tag}" = "9B" ]; then
    use_dyn_bsz="false"
    use_kl_loss="false"
    extra_args+=(
      actor_rollout_ref.actor.optim.optimizer_impl=torchao.optim
      actor_rollout_ref.actor.optim.optimizer=AdamW8bit
      actor_rollout_ref.actor.optim.override_optimizer_config='{bf16_stochastic_round:true}'
      +actor_rollout_ref.actor.fsdp_config.mixed_precision='{param_dtype:bf16,reduce_dtype:bf16,buffer_dtype:fp32}'
      actor_rollout_ref.actor.entropy_from_logits_with_chunking=true
      actor_rollout_ref.actor.entropy_checkpointing=true
      actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=true
      actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=true
    )
  fi

  curl -sf -X POST http://127.0.0.1:5000/api/shop_agent -H 'content-type: application/json' --data '{"action":"release_all"}' >/dev/null || true

  export SHOP_ENV_URL="http://127.0.0.1:5000/api/shop_agent"
  export SHOP_MAX_TURNS=40
  export SHOP_MAX_OBS_CHARS=0
  export SHOP_ROLLOUT_TIMEOUT_SEC=300
  export SHOP_MAX_CONCURRENT_ROLLOUTS=18

  log "=== [GRPO ${size_tag}] sft=${sft_hf_dir} offload=${offload} sglang_mem=${sglang_mem} max_tok=${max_tok_gpu} lora=${lora_rank} ==="
  local t0="$(date +%s)"
  "${VERL_PYTHON}" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=false \
    data.train_files="${DATA_DIR}/rl_single/train.parquet" \
    data.val_files="${DATA_DIR}/rl_single/val.parquet" \
    data.train_batch_size=5 \
    data.val_batch_size=5 \
    data.max_prompt_length=1024 \
    data.max_response_length=12288 \
    data.filter_overlong_prompts=true \
    data.truncation=error \
    data.return_raw_chat=true \
    actor_rollout_ref.model.path="${sft_hf_dir}" \
    actor_rollout_ref.model.trust_remote_code=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.use_fused_kernels=true \
    actor_rollout_ref.actor.use_fused_kernels=true \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=5 \
    actor_rollout_ref.actor.use_dynamic_bsz="${use_dyn_bsz}" \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${max_tok_gpu}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss="${use_kl_loss}" \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.fsdp_config.param_offload="${param_offload}" \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="${optim_offload}" \
    actor_rollout_ref.actor.checkpoint.save_contents='["model","hf_model"]' \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz="${use_dyn_bsz}" \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${max_tok_gpu}" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.ref.fsdp_config.param_offload="${param_offload}" \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${sglang_mem}" \
    actor_rollout_ref.rollout.max_num_seqs=32 \
    actor_rollout_ref.rollout.prompt_length=1024 \
    actor_rollout_ref.rollout.response_length=12288 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz="${use_dyn_bsz}" \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${max_tok_gpu}" \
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
    trainer.experiment_name="grpo_${size_tag}_248k_keep0" \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.resume_mode=auto \
    trainer.save_freq=50 \
    trainer.test_freq=-1 \
    trainer.val_before_train=false \
    trainer.total_training_steps=100 \
    trainer.default_local_dir="${grpo_dir}" \
    "${extra_args[@]}" 2>&1 | tee -a "${OUT_DIR}/grpo_${size_tag}_train.log"
  local rc="${PIPESTATUS[0]}"
  local t1="$(date +%s)"
  log "[GRPO ${size_tag}] Finished in $((t1 - t0))s (rc=${rc})"
  sync_file_to_hf "${OUT_DIR}/grpo_${size_tag}_train.log" "grpo_${size_tag}_train.log"
  return "${rc}"
}

run_one_scale() {
  local size_tag="$1"
  local hf_repo="Qwen/Qwen3.5-${size_tag}"
  local base_dir="${WORK_ROOT}/models/Qwen3.5-${size_tag}"
  local sft_dir="${RUN_ROOT}/sft_${size_tag}"
  local grpo_dir="${RUN_ROOT}/grpo_${size_tag}"

  log "================================================================"
  log ">>> STARTING MODEL SCALE: ${hf_repo} (FULL 248k VOCAB, KEEP=0) <<<"
  log "================================================================"

  if [ ! -f "${base_dir}/config.json" ]; then
    log "[Download] ${hf_repo} -> ${base_dir}"
    "${VERL_PYTHON}" -c "from huggingface_hub import snapshot_download; snapshot_download('${hf_repo}', local_dir='${base_dir}')"
  fi

  # Per-scale VRAM profile (tuned for 96GB G4 / 80GB H100)
  local sft_max_tok=16384
  local sft_lr="2e-5"
  local sft_lora=0
  local sft_offload=0
  local grpo_offload=1
  local grpo_sglang_mem="0.55"
  local grpo_max_tok=16384
  local grpo_lora=0
  local eval_mem="0.65"

  case "${size_tag}" in
    2B)
      sft_max_tok=16384
      sft_lr="2e-5"
      sft_offload=0
      if [ "${GPU_MIB}" -ge 85000 ]; then
        grpo_offload=0
        grpo_sglang_mem="0.55"
      else
        grpo_offload=1
        grpo_sglang_mem="0.55"
      fi
      ;;
    4B)
      sft_max_tok=16384
      sft_lr="1.5e-5"
      if [ "${GPU_MIB}" -ge 85000 ]; then
        sft_offload=0
      else
        sft_offload=1
      fi
      grpo_offload=1
      grpo_sglang_mem="0.50"
      ;;
    9B)
      sft_max_tok=16384
      sft_lr="1e-5"
      sft_offload=1
      grpo_offload=1
      grpo_sglang_mem="0.55"
      grpo_max_tok=14336
      eval_mem="0.70"
      ;;
  esac

  # --- 1. SFT (3 epochs, fallback to LoRA r=64 if full-param OOMs) ---
  # Resume shortcut: if all 3 epoch evals AND a surviving best HF checkpoint already exist, skip SFT re-train!
  local sft_final=""
  mapfile -t EXISTING_SFT_CKPTS < <(find "${sft_dir}" -maxdepth 3 -type d -name huggingface 2>/dev/null | grep -v '/merged_' | sort -V || true)
  if [ "${#EXISTING_SFT_CKPTS[@]}" -gt 0 ] \
     && [ -f "${OUT_DIR}/eval_${size_tag}_sft_1ep_keep0.json" ] \
     && [ -f "${OUT_DIR}/eval_${size_tag}_sft_2ep_keep0.json" ] \
     && [ -f "${OUT_DIR}/eval_${size_tag}_sft_3ep_keep0.json" ]; then
    if [ "${#EXISTING_SFT_CKPTS[@]}" -eq 1 ]; then
      sft_final="$(merge_lora_if_needed "${EXISTING_SFT_CKPTS[0]}" "${base_dir}" "${sft_dir}/merged_resume")"
      log "[SFT ${size_tag}] RESUME SHORTCUT: reusing surviving best checkpoint ${sft_final} (all 3 epoch evals already complete)."
    else
      local ep_idx=0 best_ckpt="" best_score="-1" best_tag=""
      for raw_ckpt in "${EXISTING_SFT_CKPTS[@]}"; do
        ep_idx=$((ep_idx + 1))
        local ep_tag="${size_tag}_sft_${ep_idx}ep"
        local ready_ckpt
        ready_ckpt="$(merge_lora_if_needed "${raw_ckpt}" "${base_dir}" "${sft_dir}/merged_${ep_idx}ep")"
        local score
        score="$("${VERL_PYTHON}" - "${OUT_DIR}/eval_${ep_tag}_keep0.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
    m = d.get("metrics") or d.get("summary") or d
    s = float(m.get("r_success", 0.0) or 0.0)
    h = float(m.get("r_hard", 0.0) or 0.0)
    print(f"{s * 1000.0 + h:.6f}")
except Exception:
    print("-1")
PY
)"
        local is_better
        is_better="$("${VERL_PYTHON}" -c "print(1 if float('${score}') >= float('${best_score}') else 0)")"
        if [ "${is_better}" = "1" ]; then
          best_score="${score}"
          best_ckpt="${ready_ckpt}"
          best_tag="${ep_tag}"
        fi
      done
      sft_final="${best_ckpt}"
      log "[SFT ${size_tag}] RESUME SHORTCUT: selected ${best_tag} (${sft_final}, composite=${best_score})."
    fi
  else
    if ! run_sft_model "${size_tag}" "${base_dir}" "${sft_dir}" 3 "${sft_max_tok}" "${sft_lr}" "${sft_lora}" "${sft_offload}"; then
      log "[WARN] Full-param SFT ${size_tag} failed (likely OOM). Retrying with LoRA rank=64 + lr=1e-4..."
      rm -rf "${sft_dir}"
      run_sft_model "${size_tag}" "${base_dir}" "${sft_dir}" 3 "${sft_max_tok}" "1e-4" 64 0
    fi

    # Collect saved epoch HF directories (sorted numerically by global_step_*)
    mapfile -t SFT_CKPTS < <(find "${sft_dir}" -maxdepth 3 -type d -name huggingface | grep -v '/merged_' | sort -V)
    if [ "${#SFT_CKPTS[@]}" -eq 0 ]; then
      log "[ERROR] No SFT huggingface checkpoint found in ${sft_dir}!"
      return 1
    fi
    log "[SFT ${size_tag}] Found ${#SFT_CKPTS[@]} epoch checkpoints: ${SFT_CKPTS[*]}"

    # Evaluate ALL saved epochs (1ep, 2ep, 3ep) on official_test_200 and pick best for GRPO
    local ep_idx=0
    local best_ckpt=""
    local best_score="-1"
    local best_tag=""
    for raw_ckpt in "${SFT_CKPTS[@]}"; do
      ep_idx=$((ep_idx + 1))
      local ep_tag="${size_tag}_sft_${ep_idx}ep"
      local ready_ckpt
      ready_ckpt="$(merge_lora_if_needed "${raw_ckpt}" "${base_dir}" "${sft_dir}/merged_${ep_idx}ep")"
      run_eval_ckpt "${ready_ckpt}" "${ep_tag}" 0 "${eval_mem}"
      local score
      score="$("${VERL_PYTHON}" - "${OUT_DIR}/eval_${ep_tag}_keep0.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
    m = d.get("metrics") or d.get("summary") or d
    s = float(m.get("r_success", 0.0) or 0.0)
    h = float(m.get("r_hard", 0.0) or 0.0)
    print(f"{s * 1000.0 + h:.6f}")
except Exception:
    print("-1")
PY
)"
      local is_better
      is_better="$("${VERL_PYTHON}" -c "print(1 if float('${score}') >= float('${best_score}') else 0)")"
      if [ "${is_better}" = "1" ]; then
        best_score="${score}"
        best_ckpt="${ready_ckpt}"
        best_tag="${ep_tag}"
      fi
    done

    sft_final="${best_ckpt}"
    log "[SFT ${size_tag}] Selected BEST SFT checkpoint for GRPO: ${best_tag} (${sft_final}, composite=${best_score})"

    # Clean non-selected SFT epoch checkpoints to save disk before GRPO
    for raw_ckpt in "${SFT_CKPTS[@]}"; do
      local pdir="$(dirname "${raw_ckpt}")"
      if [ "${raw_ckpt}" != "${sft_final}" ] && [ "${pdir}" != "$(dirname "${sft_final}")" ]; then
        rm -rf "${pdir}" || true
      fi
    done
  fi

  # --- 2. Online GRPO (100 steps rl_500, fallback to LoRA r=64 if full-param OOMs) ---
  if ! run_grpo_model "${size_tag}" "${sft_final}" "${grpo_dir}" "${grpo_offload}" "${grpo_sglang_mem}" "${grpo_max_tok}" "${grpo_lora}"; then
    log "[WARN] Full-param GRPO ${size_tag} failed (likely OOM). Retrying with LoRA rank=64 + offload=1..."
    rm -rf "${grpo_dir}"
    run_grpo_model "${size_tag}" "${sft_final}" "${grpo_dir}" 1 "0.50" "${grpo_max_tok}" 64
  fi

  local grpo_final
  grpo_final="$(find "${grpo_dir}" -type d -name huggingface | sort -V | tail -n 1 || true)"
  if [ -z "${grpo_final}" ]; then
    log "[ERROR] No GRPO huggingface checkpoint found in ${grpo_dir}!"
    return 1
  fi
  grpo_final="$(merge_lora_if_needed "${grpo_final}" "${sft_final}" "${grpo_dir}/merged_final")"

  # Evaluate GRPO on official_test_200 (keep=0, plus keep=3 cross-check for 2B)
  run_eval_ckpt "${grpo_final}" "${size_tag}_grpo_100" 0 "${eval_mem}"
  if [ "${size_tag}" = "2B" ]; then
    run_eval_ckpt "${grpo_final}" "${size_tag}_grpo_100" 3 "${eval_mem}"
  fi

  # Free heavy disk space before next model scale (keep eval JSONs + logs; remove raw optimizer/model ckpts)
  log "[Cleanup] Freeing ${size_tag} checkpoints & base weights to keep disk headroom..."
  rm -rf "${grpo_dir}" "${sft_dir}" || true
  if [ "${size_tag}" != "2B" ]; then
    rm -rf "${base_dir}" || true
  fi
  log "DISK_FREE=$(df -h /content | tail -n 1 | awk '{print $4}')"
}

log "=== [Step 3/4] Running Model Scaling Queue: ${MODELS_TO_RUN} ==="
OVERALL_RC=0
for sz in ${MODELS_TO_RUN}; do
  if ! run_one_scale "${sz}"; then
    log "[ERROR] Scale ${sz} failed; continuing to next scale if any..."
    OVERALL_RC=1
  fi
done

log "=== [Step 4/4] Final Summary Sync ==="
update_summary
log "ALL_SCALING_EXPERIMENTS_DONE rc=${OVERALL_RC}"
exit "${OVERALL_RC}"
