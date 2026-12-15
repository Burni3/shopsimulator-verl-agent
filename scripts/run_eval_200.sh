#!/usr/bin/env bash
# Evaluate any HuggingFace checkpoint on official_test_200.jsonl via SGLang + Pi.
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/content/pi-slime-work}"
REPO_ROOT="${REPO_ROOT:-/content/shopsimulator-verl-agent}"
[ -f "${WORK_ROOT}/env.sh" ] && source "${WORK_ROOT}/env.sh"
VERL_PYTHON="${VERL_PYTHON:-${MAMBA_ROOT_PREFIX:-${WORK_ROOT}/micromamba}/envs/slime/bin/python}"
SLIME_ENV="$(dirname "$(dirname "${VERL_PYTHON}")")"
export CUDA_HOME="${CUDA_HOME:-${SLIME_ENV}}"
export PATH="${SLIME_ENV}/bin:${PATH}"
export LD_LIBRARY_PATH="${SLIME_ENV}/lib:${LD_LIBRARY_PATH:-/usr/local/cuda/lib64}"
export PI_BIN="${PI_BIN:-$(command -v pi)}"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to HF checkpoint}"
OUTPUT_JSON="${OUTPUT_JSON:?set OUTPUT_JSON}"
TASKS_JSONL="${TASKS_JSONL:-${REPO_ROOT}/data/tasks_v2/official_test_200.jsonl}"
MODE="${MODE:-single_turn}"
LIMIT="${LIMIT:-200}"
CONCURRENCY="${CONCURRENCY:-16}"
KEEP_ACT_RESULTS="${KEEP_ACT_RESULTS:-0}"
MAX_OBS_CHARS="${MAX_OBS_CHARS:-0}"
MAX_TURNS="${MAX_TURNS:-40}"
PORT="${SGLANG_PORT:-30000}"
MEM_FRAC="${SGLANG_MEM_FRAC:-0.65}"
LOG_FILE="${OUTPUT_JSON%.json}_sglang.log"

mkdir -p "$(dirname "${OUTPUT_JSON}")"

curl -sf -X POST http://127.0.0.1:5000/api/shop_agent \
  -H 'content-type: application/json' --data '{"action":"release_all"}' >/dev/null || true

echo "=== Launching SGLang eval server for ${MODEL_PATH} on port ${PORT} ==="
"${VERL_PYTHON}" -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --mem-fraction-static "${MEM_FRAC}" \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --trust-remote-code \
  --served-model-name eval-model \
  > "${LOG_FILE}" 2>&1 &
SGLANG_PID=$!

cleanup() {
  if kill -0 "${SGLANG_PID}" 2>/dev/null; then
    kill "${SGLANG_PID}" 2>/dev/null || true
    wait "${SGLANG_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

for i in $(seq 1 120); do
  if ! kill -0 "${SGLANG_PID}" 2>/dev/null; then
    echo "ERROR: SGLang server exited prematurely!" >&2
    tail -n 40 "${LOG_FILE}" >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "SGLang eval server ready after $((i * 2))s"
    break
  fi
  sleep 2
done

T0="$(date +%s)"
"${VERL_PYTHON}" -m pi_verl_shop.eval_rollout \
  --mode "${MODE}" \
  --tasks "${TASKS_JSONL}" \
  --output "${OUTPUT_JSON}" \
  --model-base-url "http://127.0.0.1:${PORT}/v1" \
  --model-id eval-model \
  --env-url http://127.0.0.1:5000/api/shop_agent \
  --limit "${LIMIT}" \
  --concurrency "${CONCURRENCY}" \
  --max-turns "${MAX_TURNS}" \
  --keep-act-results "${KEEP_ACT_RESULTS}" \
  --max-obs-chars "${MAX_OBS_CHARS}" \
  --context-window 16384 \
  --max-tokens 2048 \
  --timeout 240
T1="$(date +%s)"
echo "EVAL_COMPLETE_SEC=$((T1 - T0)) OUTPUT=${OUTPUT_JSON}"
