#!/usr/bin/env bash
# Start ShopSimulator (port 5000) and ShopperServer (port 5001) and wait until healthy.
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/content/pi-slime-work}"
REPO_ROOT="${REPO_ROOT:-/content/shopsimulator-verl-agent}"
if [ -f "${WORK_ROOT}/env.sh" ]; then
  source "${WORK_ROOT}/env.sh"
fi
VERL_PYTHON="${VERL_PYTHON:-${MAMBA_ROOT_PREFIX:-${WORK_ROOT}/micromamba}/envs/slime/bin/python}"
SHOP_PYTHON="${SHOP_PYTHON:-${MAMBA_ROOT_PREFIX:-${WORK_ROOT}/micromamba}/envs/shop_env/bin/python}"
SHOP_SIM_DIR="${SHOP_SIM_DIR:-${WORK_ROOT}/ShopSimulator}"
LOG_DIR="${LOG_DIR:-/content/service_logs}"
mkdir -p "${LOG_DIR}"

# Load .env if present (contains OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL)
if [ -f "/content/.env" ]; then
  set -a
  source /content/.env
  set +a
fi

SHOPPER_BACKEND="${SHOPPER_BACKEND:-llm}"
SHOPPER_MODEL="${SHOPPER_MODEL:-${OPENAI_MODEL:-gpt-6.1-terra}}"
SHOPPER_FALLBACK_FLAG="${SHOPPER_FALLBACK_FLAG:---fallback-to-rule}"

# 1. ShopSimulator HTTP service (port 5000)
if ! curl -sf -X POST http://127.0.0.1:5000/api/shop_agent -H 'content-type: application/json' --data '{"action":"status"}' >/dev/null 2>&1; then
  echo "Starting ShopSimulator on 127.0.0.1:5000..."
  (
    cd "${SHOP_SIM_DIR}/shop_env"
    JVM_SO="$(find "${SHOP_ENV_PREFIX:-${WORK_ROOT}/micromamba/envs/shop_env}" /usr/lib/jvm -name libjvm.so 2>/dev/null | head -n 1 || true)"
    if [ -n "${JVM_SO}" ]; then
      export JVM_PATH="${JVM_SO}"
      export JAVA_HOME="$(dirname "$(dirname "$(dirname "${JVM_SO}")")")"
    fi
    export PYTHONPATH="${SHOP_SIM_DIR}/shop_env:${SHOP_SIM_DIR}/shop_env/shop_env:${PYTHONPATH:-}"
    nohup "${SHOP_PYTHON}" shop_env/pack_api.py > "${LOG_DIR}/shopsimulator.log" 2>&1 &
  )
  for i in $(seq 1 90); do
    if curl -sf -X POST http://127.0.0.1:5000/api/shop_agent -H 'content-type: application/json' --data '{"action":"status"}' >/dev/null 2>&1; then
      echo "ShopSimulator ready after ${i}s"
      break
    fi
    sleep 2
  done
fi
curl -sf -X POST http://127.0.0.1:5000/api/shop_agent -H 'content-type: application/json' --data '{"action":"status"}'
echo ""

# 2. ShopperSimulator HTTP service (port 5001)
if ! curl -sf http://127.0.0.1:5001/health >/dev/null 2>&1; then
  echo "Starting ShopperServer on 127.0.0.1:5001 (backend=${SHOPPER_BACKEND}, model=${SHOPPER_MODEL})..."
  nohup "${VERL_PYTHON}" -m pi_verl_shop.shopper_server \
    --host 127.0.0.1 --port 5001 \
    --backend "${SHOPPER_BACKEND}" \
    --model "${SHOPPER_MODEL}" \
    ${SHOPPER_FALLBACK_FLAG} \
    > "${LOG_DIR}/shopper_server.log" 2>&1 &
  for i in $(seq 1 30); do
    if curl -sf http://127.0.0.1:5001/health >/dev/null 2>&1; then
      echo "ShopperServer ready after ${i}s"
      break
    fi
    sleep 1
  done
fi
curl -sf http://127.0.0.1:5001/health
echo ""
