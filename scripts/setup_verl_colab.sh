#!/usr/bin/env bash
# Zero-click Colab setup: restores prebuilt SGLang/PyTorch/Pi/ShopSimulator cache from HF,
# then installs volcengine/verl + pi-verl-shopsimulator cleanly without clobbering CUDA/SGLang wheels.
set -euo pipefail

export WORK_ROOT="${WORK_ROOT:-/content/pi-slime-work}"
export REPO_ROOT="${REPO_ROOT:-/content/pi-verl-shopsimulator}"
export VERL_DIR="${VERL_DIR:-${WORK_ROOT}/verl}"
export HF_CACHE_REPO="${HF_CACHE_REPO:-archiiii/pi-slime-shopsimulator-cache}"

if [ -z "${HF_TOKEN:-}" ] && [ -f "/content/.hf_token" ]; then
  export HF_TOKEN="$(head -n 1 /content/.hf_token | tr -d '\r\n')"
fi

if [ ! -f "${WORK_ROOT}/env.sh" ]; then
  if [ -z "${HF_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN not set and /content/.hf_token not found" >&2
    exit 2
  fi
  if ! command -v zstd >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq zstd
  fi
  DL_DIR="/content/hf_cache_dl"
  mkdir -p "${DL_DIR}" "${WORK_ROOT}"
  python3 - "${HF_CACHE_REPO}" "${DL_DIR}" <<'PY'
import os, sys, time
from huggingface_hub import hf_hub_download
repo_id, dl_dir = sys.argv[1:]
token = os.environ["HF_TOKEN"]
for fname in ("slime_env_bundle.tar.zst", "shopsimulator_ready.tar.zst"):
    t0 = time.time()
    p = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=fname, local_dir=dl_dir, token=token)
    print(f"Downloaded {fname}: {os.path.getsize(p)/1048576:.1f} MB in {time.time()-t0:.1f}s", flush=True)
PY
  tar -C "${WORK_ROOT}" -I "zstd -T0 -d" -xf "${DL_DIR}/slime_env_bundle.tar.zst"
  rm -f "${DL_DIR}/slime_env_bundle.tar.zst"
  tar -C "${WORK_ROOT}" -I "zstd -T0 -d" -xf "${DL_DIR}/shopsimulator_ready.tar.zst"
  rm -f "${DL_DIR}/shopsimulator_ready.tar.zst"

  cat > "${WORK_ROOT}/env.sh" <<'EOF'
export WORK_ROOT="/content/pi-slime-work"
export BASE_DIR="${WORK_ROOT}"
export MAMBA_ROOT_PREFIX="${WORK_ROOT}/micromamba"
export MAMBA_EXE="${WORK_ROOT}/bin/micromamba"
export VERL_PYTHON="${MAMBA_ROOT_PREFIX}/envs/slime/bin/python"
export SHOP_ENV_PREFIX="${MAMBA_ROOT_PREFIX}/envs/shop_env"
export SHOP_PYTHON="${SHOP_ENV_PREFIX}/bin/python"
export SHOP_SIM_DIR="${WORK_ROOT}/ShopSimulator"
export PI_BIN="${WORK_ROOT}/pi-npm/node_modules/.bin/pi"
if [ -d "${MAMBA_ROOT_PREFIX}/envs/node22/bin" ]; then
  export PATH="${MAMBA_ROOT_PREFIX}/envs/node22/bin:${PATH}"
elif [ -d "/tools/node/bin" ]; then
  export PATH="/tools/node/bin:${PATH}"
fi
EOF
fi

source "${WORK_ROOT}/env.sh"
VERL_PYTHON="${VERL_PYTHON:-${MAMBA_ROOT_PREFIX}/envs/slime/bin/python}"
SLIME_ENV="${MAMBA_ROOT_PREFIX}/envs/slime"

# Fix FlashInfer -lcudart symlink & pyarrow/numpy compat
if [ ! -e "${SLIME_ENV}/lib64" ]; then
  ln -s "${SLIME_ENV}/lib" "${SLIME_ENV}/lib64"
fi
if [ ! -e "${SLIME_ENV}/lib/stubs" ]; then
  if [ -d "${SLIME_ENV}/targets/x86_64-linux/lib/stubs" ]; then
    ln -s "${SLIME_ENV}/targets/x86_64-linux/lib/stubs" "${SLIME_ENV}/lib/stubs"
  elif [ -d "/usr/local/cuda/lib64/stubs" ]; then
    ln -s "/usr/local/cuda/lib64/stubs" "${SLIME_ENV}/lib/stubs"
  fi
fi
if ! "${VERL_PYTHON}" -c "import pyarrow, numpy" >/dev/null 2>&1; then
  "${VERL_PYTHON}" -m pip install -q --no-deps --force-reinstall "pyarrow==19.0.1"
fi

echo "=== Installing volcengine/verl (without clobbering PyTorch/SGLang/FlashAttn) ==="
if [ ! -d "${VERL_DIR}/.git" ]; then
  git clone --depth 1 https://github.com/volcengine/verl.git "${VERL_DIR}"
fi
"${VERL_PYTHON}" -m pip install -q --no-deps -e "${VERL_DIR}"
"${VERL_PYTHON}" -m pip install -q \
  cachetools dill pybind11 packaging wandb tensorboard "TransferQueue==0.1.12" \
  "hydra-core>=1.3.2" "omegaconf>=2.3.0" "codetiming>=1.4.0" \
  "tensordict>=0.6.0" "torchdata>=0.8.0" "pylatexenc" "peft>=0.13.0" \
  "pandas>=2.0.0" "aiohttp>=3.9.0" "accelerate>=0.34.0" "datasets>=2.20.0"

echo "=== Installing pi-verl-shopsimulator in editable mode ==="
"${VERL_PYTHON}" -m pip install -q --no-deps -e "${REPO_ROOT}"

echo "=== Environment Verification ==="
"${PI_BIN}" --version
"${VERL_PYTHON}" -c "
import torch, ray, sglang, verl, pi_verl_shop
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
print('SETUP_VERL_OK',
      'torch', torch.__version__, 'cuda', torch.version.cuda,
      'sglang', getattr(sglang, '__version__', '?'),
      'verl', getattr(verl, '__version__', '?'),
      'verl_file', verl.__file__)
"
