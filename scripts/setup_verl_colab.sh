#!/usr/bin/env bash
# Zero-click Colab setup: restores prebuilt SGLang/PyTorch/Pi/ShopSimulator cache from HF,
# then installs volcengine/verl + shopsimulator-verl-agent cleanly without clobbering CUDA/SGLang wheels.
set -euo pipefail

export WORK_ROOT="${WORK_ROOT:-/content/pi-slime-work}"
export REPO_ROOT="${REPO_ROOT:-/content/shopsimulator-verl-agent}"
export VERL_DIR="${VERL_DIR:-${WORK_ROOT}/verl}"
export HF_CACHE_REPO="${HF_CACHE_REPO:-your-hf-username/pi-slime-shopsimulator-cache}"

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
  "tensordict>=0.8.0,<=0.14.3,!=0.9.0" "torchdata>=0.8.0" "pylatexenc" "peft>=0.13.0" \
  "pandas>=2.0.0" "aiohttp>=3.9.0" "accelerate>=0.34.0" "datasets>=2.20.0"

echo "=== Installing shopsimulator-verl-agent in editable mode ==="
"${VERL_PYTHON}" -m pip install -q --no-deps -e "${REPO_ROOT}"

# Compat shim: verl 0.11 imports admin_auth_headers / bearer_auth_headers from sglang.srt.utils.auth
AUTH_PY="${WORK_ROOT}/sglang/python/sglang/srt/utils/auth.py"
if [ -f "${AUTH_PY}" ]; then
  "${VERL_PYTHON}" - "${AUTH_PY}" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
txt = p.read_text(encoding="utf-8")
if "def admin_auth_headers" not in txt:
    p.write_text(txt + """

def bearer_auth_headers(api_key: Optional[str]) -> dict[str, str]:
    if not api_key:
        return {}
    return {"Authorization": f"Bearer {api_key}"}


def admin_auth_headers(admin_api_key: Optional[str]) -> dict[str, str]:
    if not admin_api_key:
        return {}
    return {"Authorization": f"Bearer {admin_api_key}"}
""", encoding="utf-8")
    print("PATCHED_SGLANG_AUTH_SHIM_OK", flush=True)
PY
fi

# Compat shim: verl 0.11 unpacks 6 items from Engine._launch_subprocesses; sglang 0.5.x returns 5
ASYNC_SGLANG_PY="${VERL_DIR}/verl/workers/rollout/sglang/async_sglang_server.py"
if [ -f "${ASYNC_SGLANG_PY}" ]; then
  "${VERL_PYTHON}" - "${ASYNC_SGLANG_PY}" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
txt = p.read_text(encoding="utf-8")
old_block = """        (
            self.tokenizer_manager,
            self.template_manager,
            _port_args,
            scheduler_init_result,
            subprocess_watchdog,
            self._weight_cache_daemon_procs,
        ) = Engine._launch_subprocesses(
            server_args=server_args,
            init_tokenizer_manager_func=sglang.srt.entrypoints.engine.init_tokenizer_manager,
            run_scheduler_process_func=sglang.srt.entrypoints.engine.run_scheduler_process,
            run_detokenizer_process_func=sglang.srt.entrypoints.engine.run_detokenizer_process,
        )"""
new_block = """        _launch_res = Engine._launch_subprocesses(
            server_args=server_args,
            init_tokenizer_manager_func=sglang.srt.entrypoints.engine.init_tokenizer_manager,
            run_scheduler_process_func=sglang.srt.entrypoints.engine.run_scheduler_process,
            run_detokenizer_process_func=sglang.srt.entrypoints.engine.run_detokenizer_process,
        )
        (
            self.tokenizer_manager,
            self.template_manager,
            _port_args,
            scheduler_init_result,
            subprocess_watchdog,
        ) = _launch_res[:5]
        self._weight_cache_daemon_procs = _launch_res[5] if len(_launch_res) > 5 else []"""
if old_block in txt:
    p.write_text(txt.replace(old_block, new_block, 1), encoding="utf-8")
    print("PATCHED_ASYNC_SGLANG_SERVER_OK", flush=True)
PY
fi

# Compat shim: verl 0.11 calls SGLang 1.0 /begin_weight_update & /end_weight_update; ignore 404 on SGLang 0.5.x
HSE_PY="${VERL_DIR}/verl/workers/rollout/sglang/http_server_engine.py"
if [ -f "${HSE_PY}" ]; then
  "${VERL_PYTHON}" - "${HSE_PY}" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
txt = p.read_text(encoding="utf-8")
pairs = [
    (
        '''    def begin_weight_update(self, selector: str = "all") -> dict[str, Any]:
        """Open a weight-update session; ``update_weights_from_*`` must run inside one."""
        return self._make_request("begin_weight_update", {"selector": selector})

    def end_weight_update(self) -> dict[str, Any]:
        """Close the weight-update session and finalize quantized weights."""
        return self._make_request("end_weight_update", {})''',
        '''    def begin_weight_update(self, selector: str = "all") -> dict[str, Any]:
        try:
            return self._make_request("begin_weight_update", {"selector": selector})
        except requests.exceptions.HTTPError as e:
            if getattr(e.response, "status_code", None) == 404:
                return {"success": True, "skipped": "begin_weight_update_404"}
            raise

    def end_weight_update(self) -> dict[str, Any]:
        try:
            return self._make_request("end_weight_update", {})
        except requests.exceptions.HTTPError as e:
            if getattr(e.response, "status_code", None) == 404:
                return {"success": True, "skipped": "end_weight_update_404"}
            raise''',
    ),
    (
        '''    async def begin_weight_update(self, selector: str = "all") -> dict[str, Any]:
        """Open a weight-update session asynchronously; ``update_weights_from_*`` must run inside one."""
        return await self._make_async_request("begin_weight_update", {"selector": selector})

    async def end_weight_update(self) -> dict[str, Any]:
        """Close the weight-update session asynchronously and finalize quantized weights."""
        return await self._make_async_request("end_weight_update", {})''',
        '''    async def begin_weight_update(self, selector: str = "all") -> dict[str, Any]:
        try:
            return await self._make_async_request("begin_weight_update", {"selector": selector})
        except aiohttp.ClientResponseError as e:
            if e.status == 404:
                return {"success": True, "skipped": "begin_weight_update_404"}
            raise

    async def end_weight_update(self) -> dict[str, Any]:
        try:
            return await self._make_async_request("end_weight_update", {})
        except aiohttp.ClientResponseError as e:
            if e.status == 404:
                return {"success": True, "skipped": "end_weight_update_404"}
            raise''',
    ),
]
changed = False
for old, new in pairs:
    if old in txt:
        txt = txt.replace(old, new, 1)
        changed = True
if changed:
    p.write_text(txt, encoding="utf-8")
    print("PATCHED_HSE_WEIGHT_UPDATE_SHIM_OK", flush=True)
PY
fi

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
