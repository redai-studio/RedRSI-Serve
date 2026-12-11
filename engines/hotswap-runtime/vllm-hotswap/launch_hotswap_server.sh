#!/usr/bin/env bash
# Standalone launcher for RSI-Adapted vLLM Hot-Swap Base Engine
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REDRSI_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
TARGET_ENGINE_DIR="${TARGET_ENGINE_DIR:-${SCRIPT_DIR}/engine_hotswap}"
MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH=/path/to/model}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
PYTHON_BIN="${PYTHON_BIN:-$(which python3)}"
HOOK_DIR="${TARGET_ENGINE_DIR}/.redrsi_hook_site"
CMD_DIR="${CMD_DIR:-/tmp/redrsi-hotswap-cmd}"
mkdir -p "${CMD_DIR}"

if [ ! -d "${TARGET_ENGINE_DIR}" ]; then
  TARGET_ENGINE_DIR="${TARGET_ENGINE_DIR}" bash "${SCRIPT_DIR}/install_hotswap_engine.sh"
fi

export OPEN_RSI_CONTROL_TOKEN="${OPEN_RSI_CONTROL_TOKEN:-redrsi-local-hotswap-token}"
export OPEN_RSI_V12_CMD_DIR="${CMD_DIR}"
export OPEN_RSI_ENGINE_GENERATION="gen0"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${TARGET_ENGINE_DIR}/.vllm_compile_cache}"
export PYTHONPATH="${TARGET_ENGINE_DIR}:${REDRSI_ROOT}:${PYTHONPATH:-}"
exec "${PYTHON_BIN}" -m redrsi_serve.vllm_entrypoint --model "${MODEL_PATH}" --host "${HOST}" --port "${PORT}" \
  --worker-extension-cls redrsi_serve.vllm_worker_extension.RSIWorkerExtension "$@"
