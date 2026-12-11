#!/usr/bin/env bash
# One-Click Production & Controlled Ablation Launcher for vllm-8xH800-Qwen-27B
# Modes: MODE=full (default: RedRSI-Serve patched engine + optimal config)
#        MODE=vanilla-engine (unpatched public base engine + optimal config)
#        MODE=minimal (out-of-the-box 1.00x base engine default)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${MODE:-full}"
MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH=/path/to/model}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "${PYTHON_BIN}" ]; then
  for cand in /opt/vllm/bin/python /opt/vllm/bin/python3 /usr/local/python3.*/bin/python3 /root/miniconda3/bin/python "$(command -v python3 || true)"; do
    if [ -n "${cand}" ] && [ -x "${cand}" ] && "${cand}" -c "import torch, vllm" >/dev/null 2>&1; then
      PYTHON_BIN="${cand}"
      break
    fi
  done
fi
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"

VANILLA_ENGINE_DIR="${VANILLA_ENGINE_DIR:-}"
if [ -z "${VANILLA_ENGINE_DIR}" ]; then
  for r in /opt/vllm /workspace/vllm /vllm-workspace/vllm; do
    if [ -d "${r}/.git" ]; then
      VANILLA_ENGINE_DIR="${r}"
      break
    fi
  done
fi
PATCHED_ENGINE_DIR="${PATCHED_ENGINE_DIR:-${SCRIPT_DIR}/engine_patched}"

if [ "${MODE}" = "full" ]; then
  if [ ! -d "${PATCHED_ENGINE_DIR}" ]; then
    SOURCE_ENGINE_REPO="${VANILLA_ENGINE_DIR}" TARGET_ENGINE_DIR="${PATCHED_ENGINE_DIR}" bash "${SCRIPT_DIR}/install_engine.sh"
  fi
  export PYTHONPATH="${PATCHED_ENGINE_DIR}:${PYTHONPATH:-}"
elif [ -n "${VANILLA_ENGINE_DIR}" ]; then
  export PYTHONPATH="${VANILLA_ENGINE_DIR}:${PYTHONPATH:-}"
fi

if [ "${MODE}" = "minimal" ]; then
  exec "${PYTHON_BIN}" -m vllm.entrypoints.openai.api_server --model "${MODEL_PATH}" --host "${HOST}" --port "${PORT}" --trust-remote-code --tensor-parallel-size 8
fi

exec "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server --model "$MODEL_PATH" --host "$HOST" --port "$PORT" --trust-remote-code --tensor-parallel-size 4 --data-parallel-size 2 --max-num-batched-tokens 16384 --max-num-seqs 256 --enable-prefix-caching
