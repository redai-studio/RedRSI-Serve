#!/usr/bin/env bash
# One-Click Production & 3-Way Ablation Launch Script for sglang-8xH800-Qwen-Next
# Usage:
#   MODEL_PATH=/path/to/models/Qwen-Next ./start_server.sh                        # Default: Full RedRSI-Serve (Optimized Deploy + Patched Engine)
#   MODE=vanilla-engine MODEL_PATH=... ./start_server.sh                           # Ablation (b): Unified Deploy + Vanilla Unpatched Engine
#   MODE=minimal MODEL_PATH=... ./start_server.sh                                  # Ablation (a): Minimal Runnable Deploy + Vanilla Engine
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${MODE:-full}"
MODEL_PATH="${MODEL_PATH:-/path/to/models/Qwen-Next}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
  for cand in /opt/sglang/bin/python /opt/sglang/bin/python /root/miniconda3/bin/python "$(which python3)"; do
    if [ -x "$cand" ] && "$cand" -c "import torch" >/dev/null 2>&1; then
      PYTHON_BIN="$cand"
      break
    fi
  done
fi

VANILLA_ENGINE_DIR="${VANILLA_ENGINE_DIR:-}"
if [ -z "$VANILLA_ENGINE_DIR" ]; then
  for r in /opt/sglang /workspace/sglang /sgl-workspace/sglang; do
    if [ -d "$r/.git" ]; then
      VANILLA_ENGINE_DIR="$r"
      break
    fi
  done
fi
PATCHED_ENGINE_DIR="${PATCHED_ENGINE_DIR:-$SCRIPT_DIR/engine_patched}"

if [ "$MODE" = "full" ]; then
  if [ ! -d "$PATCHED_ENGINE_DIR" ]; then
    SOURCE_ENGINE_REPO="$VANILLA_ENGINE_DIR" TARGET_ENGINE_DIR="$PATCHED_ENGINE_DIR" bash "$SCRIPT_DIR/install_engine.sh"
  fi
  export PYTHONPATH="$PATCHED_ENGINE_DIR/python:$PATCHED_ENGINE_DIR:${PYTHONPATH:-}"
else
  export PYTHONPATH="$VANILLA_ENGINE_DIR/python:$VANILLA_ENGINE_DIR:${PYTHONPATH:-}"
fi

if ! "$PYTHON_BIN" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
  if [ -d /usr/local/cuda-13.0/compat ]; then
    export LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat:${LD_LIBRARY_PATH:-}"
  fi
fi

if [ -d /usr/local/cuda-13.0/bin ]; then
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
  export PATH="/usr/local/cuda-13.0/bin:${PATH:-}"
elif [ -d /usr/local/cuda/bin ]; then
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  export PATH="/usr/local/cuda/bin:${PATH:-}"
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[RedRSI-Serve sglang-8xH800-Qwen-Next] Launching SGLang (MODE=$MODE) on $HOST:$PORT ..."
if [ "$MODE" = "minimal" ]; then
  exec "$PYTHON_BIN" -m sglang.launch_server \
      --model-path "$MODEL_PATH" --host "$HOST" --port "$PORT" \
      --trust-remote-code \
      --tp-size 8 \
      --dp-size 1 \
      --ep-size 8 \
      --mem-fraction-static 0.65 \
      --max-running-requests 64 \
      --chunked-prefill-size 16384 \
      --max-prefill-tokens 16384 \
      --cuda-graph-max-bs-decode 64
else
  exec "$PYTHON_BIN" -m sglang.launch_server \
      --model-path "$MODEL_PATH" --host "$HOST" --port "$PORT" \
      --trust-remote-code \
      --tp-size 4 \
      --dp-size 2 \
      --ep-size 4 \
      --enable-symm-mem \
      --enable-nccl-nvls \
      --chunked-prefill-size 8192 \
      --max-prefill-tokens 16384 \
      --mamba-radix-cache-strategy extra_buffer \
      --enable-cudagraph-gc \
      --max-running-requests 128 \
      --cuda-graph-max-bs-decode 128 \
      --mem-fraction-static 0.78
fi
