#!/usr/bin/env bash
# One-Click Production & 3-Way Ablation Launch Script for sglang-8xH20-DS-V4.1
# Usage:
#   MODEL_PATH=/path/to/models ./start_server.sh                        # Default: Full RedRSI-Serve (Optimized Deploy + Patched Engine)
#   MODE=vanilla-engine MODEL_PATH=... ./start_server.sh                           # Ablation (b): Unified Deploy + Vanilla Unpatched Engine
#   MODE=minimal MODEL_PATH=... ./start_server.sh                                  # Ablation (a): Minimal Runnable Deploy + Vanilla Engine
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${MODE:-full}"
MODEL_PATH="${MODEL_PATH:-/path/to/models/DS-V4.1}"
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
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export SGLANG_DP_USE_GATHERV="${SGLANG_DP_USE_GATHERV:-true}"
export SGLANG_DP_PREFIX_STICKY_ROUTING="${SGLANG_DP_PREFIX_STICKY_ROUTING:-true}"

echo "[RedRSI-Serve sglang-8xH20-DS-V4.1] Launching SGLang (MODE=$MODE) on $HOST:$PORT ..."
if [ "$MODE" = "minimal" ]; then
  exec "$PYTHON_BIN" -m sglang.launch_server \
      --model-path "$MODEL_PATH" --host "$HOST" --port "$PORT" \
      --trust-remote-code \
      --tp-size 8 \
      --ep-size 8 \
      --attention-backend dsv4 \
      --moe-runner-backend flashinfer_mxfp4 \
      --chunked-prefill-size 4096 \
      --max-running-requests 64 \
      --cuda-graph-max-bs-decode 64 \
      --mem-fraction-static 0.80
else
  exec "$PYTHON_BIN" -m sglang.launch_server \
      --model-path "$MODEL_PATH" --host "$HOST" --port "$PORT" \
      --trust-remote-code \
      --tp-size 8 \
      --ep-size 8 \
      --attn-dp-size 8 \
      --enable-dp-lm-head \
      --enable-dp-attention-local-control-broadcast \
      --enable-shared-experts-attn-tp \
      --attention-backend dsv4 \
      --moe-runner-backend humming \
      --dsa-topk-backend flashinfer \
      --enable-flashinfer-allreduce-fusion \
      --flashinfer-allreduce-fusion-backend trtllm \
      --enable-nccl-nvls \
      --enable-decoder-swa-bounded-replay \
      --num-continuous-decode-steps 4 \
      --chunked-prefill-size 16384 \
      --max-prefill-tokens 16384 \
      --max-running-requests 64 \
      --cuda-graph-max-bs-decode 64 \
      --mem-fraction-static 0.82
fi
