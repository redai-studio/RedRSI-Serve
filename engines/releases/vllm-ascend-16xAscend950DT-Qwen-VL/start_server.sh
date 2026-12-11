#!/usr/bin/env bash
# One-Click Production & 3-Way Ablation Launch Script for vllm-ascend-16xAscend950DT-Qwen-VL
# Usage:
#   MODEL_PATH=/path/to/models/Qwen-VL ./start_server.sh                        # Default: Full RedRSI-Serve (Optimized Deploy + Patched Engine)
#   MODE=vanilla-engine MODEL_PATH=... ./start_server.sh                           # Ablation (b): Unified Deploy + Vanilla Unpatched Engine
#   MODE=minimal MODEL_PATH=... ./start_server.sh                                  # Ablation (a): Minimal Runnable Deploy + Vanilla Engine
#   MASTER_ADDR=10.x.x.1 NODE_RANK=1 ./start_server.sh                             # Multi-node subordinate worker (adds --headless)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${MODE:-full}"
MODEL_PATH="${MODEL_PATH:-/path/to/models/Qwen-VL}"
PORT="${PORT:-30000}"
PYTHON_BIN="${PYTHON_BIN:-$(ls /usr/local/python3.*/bin/python3 2>/dev/null | head -n1 || which python3)}"
VANILLA_ENGINE_DIR="${VANILLA_ENGINE_DIR:-/vllm-workspace/vllm-ascend}"
PATCHED_ENGINE_DIR="${PATCHED_ENGINE_DIR:-$SCRIPT_DIR/engine_patched}"

if [ "$MODE" = "full" ]; then
  if [ ! -d "$PATCHED_ENGINE_DIR" ]; then
    SOURCE_ENGINE_REPO="$VANILLA_ENGINE_DIR" TARGET_ENGINE_DIR="$PATCHED_ENGINE_DIR" bash "$SCRIPT_DIR/install_engine.sh"
  fi
  export PYTHONPATH="$PATCHED_ENGINE_DIR:/vllm-workspace/vllm:${PYTHONPATH:-}"
else
  export PYTHONPATH="$VANILLA_ENGINE_DIR:/vllm-workspace/vllm:${PYTHONPATH:-}"
fi

if [ -d /usr/local/cuda-13.0/bin ]; then
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
  export PATH="/usr/local/cuda-13.0/bin:${PATH:-}"
elif [ -d /usr/local/cuda/bin ]; then
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  export PATH="/usr/local/cuda/bin:${PATH:-}"
fi

export VLLM_PLUGINS="${VLLM_PLUGINS:-ascend,ascend_kv_connector,ascend_model,ascend_model_loader,ascend_service_profiling,arctic_inference}"
export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-1}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1024}"
export MOE_COMM_TYPE="${MOE_COMM_TYPE:-ALLGATHERREDUCESCATTER}"
export ASCEND_VLLM_ENABLE_GDN_FUSED_IN_PROJ="${ASCEND_VLLM_ENABLE_GDN_FUSED_IN_PROJ:-1}"
export ASCEND_VLLM_REUSE_PREFILLED_TOKENS="${ASCEND_VLLM_REUSE_PREFILLED_TOKENS:-1}"
export ASCEND_VLLM_PREFILL_SKIP_SPEC_TOKENS="${ASCEND_VLLM_PREFILL_SKIP_SPEC_TOKENS:-1}"
export VLLM_ASCEND_DEVICE_SEQ_LENS="${VLLM_ASCEND_DEVICE_SEQ_LENS:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}"

MULTINODE_ARGS=()
if [ -n "${MASTER_ADDR:-}" ]; then
  MULTINODE_ARGS+=(--data-parallel-address "$MASTER_ADDR" --data-parallel-rpc-port "${MASTER_RPC_PORT:-13399}")
  if [ "${NODE_RANK:-0}" != "0" ]; then
    MULTINODE_ARGS+=(--headless --data-parallel-start-rank "${DP_START_RANK:-1}")
  fi
fi

echo "[RedRSI-Serve vllm-ascend-16xAscend950DT-Qwen-VL] Launching vLLM-Ascend (MODE=$MODE) on port $PORT ..."
if [ "$MODE" = "minimal" ]; then
  exec "$PYTHON_BIN" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
      --host 0.0.0.0 --port "$PORT" \
      "${MULTINODE_ARGS[@]}" \
      --trust-remote-code \
      --quantization ascend \
      --tensor-parallel-size 4 \
      --data-parallel-size 1 \
      --enable-expert-parallel \
      --max-model-len 163840 \
      --max-num-seqs 32 \
      --max-num-batched-tokens 32768 \
      --gpu-memory-utilization 0.88
else
  exec "$PYTHON_BIN" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
      --host 0.0.0.0 --port "$PORT" \
      "${MULTINODE_ARGS[@]}" \
      --trust-remote-code \
      --quantization ascend \
      --tensor-parallel-size 2 \
      --data-parallel-size 2 \
      --enable-expert-parallel \
      --max-model-len 163840 \
      --max-num-seqs 80 \
      --max-num-batched-tokens 69888 \
      --gpu-memory-utilization 0.90 \
      --enable-prefix-caching \
      --async-scheduling \
      --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,8,12,16,20,24,28,32,36,40,44,48,56,64,72,80,96]}' \
      --additional-config '{"enable_matmul_nz":true,"enable_cpu_binding":true,"enable_shared_expert_dp":true,"enable_fused_mc2":0,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":true,"enable_super_kernel":false}}' \
      --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"use_local_argmax_reduction":true}'
fi
