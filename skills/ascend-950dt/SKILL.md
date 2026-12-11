---
name: ascend-950dt
description: Huawei Ascend 950DT (A5 / CANN 9.2 / torch_npu / triton_ascend / vllm-ascend & SGLang-NPU) single-node and multi-node inference optimization playbook distilled from 460+ real 950DT RSI rounds.
---

# Ascend 950DT (`A5` / `Ascend950DT_9582`) Inference Optimization Playbook (`vllm-ascend` & `SGLang`)

## 1. Hardware & Runtime Fundamentals (`Ascend 950DT`)
- Each `Ascend950DT` NPU provides **96 GB HBM**, Cube cores (MXFP8 / W4A8 MXFP4 / BF16 matrix engines), AI Vector (AIV) cores (`216 KB` Unified Buffer limit per AIV core — keep Triton `BLOCK_N` / `num_stages` within UB budget!), and 4×400Gbps UB/RoCEv2 interconnect.
- **CRITICAL DEVICE RULE**: Never call unguarded `torch.cuda.*` or import CUDA-only backends (`flashinfer`, `trtllm`, `cutedsl`, `deep_gemm` CUDA). Notice `torch_npu` sets `Tensor.is_cuda = True` while `torch.version.cuda is None` — always guard CUDA-only branches with `torch.version.cuda is not None` and pass `disable=torch.version.cuda is None` to `torch.compile`.

## 2. Battle-Tested `vllm-ascend` Optimizations on Ascend 950DT (`Qwen-Next` & `DS-V4.1`)
### 2.1 High-Leverage `env_overrides` (Zero Source Diff!)
- **Host-Device Dispatch & Tokenizer Pipeline**:
  - `"TASK_QUEUE_ENABLE": "2"` (upgrades CANN task queue from level-1 to dual-thread async level-2 pipeline — cuts ARM CPU host dispatch latency!)
  - `"HCCL_OP_EXPANSION_MODE": "AIV"` (schedules HCCL collectives on AI Vector cores instead of AI CPU!)
  - `"HCCL_BUFFSIZE": "1024"` (or `"1800"` / `"2048"` for large MoE EP / Decode collectives)
  - `"TOKENIZERS_PARALLELISM": "true"`, `"RAYON_NUM_THREADS": "4"`, `"OMP_NUM_THREADS": "4"`
- **Model-Specific Native `vllm-ascend` Env Switches**:
  - For **Qwen-Next / Qwen-VL**:
    - `"MOE_COMM_TYPE": "ALLGATHERREDUCESCATTER"` (pair with `enable_fused_mc2: 0` in `additional_config` to lift the 16K token limit and overlap MoE communication!)
    - `"ASCEND_VLLM_ENABLE_GDN_FUSED_IN_PROJ": "1"`
    - `"ASCEND_VLLM_REUSE_PREFILLED_TOKENS": "1"`
    - `"ASCEND_VLLM_PREFILL_SKIP_SPEC_TOKENS": "1"`
    - **CRITICAL V2 RUNNER RULE**: Keep `"VLLM_USE_V2_MODEL_RUNNER": "1"` on hybrid GDN / PLE models (`PLE offload requires model runner v2`), and if `w4a8_mxfp4.py` raises `aclnnSwigluGroupQuant ... Check yOut != nullptr failed` under `EP>1` when a shard gets 0 routed tokens, guard `hidden_states.shape[0] == 0` in `vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py` (`apply_gmm1_act_quant`).
    - Always filter `VLLM_PLUGINS="ascend,ascend_kv_connector,ascend_model,ascend_model_loader,ascend_service_profiling,arctic_inference"` on Ascend 950DT images so broken third-party gRPC servicer plugins are skipped, and launch multi-node headless DP peers via `python -m vllm.entrypoints.cli.main serve <model> ... --headless --data-parallel-start-rank <N>`.

### 2.2 High-Leverage `vllm-ascend` `launch_overrides`
- **Asynchronous Scheduling & Batch Sizing**:
  - `"async_scheduling": true` (zero-bubble async scheduler overlap!)
  - `"max_num_batched_tokens": 32768` (or `65536` for 16K-32K prefill batches), `"max_num_seqs": 64` (or `96`), `"gpu_memory_utilization": 0.90`
- **ACLGraph / NPUGraphEx Static Decode Capture**:
  - `"compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4, 8, 16, 32, 64]}`
  - `"additional_config"`:
    - For `Qwen-Next`: `{"enable_matmul_nz": true, "enable_cpu_binding": true, "enable_shared_expert_dp": true, "enable_fused_mc2": 0, "enable_flashcomm1": true, "multistream_overlap_shared_expert": true, "ascend_compilation_config": {"fuse_norm_quant": false, "enable_npugraph_ex": true, "enable_static_kernel": true, "enable_super_kernel": false}}`
    - For `DS-V4.1`: `{"enable_cpu_binding": true, "multistream_overlap_shared_expert": true, "enable_shared_expert_dp": true, "enable_flashcomm1": true, "ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": false}}`
- **Lossless Native Speculative Decoding (`MTP` / `DSpark`)**:
  - For `Qwen-Next` / `Qwen-VL`: `"speculative_config": {"method": "mtp", "num_speculative_tokens": 3, "use_local_argmax_reduction": true}`
  - For `DS-V4.1`: `"speculative_config": {"method": "dspark", "num_speculative_tokens": 5, "enforce_eager": true}` or `{"method": "mtp", "num_speculative_tokens": 1, "enforce_eager": true}`
- **1P1D Disaggregated Prefill-Decode (`pd_disaggregation`)**:
  - On 2×4 NPU nodes (`nnodes=2`) with `Qwen-Next`, setting `"pd_disaggregation": true` deploys Node 0 as dedicated TP4 Prefill (`kv_producer`) + `route_server` and Node 1 as dedicated TP4 Decode (`kv_consumer` with `MooncakeConnectorV2` RDMA KV transfer)!

### 2.3 Proven Bit-Exact `vllm_ascend` Source & Triton Kernel Targets (`INSPECT_SOURCE:` first!)
1. **Zero-Sync Fast Top-K / Top-P Sampler (`vllm_ascend/worker/v2/sample/apply_top_k_top_p.py`)** — **`4.51x` sampler speedup (`-1.89 ms/step`), 0.0 numerical error**:
   - Upstream `_apply_top_k_top_p_pytorch` runs full-vocab `[B, 129K..248K]` `sort + cumsum`. When `0 < max_k <= 1024`, extract `torch.topk(logits, max_k, dim=-1)` first and compute `softmax + cumsum` mask strictly inside `[B, max_k]`, avoiding full-vocab sort and avoiding NPU->CPU `.item()` sync!
2. **Channel-Contiguous MTP Speculative PLE Short-Conv Triton Kernel (`ple.py` / `triton_ple_spec.py`)** — **`4.96x` speedup (`860us -> 93us`)**:
   - `mode == "spec"` in `ple.py` falls back to `upstream_ple_conv` with non-contiguous gather; replace with a channel-contiguous `triton` 1D depthwise conv kernel (`tl.float32` accumulation, `torch.equal` bit-exact).
3. **QSA `FIA` `split_crossing` & GBSA Metadata Reuse (`attention_dispatch.py` & `gbsa.py`)** — **`2.5x–3.8x` speedup**:
   - Reuse identical QSA GBSA metadata tensors across QSA layers within the same forward step to eliminate repeated `AI_CPU` metadata construction ops.
4. **DS-V4.1 Indexer & Dequant Hotpaths (`vllm_ascend/models/deepseek_v41/indexer.py`, `compressor.py`, `dspark.py`)**:
   - Eliminate redundant `.contiguous()` / host `.item()` syncs and fuse FP32 head-weighted ReLU reductions in Triton (`BLOCK <= 256` to fit 216KB AIV UB!).

## 3. 4×4 (16-NPU) Asymmetric PD Disaggregation Playbook (`pd_disaggregation: true` on `Qwen-VL`)
On 4-node (`4×4 = 16` NPUs) long-context (~40K avg input) multimodal agent workloads:
1. **Asymmetric `12P:4D` (`6×P2 + 1×D4`) Disaggregation**: Eliminates symmetric `8P:8D` prefill queueing avalanche while keeping dedicated `FULL_DECODE_ONLY` static-graphed Decode capacity paired with `MTP=4` speculative verification.
2. **`TP=2` Sharded Sparse Lightning Indexer & Hybrid KV/GDN Prefix Cache Checkpointing**: Shards `O(T_q × T_kv)` sparse attention indexing geometrically across `TP=2` ranks and protects hybrid linear-attention Mamba/GDN prefix state checkpoints across multi-turn sessions.
3. **Zero-Copy Sequence Parallel, Single-Byte `uint8` MoE AllGather, & Shared Host DDR5 ViT Embedding Cache**: Eliminates per-layer SP shard copies and multi-megabyte ZMQ multimodal IPC serialization, enabling lossless `max_num_seqs=2` prefill co-batching with SRPT scheduling and disjoint NUMA core pinning.
