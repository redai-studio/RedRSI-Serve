---
name: parallel-topology-and-comm
description: Multi-GPU parallel topology (TP/DP/EP/Attn-DP) and collective communication (NCCL NVLS, MNNVL, SymmMem, Custom AllReduce) optimization guide for SGLang & vLLM.
---

# Parallel Topology & Collective Communication Skill

## 1. When to Prioritize This Dimension
- **PCIe-only 8-GPU nodes**: Cross-GPU `RING_LL` AllReduce latency dominates both prefill and decode when `tp_size=8`. Shrinking the AllReduce domain via `tp_size=4, dp_size=2, ep_size=4` (when model memory & KV head divisibility permit) often yields **+40% to +100% throughput**, **PROVIDED you co-scale `mem_fraction_static: 0.78` + `max_running_requests: 128, cuda_graph_max_bs_decode: 128` + `chunked_prefill_size: 8192, max_prefill_tokens: 8192`**! (Leaving `mem_fraction_static <= 0.65` under `tp_size=4` starves KV/Mamba cache because per-GPU weight footprint doubles!).
- **Small/Medium Dense or Hybrid-Attention Models (`num_key_value_heads <= 4`, e.g. `Qwen-27B`)**: `tp_size` cannot exceed `num_key_value_heads` without GQA KV replication; `tp_size=4, dp_size=2` (or `tp_size=2, dp_size=4`) utilizes all 8 GPUs cleanly.
- **Large MoE Models on High-Bandwidth Nodes (e.g. `8×H20` / `8×H800`)**: Scaling `tp_size` up to `8` distributes expert weights & FLOPs across all 8 GPUs while freeing HBM for larger KV pools and larger `chunked_prefill_size`.

## 2. Hard SGLang Topology Invariants (Verify Before Proposing!)
1. **Total GPU Product**: `tp_size * dp_size <= gpu_count` (unless `enable_dp_attention` / `attn_dp_size` shares the `tp_size` world, where `tp_size` equals total GPUs and `tp_size % attn_dp_size == 0`).
2. **MoE `ep_size` Constraint**: Without an explicit all-to-all backend (`moe_a2a_backend == "none"`), SGLang enforces **`ep_size in {1, tp_size}`**! Never set `tp_size=2, ep_size=4` without matching `ep_size=2` or `ep_size=1`.
3. **Two-Batch Overlap (`enable_two_batch_overlap`)**: Requires either an EP all-to-all backend (`deepep`) OR `attn_dp_size > 1` (`enable_dp_attention`). Never flip `enable_two_batch_overlap=True` alone on plain TP/EP.
4. **Blockscale MoE Tile Alignment**: Check `moe_intermediate_size / (tp_size if ep_size == 1 else 1)`: gated SwiGLU row count `2 * local_inter` must be a multiple of `128` for CUTLASS blockscale swizzling. Using `ep_size == tp_size` keeps full `moe_intermediate_size` per expert rank and avoids row-padding assertions.

## 3. Collective Communication Levers
- **Hopper NVSwitch (`H800` / `H20`)**:
  - `enable_flashinfer_allreduce_fusion=True` / `flashinfer_allreduce_fusion_backend="mnnvl"` or `"trtllm"`: Fuses AllReduce + Residual + RMSNorm into a single kernel launch. Note: when setting `flashinfer_allreduce_fusion_backend`, ensure the corresponding enable flag exists in `server_args_schema`.
  - `enable_nccl_nvls=True`: Hardware multicast reduction on NVSwitch; measure empirically as gains depend on message size (`chunked_prefill_size`).
  - **Custom AllReduce + CUDA Graph Caution**: On `H20` / `Qwen3-MoE`, `disable_custom_all_reduce=False` or `enable_symm_mem=True` (with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) can fail during CUDA Graph capture (`custom_all_reduce.cuh:350` or `MemPool expandable_segments`). Never re-enable if baseline set `disable_custom_all_reduce=True` for graph safety.
