---
name: quant-moe-attention-backends
description: Hardware-aware kernel backend selection for Attention, MoE, Linear-Attention/GDN, and Quantized GEMMs on GPU serving clusters.
---

# Quantization, MoE & Attention Backend Selection Skill

## 1. Always Check Hardware × Precision Compatibility First
Before switching `moe_runner_backend`, `attention_backend`, `decode_attention_backend`, or GEMM backends:
1. Verify the exact flag name AND valid `choices` in `target_digest.server_args_schema` (never guess flag names absent from schema).
2. Verify GPU SM architecture (`SM90` on `H800`/`H20` and `GPU-HM`) and model quantization (`MXFP4`, `FP8`, `BF16`):
   - **Hopper `SM90` (`H800` / `H20`) + `DS-V4.1 MXFP4`**:
     - Keep `moe_runner_backend="flashinfer_mxfp4"` and `attention_backend="dsv4"`.
     - Do **NOT** enable `enable_deepseek_v4_fp4_indexer` or `moe_runner_backend="deep_gemm"` (packed FP4 capture unsupported on SM90).
   - **Hopper `SM90` + `BF16` Fine-Grained MoE (e.g. `Qwen-27B` / `Qwen-Next` BF16)**:
     - `flashinfer_trtllm` and `flashinfer_cutlass` MoE backends require `fp8` quantization — do NOT select them on unquantized BF16 checkpoints!
     - Explore **`decode_attention_backend="flashinfer"`** (replaces FlashAttention split-K + Combine kernel launches in decode, often yielding **+15% to +20%**!).

## 2. Speculative Decoding (`NEXTN` / `MTP` / `EAGLE`)
- Native `NEXTN` / `MTP` requires draft weights present in the checkpoint (`num_nextn_predict_layers >= 1`) AND compatible draft CUDA Graph capture on the target SM architecture.
- If `NEXTN` fails once with `Capture cuda graph failed: cudaErrorIllegalAddress` on a given architecture/quantization combo, immediately blacklist `NEXTN` for the remainder of that run rather than retrying smaller `speculative_num_steps`.
