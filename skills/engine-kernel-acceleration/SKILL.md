---
name: engine-kernel-acceleration
description: High-impact lossless engine & Triton/CUDA/Ascend kernel optimization playbook across 5 orthogonal sub-tracks, avoiding CUDA-Graph Python traps.
---

# Lossless Engine & Kernel Acceleration Playbook (`v9.5.0`)

To achieve genuine **engine-intrinsic speedup (`Config 2 / Config 1 > 1.05x ~ 1.30x`)** under identical deployment parameters, every candidate MUST reduce either **(A) GPU HBM traffic / kernel launch count inside execution** or **(B) CPU scheduling / metadata / host-device sync wall time outside CUDA Graph**.

## 🚫 Fatal Zero-Gain Traps (Strictly Forbidden — Preflight Blocked)
1. **CUDA Graph Python Illusion**: Inside `nn.Module.forward` / `RMSNorm.forward_cuda` / `FusedMoE.forward` / `Attention.forward`, Python `if` branches, `os.environ` lookups, and Python attribute caches execute **ONLY ONCE during CUDA Graph capture** and **ZERO TIMES during steady-state Decode replay**! Caching Python attributes inside graphed layers produces `0.00%` speedup.
2. **No-Op `.contiguous()` Guards**: `x[..., :D].contiguous()` when `x.shape[-1] == D` and `x.is_contiguous()` is ALREADY a zero-copy C++ no-op in PyTorch (`return *this`). Wrapping it in `if x.shape[-1] != D:` saves 0 GPU cycles.
3. **Dead Backend / Dead Architecture Edits**: Check `accepted_launch` and `model_type` first! Never edit `fused_moe_triton_kernels.py` if `moe_runner_backend` is `flashinfer_cutlass` / `flashinfer_mxfp4` / `deep_gemm`, and never edit MoE files on pure Dense models.

## 🎯 Five Orthogonal High-Yield Engine Sub-Tracks

### Sub-Track 1: `cpu_scheduler_and_runner_overhead` (Outside CUDA Graph — Runs Every Step!)
- **Where**: `sglang/srt/managers/scheduler.py`, `schedule_batch.py`, `model_executor/forward_batch_info.py`, `model_executor/model_runner.py`, `sampling/sampling_batch_info.py` (or `vllm/v1/worker/gpu_model_runner.py`, `vllm_ascend/worker/v2/*`).
- **What actually speeds up E2E**:
  - Eliminate redundant `.tolist()`, `.item()`, `.cpu()`, or repeated `torch.tensor(..., device=device)` host-to-device copies per step in `ScheduleBatch.prepare_for_decode` / `ForwardBatch.init_new` (e.g., use `pin_memory` + `non_blocking=True` or preallocated device buffers).
  - Skip unnecessary penalty/logit-bias/grammar/logprob metadata preparation when all requests in the batch are greedy (`is_all_greedy` and `return_logprob=False`).
  - Reduce per-step Python loop overhead in `process_batch_result_decode` / detokenizer IPC batching.

### Sub-Track 2: `sampler_and_logits_hotpath` (Runs Every Step, Often Outside Graph or Bandwidth-Heavy!)
- **Where**: `sglang/srt/layers/sampler.py`, `sglang/srt/layers/logits_processor.py`, `vllm_ascend/worker/v2/sample/apply_top_k_top_p.py`.
- **What actually speeds up E2E**:
  - **Greedy Fastpath (`is_all_greedy` & `not return_logprob`)**: Bypass full-vocab FP32 `div_(temperatures)` + `softmax` / `log_softmax` (`[BS, 151936]` = 120MB HBM write+read per step!) and invoke direct `torch.argmax(logits, dim=-1)`! (100% mathematically identical for greedy decoding!)
  - When `return_logprob=True` and greedy, compute `argmax` + gathered target logit `logsumexp` in one fused pass without materializing a full `[BS, V]` FP32 `probs` + `logprobs` pair of tensors.
  - On Ascend/vLLM, bypass full-vocab `torch.sort` when `k <= 64` or `p == 1.0`.

### Sub-Track 3: `attention_and_linear_attn_metadata` (Cross-Layer & Hybrid GDN / MLA / QSA Hotpaths!)
- **Where**: `sglang/srt/models/*.py` (e.g., `Qwen-27B` / `Qwen-Next` / `DS-V4.1` model backbones), `layers/attention/fla/*.py` (`fused_gdn_gating`, `layernorm_gated`, `l2norm`, `chunk.py`, `fused_recurrent.py`).
- **What actually speeds up E2E**:
  - **Cross-Layer Shared Metadata**: Models have 36–64 layers sharing identical `cu_seqlens`, position masks, or GDN/MLA step indices per forward pass — compute once on `forward_batch` or layer 0 and reuse across all layers instead of launching 40+ duplicate small metadata kernels!
  - **Hybrid Linear-Attention / GDN Epilogue & Prologue Fusion**: Fuse elementwise chains (`fused_gdn_gating` softplus+exp, `l2norm` + scale, `RMSNormGated` + SiLU, Q/K per-head RMSNorm) into single Triton kernels with vectorized `tl.float32` accumulation.

### Sub-Track 4: `kernel_epilogue_prologue_fusion` (GPU HBM Round-Trip Elimination!)
- **Where**: `layers/layernorm.py`, `layers/quantization/fp8_kernel.py`, `layers/activation.py`, model-specific projections (`sglang/srt/models/*.py`).
- **What actually speeds up E2E**:
  - Fuse `Residual Add + RMSNorm + Per-Token-Group FP8/FP4 Quant` or `SiLU-and-Mul + Quant` so intermediate BF16 `[M, K]` tensors never round-trip through HBM during Prefill & Decode!
  - Fuse two separate Q and K RMSNorm kernel launches on strided `qkv` slices into a single Triton kernel launch (`_fused_qk_rmsnorm_kernel`) reading `q` and `k` in-place without `.contiguous()` copies!

### Sub-Track 5: `comm_and_symmmem_fastpath` (Multi-GPU Collective & Fusion Envelope!)
- **Where**: `layers/flashinfer_comm_fusion.py`, `distributed/communication_op.py`, `layers/dp_attention.py`, `layers/moe/fused_moe_triton/layer.py`.
- **What actually speeds up E2E**:
  - Place `tensor_model_parallel_all_reduce` inside `use_symmetric_memory` when FlashInfer fused AllReduce+RMSNorm is active so output lands in symm-mem buffer and fuses with the next layer's input RMSNorm!
  - Eliminate redundant `.clone()` / `.contiguous()` tensor allocations before `reduce_scatter` / `all_gather` when input views are already contiguous along slice dims.

## ✅ Mandatory Verification Contract (`test_content`)
- For GPU/Triton kernel fusions: include a fast standalone `test_content` script checking `torch.allclose` AND timing `10 warmup + 50 timed` iterations on actual model hidden dims `(M=64, K=hidden_size)` and `(M=4096, K=hidden_size)`.
- Remember Triton rule: ALWAYS cast `bf16`/`fp16` to `tl.float32` before `tl.sigmoid`, `tl.exp`, `tl.log`, `tl.rsqrt`, or `tl.sum`!
