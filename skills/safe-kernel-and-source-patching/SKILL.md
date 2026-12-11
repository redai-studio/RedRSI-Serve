---
name: safe-kernel-and-source-patching
description: High-success source patching via exact search/replace blocks, signature-safe wrappers, Triton dtype rules, and micro-benchmark gating.
---

# Safe Source Patching & Triton Kernel Fusion Skill

## 1. Prefer Direct Engine Edits via `search_replace_blocks` Over `sitecustomize.py`
- **Avoid brittle `sitecustomize.py` import hooks**: Overwriting `python/sitecustomize.py` across rounds clobbers earlier adopted hooks, triggers recursive `transformers` lazy-import crashes (`ImportError: GenerationMixin`), or fails `import sitecustomize` when `PYTHONPATH` differs.
- **Edit actual engine files directly** using `search_replace_blocks`:
  ```json
  "search_replace_blocks": [
    {
      "file": "python/sglang/srt/layers/layernorm.py",
      "search": "exact existing lines copied verbatim from hot_file_snippets",
      "replace": "clean drop-in replacement lines"
    }
  ]
  ```
  Exact `search_replace_blocks` never fail due to stale unified-diff line numbers!

## 2. Signature & Tensor-Rank Safety Rules
1. **Exact Signature Preservation**: Never guess internal function signatures (e.g. `select_experts`, `get_moe_configs`, `silu_and_mul`, `RMSNorm.forward_cuda`). Read the exact `def ...` signature from `target_digest` / `hot_file_snippets`, preserve all positional/keyword defaults (`*args, **kwargs`), and handle both `2D [N, D]` and `3D [B, H, D]` tensor shapes (`sgl_kernel.rmsnorm` strictly requires 2D!).
2. **Triton `bf16` Transcendental Rule**: In Triton, `tl.sigmoid(x)`, `tl.exp(x)`, and reductions (`tl.sum`) **MUST** cast `bf16/fp16` inputs to `tl.float32` first (`xf = x.to(tl.float32); s = tl.sigmoid(xf)`), then cast back at store! Calling `tl.sigmoid` directly on `bf16` causes `triton.compiler.errors.CompilationError`.

## 3. Mandatory Micro-Benchmark Speedup Gate (`test_content`)
A custom Triton or PyTorch fusion that compiles and passes `torch.allclose` can STILL be **5%–60% slower** than vendor C++/CUDA (`sgl_kernel` / `FlashInfer`) on real batch shapes!
Every source/kernel patch `test_content` **MUST**:
1. Test numerical equivalence (`torch.allclose(..., rtol=1e-2, atol=1e-2)`) on the **actual model hidden/expert dimensions** (including both decode small-`M` and prefill large-`M` shapes), AND
2. Benchmark CUDA event latency (`torch.cuda.Event(enable_timing=True)`, 10 warmup + 50 timed iterations) of **new implementation vs original implementation**, asserting `new_ms <= orig_ms * 0.98` (at least 2% faster on target shape, and no regression on fallback shape)! If slower, `exit(1)` in `apply` (`5s` fail-fast) instead of wasting `200s` on a full server restart!
