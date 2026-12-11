# `sglang-8xGPU-HM-DS-V4.1` — RedRSI-Serve Lossless Optimized Engine Release

[中文说明](./README_zh.md)

## 1. Public Base-Engine Starting Point & Paper Benchmark

- **Target Cluster & Accelerator**: 8× GPU-HM (High-Memory GPU, High-BW Fabric)
- **Evaluated Model**: `DS-V4.1 (685B Sparse MLA + MoE)`
- **Public Base Engine**: `SGLang` ([`https://github.com/sgl-project/sglang.git`](https://github.com/sgl-project/sglang.git))
- **Starting Commit / Tag**: `baa9befa3815 (public SGLang v0.4.6 / main)`
- **Technical Report Reference**: Table 4 (Batch `4.10×`), Figure 8 (`Exp 1 -> Exp 9`), Figure 14(a) (`476`-Round Evolution), & Appendix F Listing 3
- **Verified Lossless Performance**: Batch: `1125.9 -> 4605.9 tok/s` (**`4.10×` lossless speedup**, $\overline{\Delta p} = 0.0000$); Multi-turn Agentic Serving: **`3.70×` total / `2.26×` pure in-engine code speedup**
- **Contents Policy**: 100% public upstream starting point + standalone open-source [`engine.patch`](./engine.patch) (zero proprietary weights, zero lossy KV quantization, zero accuracy drift).

## 2. Modifications Relative to Public `SGLang`

| Modified Engine File(s) / Layer | Optimization Summary vs. Public Base Engine |
| :--- | :--- |
| `python/sglang/srt/layers/attention/dsv4/v41_indexer/relu_head_sum.py` & `scoring.py` | Fuses 3-pass `[tokens, 32, n]` `relu + mul + sum + masked_fill` into a single Triton kernel and reads host-resident `total_sparse_kv_tokens` to eliminate 61-layer GPU→CPU `.item()` stream synchronizations (Paper Appendix F Listing 3). |
| `python/sglang/srt/distributed/device_communicators/pynccl.py` & `layers/dp_attention.py` | Unlocks `SGLANG_DP_USE_GATHERV` variable-length symmetric-memory collectives across `Attention-DP8 × EP8` with NVLS multicast. |
| `python/sglang/srt/managers/data_parallel_controller.py` & `dsv41_segment_cache.py` | Implements prefix-sticky bounded-load DP routing (`0% -> 74.6%` prefix cache hit rate) and `O(Δ)` incremental multi-turn segment tokenization (`100%` bit-identical token IDs). |

## 3. One-Click Installation, Launch & Lossless Verification

```bash
cd engines/releases/sglang-8xGPU-HM-DS-V4.1

# 1) Clone isolated public base engine worktree & apply engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) Launch RedRSI-Serve optimized server (MODE=full by default; use MODE=vanilla-engine or MODE=minimal for ablations)
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) Run end-to-end deterministic greedy + logprob (Δp) lossless verification
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
