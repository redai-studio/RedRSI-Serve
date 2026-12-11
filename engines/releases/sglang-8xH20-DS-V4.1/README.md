# `sglang-8xH20-DS-V4.1` — RedRSI-Serve Lossless Optimized Engine Release

[中文说明](./README_zh.md)

## 1. Public Base-Engine Starting Point & Paper Benchmark

- **Target Cluster & Accelerator**: 8× NVIDIA H20 (141GB HBM3e, NVSwitch, Compute-Bound SM90)
- **Evaluated Model**: `DS-V4.1 (685B Sparse MLA + MoE)`
- **Public Base Engine**: `SGLang` ([`https://github.com/sgl-project/sglang.git`](https://github.com/sgl-project/sglang.git))
- **Starting Commit / Tag**: `baa9befa3815 (public SGLang v0.4.6 / main)`
- **Technical Report Reference**: Table 3 (Online `1.27×`), Table 4 (Batch `2.03×`), Appendix D Table 9 (Roofline Sign Reversal), & Figure 15(b) (`282`-Round Evolution)
- **Verified Lossless Performance**: Online: `709.5 -> 898.6 tok/s` (**`1.27×`**, vs. `1.00×` Direct-Goal & `1.02×` Sequential); Batch: `504.3 -> 1026.1 tok/s` (**`2.03×`**, $\overline{\Delta p} = 0.0000$)
- **Contents Policy**: 100% public upstream starting point + standalone open-source [`engine.patch`](./engine.patch) (zero proprietary weights, zero lossy KV quantization, zero accuracy drift).

## 2. Modifications Relative to Public `SGLang`

| Modified Engine File(s) / Layer | Optimization Summary vs. Public Base Engine |
| :--- | :--- |
| `python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py` & `fp4_indexer.py` | Hardware-roofline-specific quantized sparse indexer (`sparse_q8` / vectorized KV cache dequantization) tailored for H20's high HBM3e bandwidth-to-FLOP ratio (a verified roofline sign-reversal optimization in Appendix D Table 9). |
| `python/sglang/kernels/ops/layernorm/hc_combine_norm.py`, `mhc.py` & `mhc_post_split_h.py` | Fused multi-stream Hyper-Connections (`mHC`) split/combine + RMSNorm Triton kernels eliminating intermediate HBM round-trips. |
| `python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py` & `dsv41_sparse.py` | SM90 H20-calibrated CUTLASS MoE GEMM tactic selection and zero-sync sparse attention top-k dispatch. |

## 3. One-Click Installation, Launch & Lossless Verification

```bash
cd engines/releases/sglang-8xH20-DS-V4.1

# 1) Clone isolated public base engine worktree & apply engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) Launch RedRSI-Serve optimized server (MODE=full by default; use MODE=vanilla-engine or MODE=minimal for ablations)
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) Run end-to-end deterministic greedy + logprob (Δp) lossless verification
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
