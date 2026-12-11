# `sglang-8xH800-Qwen-27B` — RedRSI-Serve Lossless Optimized Engine Release

[中文说明](./README_zh.md)

## 1. Public Base-Engine Starting Point & Paper Benchmark

- **Target Cluster & Accelerator**: 8× NVIDIA H800 (80GB HBM3, NVSwitch)
- **Evaluated Model**: `Qwen-27B`
- **Public Base Engine**: `SGLang` ([`https://github.com/sgl-project/sglang.git`](https://github.com/sgl-project/sglang.git))
- **Starting Commit / Tag**: `baa9befa3815 (public SGLang v0.4.6 / main)`
- **Technical Report Reference**: Table 3 & Figure 10(a) — Online Serving
- **Verified Lossless Performance**: `1069.6 -> 5059.3 tok/s` (**`4.73×` lossless speedup**, P50 latency `19.65s -> 4.86s`, vs. `2.31×` Direct-Goal & `3.85×` Sequential; $\overline{\Delta p} = 0.0000$)
- **Contents Policy**: 100% public upstream starting point + standalone open-source [`engine.patch`](./engine.patch) (zero proprietary weights, zero lossy KV quantization, zero accuracy drift).

## 2. Modifications Relative to Public `SGLang`

| Modified Engine File(s) / Layer | Optimization Summary vs. Public Base Engine |
| :--- | :--- |
| `python/sglang/srt/layers/attention/qsa/mqa.py` | Fuses QSA score scaling (`reduced / Scale`) directly into the TileLang MQA reduction kernel, eliminates redundant post-slice contiguous copies, and restricts mask iteration strictly to invalid `[0, prefix) ∪ [suffix, keys)` intervals. |
| `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py` | Tunes Hopper SM90a `fused_moe` tile configurations and avoids redundant intermediate activation casts under `TP4×DP2` concurrency. |
| `python/sglang/srt/managers/scheduler.py` | Eliminates continuous-batching admission stalls and pairs `TP4×DP2` data-parallel attention routing with multi-step speculative decoding CUDA Graphs. |

## 3. One-Click Installation, Launch & Lossless Verification

```bash
cd engines/releases/sglang-8xH800-Qwen-27B

# 1) Clone isolated public base engine worktree & apply engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) Launch RedRSI-Serve optimized server (MODE=full by default; use MODE=vanilla-engine or MODE=minimal for ablations)
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) Run end-to-end deterministic greedy + logprob (Δp) lossless verification
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
