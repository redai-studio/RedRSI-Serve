# `sglang-8xH800-Qwen-Next` — RedRSI-Serve Lossless Optimized Engine Release

[中文说明](./README_zh.md)

## 1. Public Base-Engine Starting Point & Paper Benchmark

- **Target Cluster & Accelerator**: 8× NVIDIA H800 (80GB HBM3, NVSwitch)
- **Evaluated Model**: `Qwen-Next (Hybrid Linear-Attention + MoE)`
- **Public Base Engine**: `SGLang` ([`https://github.com/sgl-project/sglang.git`](https://github.com/sgl-project/sglang.git))
- **Starting Commit / Tag**: `baa9befa3815 (public SGLang v0.4.6 / main)`
- **Technical Report Reference**: Table 3 (Online `1.91×`), Table 4 (Batch `1.79×`), & Figure 9(b) Dynamic vs. Static Ablation
- **Verified Lossless Performance**: Online: `1436.6 -> 2742.9 tok/s` (**`1.91×`**, `2.84s` latency, `96.3%` GPU busy); Batch: `1245.0 -> 2229.6 tok/s` (**`1.79×`**, $\overline{\Delta p} = 0.0000$)
- **Contents Policy**: 100% public upstream starting point + standalone open-source [`engine.patch`](./engine.patch) (zero proprietary weights, zero lossy KV quantization, zero accuracy drift).

## 2. Modifications Relative to Public `SGLang`

| Modified Engine File(s) / Layer | Optimization Summary vs. Public Base Engine |
| :--- | :--- |
| `python/sglang/srt/layers/attention/qsa/mqa.py` | Fused TileLang QSA scaling + sparse boundary-only masking (`O(invalid)` vs. `O(keys)`), eliminating full-row negative-infinity sweeps. |
| `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py` | Optimized SM90a FP8 MoE dispatch kernel scheduling for hybrid GDN + sparse MoE blocks. |
| `python/sglang/srt/managers/scheduler.py` | Hybrid Mamba/GDN chunked-prefill admission & speculative verification graph co-scheduling. |

## 3. One-Click Installation, Launch & Lossless Verification

```bash
cd engines/releases/sglang-8xH800-Qwen-Next

# 1) Clone isolated public base engine worktree & apply engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) Launch RedRSI-Serve optimized server (MODE=full by default; use MODE=vanilla-engine or MODE=minimal for ablations)
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) Run end-to-end deterministic greedy + logprob (Δp) lossless verification
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
