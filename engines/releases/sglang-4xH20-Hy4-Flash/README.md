# `sglang-4xH20-Hy4-Flash` — RedRSI-Serve Lossless Optimized Engine Release

[中文说明](./README_zh.md)

## 1. Public Base-Engine Starting Point & Paper Benchmark

- **Target Cluster & Accelerator**: 4× NVIDIA H20 (141GB HBM3e, NVSwitch)
- **Evaluated Model**: `Hy4-Flash (Speculative-Draft Architecture)`
- **Public Base Engine**: `SGLang` ([`https://github.com/sgl-project/sglang.git`](https://github.com/sgl-project/sglang.git))
- **Starting Commit / Tag**: `baa9befa3815 (public SGLang v0.4.6 / main)`
- **Technical Report Reference**: Table 3 (Online `1.32×`), Table 4 (Batch `1.44×`), & Figure 10(e)
- **Verified Lossless Performance**: Online: `717.8 -> 949.2 tok/s` (**`1.32×`**, latency `16.92s -> 11.52s`); Batch: `594.9 -> 854.4 tok/s` (**`1.44×`**, $\overline{\Delta p} = 0.0000$)
- **Contents Policy**: 100% public upstream starting point + standalone open-source [`engine.patch`](./engine.patch) (zero proprietary weights, zero lossy KV quantization, zero accuracy drift).

## 2. Modifications Relative to Public `SGLang`

| Modified Engine File(s) / Layer | Optimization Summary vs. Public Base Engine |
| :--- | :--- |
| `python/sglang/srt/layers/attention/qsa/mqa.py` | Fused scale division and sparse prefix/suffix interval masking for low-FLOP H20 speculative target verification. |
| `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py` | 4-GPU TP4 Triton MoE kernel block-size alignment minimizing SM wave quantization on H20. |
| `python/sglang/srt/managers/scheduler.py` | Overlap-scheduled continuous decode step cadence paired with multi-token draft verification. |

## 3. One-Click Installation, Launch & Lossless Verification

```bash
cd engines/releases/sglang-4xH20-Hy4-Flash

# 1) Clone isolated public base engine worktree & apply engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) Launch RedRSI-Serve optimized server (MODE=full by default; use MODE=vanilla-engine or MODE=minimal for ablations)
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) Run end-to-end deterministic greedy + logprob (Δp) lossless verification
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
