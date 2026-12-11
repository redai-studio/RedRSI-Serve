# `vllm-8xH800-Qwen-27B` — RedRSI-Serve Lossless Optimized Engine Release

[中文说明](./README_zh.md)

## 1. Public Base-Engine Starting Point & Paper Benchmark

- **Target Cluster & Accelerator**: 8× NVIDIA H800 (80GB HBM3, NVSwitch)
- **Evaluated Model**: `Qwen-27B`
- **Public Base Engine**: `vLLM` ([`https://github.com/vllm-project/vllm.git`](https://github.com/vllm-project/vllm.git))
- **Starting Commit / Tag**: `v0.8.5 (public vLLM V1 EngineCore)`
- **Technical Report Reference**: Table 3 — Cross-Engine Validation on `vLLM` (`1.31×` vs. `1.00×` Direct-Goal / Sequential)
- **Verified Lossless Performance**: Online: `991.1 -> 1294.7 tok/s` (**`1.31×` lossless speedup**, latency `11.35s -> 8.04s`, whereas both `Direct-Goal` and `Sequential` stalled at `1.00×`; $\overline{\Delta p} = 0.0000$)
- **Contents Policy**: 100% public upstream starting point + standalone open-source [`engine.patch`](./engine.patch) (zero proprietary weights, zero lossy KV quantization, zero accuracy drift).

## 2. Modifications Relative to Public `vLLM`

| Modified Engine File(s) / Layer | Optimization Summary vs. Public Base Engine |
| :--- | :--- |
| `vllm/v1/core/sched/output.py` (`NewRequestData.from_request`) | Bypasses multimodal container deep-copy allocations when `request.mm_features` is empty, slashing EngineCore scheduling CPU overhead. |
| `vllm/v1/sample/ops/topk_topp_sampler.py` (`apply_top_k_top_p`) | Replaces full-vocabulary `torch.sort` with direct `torch.topk` threshold masking when top-p is inactive (`p >= 1.0`) and `k <= 64` (`100%` bit-exact sampling). |
| Optimal `TP4×DP2` V1 EngineCore & Piecewise CUDAGraph Config | Switches from monolithic `TP8` to `TP4×DP2` with prefix caching and 16K batched token budget in `start_server.sh`. |

## 3. One-Click Installation, Launch & Lossless Verification

```bash
cd engines/releases/vllm-8xH800-Qwen-27B

# 1) Clone isolated public base engine worktree & apply engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) Launch RedRSI-Serve optimized server (MODE=full by default; use MODE=vanilla-engine or MODE=minimal for ablations)
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) Run end-to-end deterministic greedy + logprob (Δp) lossless verification
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
