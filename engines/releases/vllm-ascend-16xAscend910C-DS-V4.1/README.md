# `vllm-ascend-16xAscend910C-DS-V4.1` — RedRSI-Serve Lossless Optimized Engine Release

[中文说明](./README_zh.md)

## 1. Public Base-Engine Starting Point & Paper Benchmark

- **Target Cluster & Accelerator**: 16× Huawei Ascend 910C (64GB HBM, HCCS Mesh)
- **Evaluated Model**: `DS-V4.1 (685B Sparse MLA + MoE)`
- **Public Base Engine**: `vLLM-Ascend` ([`https://github.com/vllm-project/vllm-ascend.git`](https://github.com/vllm-project/vllm-ascend.git))
- **Starting Commit / Tag**: `v0.8.5rc1 (public vLLM-Ascend + vLLM v0.8.5)`
- **Technical Report Reference**: Table 3 (Online `2.69×` 5h; `3.01×` 24h in Figure 15(c)), Table 4 (Batch `4.46×`), Figure 10(c), & Appendix F Listing 1
- **Verified Lossless Performance**: Online: `85.1 -> 256.3 tok/s` (**`3.01×`**, `271` trials explored vs. `1.00×` Direct-Goal); Batch: `96.3 -> 429.7 tok/s` (**`4.46×`**, $\overline{\Delta p} = 0.0149$ Pass)
- **Contents Policy**: 100% public upstream starting point + standalone open-source [`engine.patch`](./engine.patch) (zero proprietary weights, zero lossy KV quantization, zero accuracy drift).

## 2. Modifications Relative to Public `vLLM-Ascend`

| Modified Engine File(s) / Layer | Optimization Summary vs. Public Base Engine |
| :--- | :--- |
| `vllm/v1/core/sched/output.py` (Paper Appendix F Listing 1) | Autonomous scheduler fast-path bypassing multimodal deep-copy allocations on text traffic (`+35.3%` single-commit speedup on 16× Ascend 910C). |
| `vllm_ascend/ops/fused_moe/token_dispatcher.py` | Reuses pre-allocated `int32` expert-routing buffers across MoE layers under HCCS `ALLGATHERREDUCESCATTER`, eliminating per-layer NPU allocator synchronization. |
| HCCS `DP4×TP4×EP16` & AIV Collective Offload (`start_server.sh`) | Aligns 16-NPU expert parallelism with AI-Vector (`HCCL_OP_EXPANSION_MODE=AIV`) collective scheduling and level-2 CANN task queues. |

## 3. One-Click Installation, Launch & Lossless Verification

```bash
cd engines/releases/vllm-ascend-16xAscend910C-DS-V4.1

# 1) Clone isolated public base engine worktree & apply engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) Launch RedRSI-Serve optimized server (MODE=full by default; use MODE=vanilla-engine or MODE=minimal for ablations)
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) Run end-to-end deterministic greedy + logprob (Δp) lossless verification
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
