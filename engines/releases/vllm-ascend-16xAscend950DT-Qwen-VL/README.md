# `vllm-ascend-16xAscend950DT-Qwen-VL` — RedRSI-Serve Lossless Optimized Engine Release

[中文说明](./README_zh.md)

## 1. Public Base-Engine Starting Point & Paper Benchmark

- **Target Cluster & Accelerator**: 16× Huawei Ascend 950DT (4 Nodes × 4 NPUs, 96GB HBM, HCCS + Mooncake KV)
- **Evaluated Model**: `Qwen-VL Multimodal Agent Serving (~40K Avg Context, Full Native Vision Resolution, Zero Token Pruning)`
- **Public Base Engine**: `vLLM-Ascend` ([`https://github.com/vllm-project/vllm-ascend.git`](https://github.com/vllm-project/vllm-ascend.git))
- **Starting Commit / Tag**: `3e0c87a22 (public vLLM-Ascend v0.9.0-dev)`
- **Technical Report Reference**: Figure 1(c), Table 4 (Batch `1.46×`), Figure 13 (`0.50 -> 9.60 QPS`), & Appendix E Table 10 (Complete 23-Milestone Ledger)
- **Verified Lossless Performance**: Online Production Evolution: **`0.50 -> 9.60 QPS` (`19.2×` lossless total speedup from initial bring-up, `3.0×` vs. `3.20 QPS` Human Expert)** satisfying all 4 strict tail-latency SLOs with `100%` online task accuracy across `>2,000` evaluations; Synthetic Batch Throughput: `1612.1 -> 2353.4 tok/s` (**`1.46×`**, $\overline{\Delta p} = 0.0000$)
- **Contents**: 100% public upstream starting point + standalone open-source [`engine.patch`](./engine.patch) and [`engine_prefill_tp2.patch`](./engine_prefill_tp2.patch) (zero proprietary weights, zero lossy KV quantization, zero accuracy drift), paired with [`verify_lossless.py`](../../verify_lossless.py) for long-context synthetic throughput and fidelity verification.

> **Disaggregated `12P:4D` Dual-Pool Patches**: `engine.patch` contains the `1×D4` Decode pool patch against upstream `vllm-ascend` (`3e0c87a22`), `engine_prefill_tp2.patch` contains the `6×P2` Prefill pool patch (`PATCH_FILE=./engine_prefill_tp2.patch TARGET_ENGINE_DIR=./engine_prefill bash install_engine.sh`), and `prefix_stable_chat_template.jinja` provides the zero-drift multi-turn chat template (`M09`).

## 2. Modifications Relative to Public `vLLM-Ascend`

| Modified Engine File(s) / Layer | Optimization Summary vs. Public Base Engine |
| :--- | :--- |
| Stage 1–2 (`R6–R48`): Asymmetric `12P:4D` (`6×P2 + 1×D4`) Disaggregation & Prefix-Stable Template | Eliminates `8P:8D` prefill queue avalanche (`1.15 -> 2.62 QPS`, `+127.8%`), adds `TP=2` geometrically sharded `LightningIndexerV2` (`lightning_indexer.py`), and removes 38-token reasoning-turn drift via `prefix_stable_chat_template.jinja` (`+21.5%`). |
| Stage 3 (`R55–R93`): `MTP=4` + 29-Bucket `StaticKernel`, CANN TND GDN, & Triton PLE/HC Kernels | Adds `triton_ple_spec.py` (`860.7 -> 93.0 us/step`, `torch.equal`), zero-sync `_fast_topk_topp` (`apply_top_k_top_p.py`), hybrid KV/GDN prefix cache checkpointing (`patch_mamba_manager.py`, `+29.3%`), native CANN TND `npu_chunk_gated_delta_rule` (`gdn.py`, `+16.0%`), and 4-stream merged `Hyper-Connections` (`hc.py`). |
| Stage 4 (`R101–R125`): Zero-Copy Sequence Parallel, `uint8` MoE AllGather, & `max_num_seqs=2` Co-Batching | Eliminates 48-layer `_eager_sp_shard` & `tail_pad` (`-58.7 GB/step`), packs 48-layer MoE routing metadata into single `uint8` `all_gather` (`token_dispatcher.py`), and unlocks lossless 2-request prefill co-batching with SRPT + 48-core NUMA pinning. |
| Stage 5 (`R133–R157`): 1-Byte ZMQ MM Placeholder, 2D In-Place Triton HC, Fused MRoPE, & Shared ViT Cache | Cuts multimodal ZMQ IPC prep (`900 -> 81 ms`), achieves `99%` HBM roofline on 2D `5×512` in-place Triton `Hyper-Connections`, caches 48-layer `MRoPE` + `PLE` workspaces, and adds host DDR5 L2 shared ViT embedding cache to reach **`9.60 QPS` (`19.2×`)**. |

## 3. One-Click Installation, Launch & Lossless Verification

```bash
cd engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL

# 1) Clone isolated public base engine worktree & apply engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) Launch RedRSI-Serve optimized server (MODE=full by default; use MODE=vanilla-engine or MODE=minimal for ablations)
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) Run end-to-end deterministic greedy + logprob (Δp) lossless verification
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
