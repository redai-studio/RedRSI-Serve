# RSI-Adapted vLLM-Ascend (Huawei Ascend NPU) Hot-Swap Base Engine (`vllm-ascend-hotswap`)

[中文说明](./README_zh.md)

This package provides the open-source **RSI-Adapted Serving Engine** described in Section 4.3 of the *RedRSI-Serve Technical Report*, enabling users to run the full multi-tier hot-swap optimization pipeline (`Tier-1` ~1s live policy refresh, `Tier-2` ~10s in-place code & graph swap, and `Tier-3` ~30s cached reboot) out of the box.

## 1. Public Base-Engine Starting Point

- **Public Upstream Repository**: [`vllm-project/vllm-ascend`](https://github.com/vllm-project/vllm-ascend.git)
- **Upstream Baseline Reference**: `v0.8.5rc1 / v0.9.0-dev (CANN 8.0–9.2, Ascend 910C & 950DT)`
- **License**: Apache-2.0 (100% public upstream code + RedRSI-Serve open-source hot-swap patch & hooks)

## 2. Modifications Relative to Public `vllm-project/vllm-ascend`

See [`hotswap_vllm_ascend.patch`](./hotswap_vllm_ascend.patch) for the exact reference diff:

| Modified / Hooked Component | Secondary Development vs. Public Base Engine |
| :--- | :--- |
| `RSIWorkerExtension` NPU `ACLGraphWrapper` Pool Regeneration | Clears `concrete_aclgraph_entries` across all live `ACLGraphWrapper` instances, forces garbage collection, and allocates a fresh `torch_npu` global graph pool handle (`cur_plat.get_global_graph_pool()`) before `runner.capture_model()`, preventing `NPUCachingAllocator` `use_count > 0` C++ assertions during Tier-2 hot graph swaps. |
| Idempotent Ascend CustomOp & Triton-Ascend Hot Rebinding | Allows live in-place updates of `@CustomOp.register` NPU layers, `torch_npu` fused operators, and `@triton.jit` Ascend kernels in `~5-12s` without unloading 96GB+ NPU HBM weights. |
| Persistent CANN `StaticKernel` & `ASCEND_CACHE_PATH` | Caches compiled CANN TND / FIA / ACLGraph operator binaries across Tier-3 disaggregated `xP:yD` topology restarts. |

## 3. One-Click Setup & End-to-End RSI Flow

```bash
# Option A: One-click CLI preparation from repository root
./redrsi-serve prepare-engine --backend vllm-ascend --target ./workspace/vllm-ascend-hotswap

# Start autonomous multi-agent optimization + Bilingual TUI & Web Observatory
./redrsi-serve start --model /path/to/model --engine-src ./workspace/vllm-ascend-hotswap --engine-kind vllm

# Option B: Direct shell installer (supports offline local clone via SOURCE_ENGINE_REPO=/path/to/repo)
bash engines/hotswap-runtime/vllm-ascend-hotswap/install_hotswap_engine.sh ./workspace/vllm-ascend-hotswap
```
