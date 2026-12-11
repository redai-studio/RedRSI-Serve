# RSI-Adapted SGLang Hot-Swap Base Engine (`sglang-hotswap`)

[中文说明](./README_zh.md)

This package provides the open-source **RSI-Adapted Serving Engine** described in Section 4.3 of the *RedRSI-Serve Technical Report*, enabling users to run the full multi-tier hot-swap optimization pipeline (`Tier-1` ~1s live policy refresh, `Tier-2` ~10s in-place code & graph swap, and `Tier-3` ~30s cached reboot) out of the box.

## 1. Public Base-Engine Starting Point

- **Public Upstream Repository**: [`sgl-project/sglang`](https://github.com/sgl-project/sglang.git)
- **Upstream Baseline Reference**: `v0.4.6 (compatible with v0.4.x+ / main)`
- **License**: Apache-2.0 (100% public upstream code + RedRSI-Serve open-source hot-swap patch & hooks)

## 2. Modifications Relative to Public `sgl-project/sglang`

See [`hotswap_sglang.patch`](./hotswap_sglang.patch) for the exact reference diff:

| Modified / Hooked Component | Secondary Development vs. Public Base Engine |
| :--- | :--- |
| `python/sglang/srt/mem_cache/memory_pool.py` | Adds `ReqToTokenPool.orsi_expand_in_place()` to resize `req_to_token` & `req_generation` HBM tensors in-place (`<5ms`, `0s` weight reload) while preserving `is` tensor identity across cached attention backends. |
| `python/sglang/srt/model_executor/graph_shared_output.py` | Adds `GraphSharedOutput.orsi_expand_in_place()` so upward `cuda_graph_max_bs_decode` hot-swaps dynamically expand shared logits buffers without worker restarts. |
| `python/sglang/srt/arg_groups/model_path_hook.py` & `weight_cache/ipc_loader.py` | Unlocks Zero-Copy CUDA IPC `WeightCacheDaemon` (`--weight-cache-mode client`) alongside speculative decoding (`MTP` / `EAGLE`), mapping target weights in `<0.8s` with zero disk I/O while falling back gracefully to RAM PageCache for 1-layer draft heads. |
| `hook_site/sitecustomize.py` -> `redrsi_serve/sglang_hot_hook.py` | Zero-intrusion all-rank ZMQ worker control hook extending `/set_internal_state` with Tier-1 live scheduler parameter refresh (`~0.08s`), Tier-2 AST symbol rebinding + `CudaGraphRunner` selective recapture (`~2-8s`), C-speed invocation counters, and instant transactional rollback. |

## 3. One-Click Setup & End-to-End RSI Flow

```bash
# Option A: One-click CLI preparation from repository root
./redrsi-serve prepare-engine --backend sglang --target ./workspace/sglang-hotswap

# Start autonomous multi-agent optimization + Bilingual TUI & Web Observatory
./redrsi-serve start --model /path/to/model --engine-src ./workspace/sglang-hotswap --engine-kind sglang

# Option B: Direct shell installer (supports offline local clone via SOURCE_ENGINE_REPO=/path/to/repo)
bash engines/hotswap-runtime/sglang-hotswap/install_hotswap_engine.sh ./workspace/sglang-hotswap
```
