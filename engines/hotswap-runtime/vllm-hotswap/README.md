# RSI-Adapted vLLM Hot-Swap Base Engine (`vllm-hotswap`)

[中文说明](./README_zh.md)

This package provides the open-source **RSI-Adapted Serving Engine** described in Section 4.3 of the *RedRSI-Serve Technical Report*, enabling users to run the full multi-tier hot-swap optimization pipeline (`Tier-1` ~1s live policy refresh, `Tier-2` ~10s in-place code & graph swap, and `Tier-3` ~30s cached reboot) out of the box.

## 1. Public Base-Engine Starting Point

- **Public Upstream Repository**: [`vllm-project/vllm`](https://github.com/vllm-project/vllm.git)
- **Upstream Baseline Reference**: `v0.8.5 (compatible with v0.8.x+ V1 EngineCore)`
- **License**: Apache-2.0 (100% public upstream code + RedRSI-Serve open-source hot-swap patch & hooks)

## 2. Modifications Relative to Public `vllm-project/vllm`

See [`hotswap_vllm.patch`](./hotswap_vllm.patch) for the exact reference diff:

| Modified / Hooked Component | Secondary Development vs. Public Base Engine |
| :--- | :--- |
| `redrsi_serve/vllm_entrypoint.py` (`/orsi/control` route) | Wraps the native vLLM V1 API server launcher with a token-authenticated local `/orsi/control` route (`HMAC` Bearer token) broadcasting `collective_rpc` across all TP/DP worker ranks without exposing unsafe developer endpoints. |
| `redrsi_serve/vllm_worker_extension.py` (`RSIWorkerExtension`) | Passed via `--worker-extension-cls redrsi_serve.vllm_worker_extension.RSIWorkerExtension`: enables Tier-1 (`<0.2s`) out-of-graph sampler/batch hot-swaps and Tier-2 (`~4-10s`) idempotent `@CustomOp.register` / `@PluggableLayer.register` rebinding + selective `CUDAGraphWrapper` clear & `capture_model()` recapture with zero weight reload. |
| Persistent `VLLM_CACHE_ROOT` & Host PageCache Tier-3 Fast Boot | Preserves compiled `torch.compile` / `Triton` artifacts and pre-warmed safetensors OS PageCache across Tier-3 topology changes (`~20-35s` vs. `140s+` cold boot). |

## 3. One-Click Setup & End-to-End RSI Flow

```bash
# Option A: One-click CLI preparation from repository root
./redrsi-serve prepare-engine --backend vllm --target ./workspace/vllm-hotswap

# Start autonomous multi-agent optimization + Bilingual TUI & Web Observatory
./redrsi-serve start --model /path/to/model --engine-src ./workspace/vllm-hotswap --engine-kind vllm

# Option B: Direct shell installer (supports offline local clone via SOURCE_ENGINE_REPO=/path/to/repo)
bash engines/hotswap-runtime/vllm-hotswap/install_hotswap_engine.sh ./workspace/vllm-hotswap
```
