# `vllm-8xH800-Qwen-27B` — RedRSI-Serve 无损优化引擎发布包

[English README](./README.md)

## 1. 公开版基础引擎起点与技术报告结果

- **目标硬件集群**：8× NVIDIA H800 (80GB HBM3, NVSwitch)
- **评测模型**：`Qwen-27B`
- **公开版基础引擎**：`vLLM`（[`https://github.com/vllm-project/vllm.git`](https://github.com/vllm-project/vllm.git)）
- **引擎版本/Commit 起点**：`v0.8.5 (public vLLM V1 EngineCore)`
- **对应技术报告章节**：Table 3 — Cross-Engine Validation on `vLLM` (`1.31×` vs. `1.00×` Direct-Goal / Sequential)
- **实测无损加速指标**：在线服务：`991.1 -> 1294.7 tok/s`（**`1.31×` 无损加速**，时延 `11.35s -> 8.04s`；相同预算下 `Direct-Goal` 与 `Sequential` 均停滞在 `1.00×`；$\overline{\Delta p} = 0.0000$）
- **开源内容边界**：仅包含公开版上游引擎起点引用 + RedRSI-Serve 纯净无损补丁 [`engine.patch`](./engine.patch)（零私有权重、零有损 KV 降精、零输出截断）。

## 2. 相对公开版 `vLLM` 的具体修改内容

| 修改的引擎文件 / 层级 | 相对公开版基础引擎的具体优化内容 |
| :--- | :--- |
| `vllm/v1/core/sched/output.py`（`NewRequestData.from_request`） | 当 `request.mm_features` 为空时直接跳过多模态容器深拷贝分配，显著降低 V1 EngineCore 调度侧 CPU 开销。 |
| `vllm/v1/sample/ops/topk_topp_sampler.py`（`apply_top_k_top_p`） | 在未启用 Top-P（或 `p >= 1.0`）且 `k <= 64` 时，用硬件 `torch.topk` 阈值掩码替代全词表排序（`100%` 比特级无损等价）。 |
| `TP4×DP2` 数据并行与分段 CUDA Graph 部署配置 | 将默认单实例 `TP8` 重构为 `TP4×DP2` 并开启前缀缓存与 `16384` 批令牌预算（见 `start_server.sh`）。 |

## 3. 一键构建、启动与端到端无损精度校验

```bash
cd engines/releases/vllm-8xH800-Qwen-27B

# 1) 从公开上游仓库（或本地 SOURCE_ENGINE_REPO）克隆隔离工作树并打入 engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) 一键启动 RedRSI-Serve 优化服务（默认 MODE=full；支持 MODE=vanilla-engine 与 MODE=minimal 受控对比）
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) 运行端到端确定性解码与对数概率分布误差 (Δp) 无损校验
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
