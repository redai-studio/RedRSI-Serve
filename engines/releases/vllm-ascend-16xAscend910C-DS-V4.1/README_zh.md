# `vllm-ascend-16xAscend910C-DS-V4.1` — RedRSI-Serve 无损优化引擎发布包

[English README](./README.md)

## 1. 公开版基础引擎起点与技术报告结果

- **目标硬件集群**：16× Huawei Ascend 910C (64GB HBM, HCCS Mesh)
- **评测模型**：`DS-V4.1 (685B Sparse MLA + MoE)`
- **公开版基础引擎**：`vLLM-Ascend`（[`https://github.com/vllm-project/vllm-ascend.git`](https://github.com/vllm-project/vllm-ascend.git)）
- **引擎版本/Commit 起点**：`v0.8.5rc1 (public vLLM-Ascend + vLLM v0.8.5)`
- **对应技术报告章节**：Table 3（受控在线 `2.69×`，Figure 15(c) 24h 长程 `3.01×`）、Table 4（Batch `4.46×`）、Figure 10(c) 与 Appendix F Listing 1
- **实测无损加速指标**：在线服务：`85.1 -> 256.3 tok/s`（**`3.01×`**，探索 `271` 轮候选，而 `Direct-Goal` 停滞在 `1.00×`）；高并发 Batch：`96.3 -> 429.7 tok/s`（**`4.46×`**，$\overline{\Delta p} = 0.0149$ 无损通过）
- **开源内容边界**：仅包含公开版上游引擎起点引用 + RedRSI-Serve 纯净无损补丁 [`engine.patch`](./engine.patch)（零私有权重、零有损 KV 降精、零输出截断）。

## 2. 相对公开版 `vLLM-Ascend` 的具体修改内容

| 修改的引擎文件 / 层级 | 相对公开版基础引擎的具体优化内容 |
| :--- | :--- |
| `vllm/v1/core/sched/output.py`（论文附录 E 代码清单 1） | 自动识别纯文本请求并绕过多模态容器深拷贝分配（单次提交在 16× Ascend 910C 上带来 `+35.3%` 实测吞吐提升）。 |
| `vllm_ascend/ops/fused_moe/token_dispatcher.py` | 在 HCCS `ALLGATHERREDUCESCATTER` 模式下跨 MoE 层复用预分配的 `int32` 路由索引缓冲区，消除逐层 NPU 内存分配同步。 |
| HCCS `DP4×TP4×EP16` 专家并行与 AIV 通信卸载（`start_server.sh`） | 匹配 16 卡昇腾 910C HCCS 互联拓扑，开启 `HCCL_OP_EXPANSION_MODE=AIV` 与二级异步算子下发队列（`TASK_QUEUE_ENABLE=2`）。 |

## 3. 一键构建、启动与端到端无损精度校验

```bash
cd engines/releases/vllm-ascend-16xAscend910C-DS-V4.1

# 1) 从公开上游仓库（或本地 SOURCE_ENGINE_REPO）克隆隔离工作树并打入 engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) 一键启动 RedRSI-Serve 优化服务（默认 MODE=full；支持 MODE=vanilla-engine 与 MODE=minimal 受控对比）
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) 运行端到端确定性解码与对数概率分布误差 (Δp) 无损校验
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
