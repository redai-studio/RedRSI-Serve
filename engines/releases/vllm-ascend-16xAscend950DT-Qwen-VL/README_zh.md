# `vllm-ascend-16xAscend950DT-Qwen-VL` — RedRSI-Serve 无损优化引擎发布包

[English README](./README.md)

## 1. 公开版基础引擎起点与技术报告结果

- **目标硬件集群**：16× Huawei Ascend 950DT (4 Nodes × 4 NPUs, 96GB HBM, HCCS + Mooncake KV)
- **评测模型**：`Qwen-VL 多模态 Agent 服务（平均 ~40K 输入上下文，原生满分辨率视觉特征零剪枝）`
- **公开版基础引擎**：`vLLM-Ascend`（[`https://github.com/vllm-project/vllm-ascend.git`](https://github.com/vllm-project/vllm-ascend.git)）
- **引擎版本/Commit 起点**：`3e0c87a22 (public vLLM-Ascend v0.9.0-dev)`
- **对应技术报告章节**：Figure 1(c), Table 4（高并发 Batch `1.46×`）, Figure 13 (`0.50 -> 9.60 QPS`), & Appendix E Table 10 (Complete 23-Milestone Ledger)
- **实测无损加速指标**：线上服务长程进化 **`0.50 -> 9.60 QPS`（从零起步 `19.2×` 端到端无损总加速，达到人类专家基线 `3.20 QPS` 的 `3.0×`）**，同时满足全部 4 项严苛尾延迟 SLO 并在 `>2,000` 题线上评测中保持 `100%` 精度无损通过；合成高并发 Batch 吞吐 `1612.1 -> 2353.4 tok/s`（**`1.46×`**，$\overline{\Delta p} = 0.0000$）
- **开源内容**：公开版上游引擎起点引用 + RedRSI-Serve 纯净无损补丁 [`engine.patch`](./engine.patch) 与 [`engine_prefill_tp2.patch`](./engine_prefill_tp2.patch)（零私有权重、零有损 KV 降精、零输出截断），配套 [`verify_lossless.py`](../../verify_lossless.py) 长上下文合成负载无损校验脚本。

> **`12P:4D` 分离式双池补丁说明**：`engine.patch` 对应 `1×D4` Decode 节点池补丁，`engine_prefill_tp2.patch` 对应 `6×P2` Prefill 节点池补丁（可通过 `PATCH_FILE=./engine_prefill_tp2.patch TARGET_ENGINE_DIR=./engine_prefill bash install_engine.sh` 构建），`prefix_stable_chat_template.jinja` 为消除多轮推理 38-token 前缀漂移的稳定模板（对应论文里程碑 `M09`）。

## 2. 相对公开版 `vLLM-Ascend` 的具体修改内容

| 修改的引擎文件 / 层级 | 相对公开版基础引擎的具体优化内容 |
| :--- | :--- |
| 阶段 1–2 (`R6–R48`)：非对称 `12P:4D`（`6×P2 + 1×D4`）PD 分离与前缀稳定模板 | 消除对称 `8P:8D` 下的长上下文 Prefill 排队雪崩（`1.15 -> 2.62 QPS`，`+127.8%`），实现 `TP=2` 分片 `LightningIndexerV2`（`lightning_indexer.py`），并通过 `prefix_stable_chat_template.jinja` 消除多轮思考模板 38-token 前缀漂移（`+21.5%`）。 |
| 阶段 3 (`R55–R93`)：`MTP=4` 投机解码 + 29 桶静态图、原生 CANN TND GDN 与 Triton PLE/HC 融合算子 | 新增 `triton_ple_spec.py`（`860.7 -> 93.0 us/step`，`torch.equal` 比特级一致）、零同步 `_fast_topk_topp`（`apply_top_k_top_p.py`）、混合 KV/GDN 前缀状态锚点保护（`+29.3%`）、原生 CANN TND `npu_chunk_gated_delta_rule`（`+16.0%`）及四流融合 `Hyper-Connections`（`hc.py`）。 |
| 阶段 4 (`R101–R125`)：零拷贝序列并行、单字节 `uint8` MoE 聚合与双请求无损联合批处理 | 消除 48 层 `_eager_sp_shard` 与 `tail_pad`（每步减少 `58.7 GB` 临时分配），将 48 层 MoE 路由元数据打包为单次 `uint8` `all_gather`，并解锁 `max_num_seqs=2` 无损 Prefill Co-Batching 与 SRPT + 48 核 NUMA 绑核。 |
| 阶段 5 (`R133–R157`)：1 字节 ZMQ 多模态占位符、2D 原地 Triton HC、融合 MRoPE 与主机 DDR5 共享 ViT 缓存 | 将多模态 ZMQ 序列化耗时从 `900ms` 降至 `81ms`，通过 2D `5×512` 原地 Triton `Hyper-Connections` 逼近 `99%` HBM 带宽上限，结合 48 层 `MRoPE` 缓存与主机 DDR5 L2 共享 ViT 特征池达到 **`9.60 QPS`（`19.2×`）**。 |

## 3. 一键构建、启动与端到端无损精度校验

```bash
cd engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL

# 1) 从公开上游仓库（或本地 SOURCE_ENGINE_REPO）克隆隔离工作树并打入 engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) 一键启动 RedRSI-Serve 优化服务（默认 MODE=full；支持 MODE=vanilla-engine 与 MODE=minimal 受控对比）
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) 运行端到端确定性解码与对数概率分布误差 (Δp) 无损校验
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
