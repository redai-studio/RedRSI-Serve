# `sglang-8xGPU-HM-DS-V4.1` — RedRSI-Serve 无损优化引擎发布包

[English README](./README.md)

## 1. 公开版基础引擎起点与技术报告结果

- **目标硬件集群**：8× GPU-HM (High-Memory GPU, High-BW Fabric)
- **评测模型**：`DS-V4.1 (685B Sparse MLA + MoE)`
- **公开版基础引擎**：`SGLang`（[`https://github.com/sgl-project/sglang.git`](https://github.com/sgl-project/sglang.git)）
- **引擎版本/Commit 起点**：`baa9befa3815 (public SGLang v0.4.6 / main)`
- **对应技术报告章节**：Table 4 (Batch `4.10×`), Figure 8 (`Exp 1 -> Exp 9`), Figure 14(a) (`476`-Round Evolution), & Appendix F Listing 3
- **实测无损加速指标**：高并发 Batch：`1125.9 -> 4605.9 tok/s`（**`4.10×` 无损加速**，$\overline{\Delta p} = 0.0000$）；多轮 Agent 服务：**`3.70×` 总加速 / `2.26×` 纯引擎代码加速**
- **开源内容边界**：仅包含公开版上游引擎起点引用 + RedRSI-Serve 纯净无损补丁 [`engine.patch`](./engine.patch)（零私有权重、零有损 KV 降精、零输出截断）。

## 2. 相对公开版 `SGLang` 的具体修改内容

| 修改的引擎文件 / 层级 | 相对公开版基础引擎的具体优化内容 |
| :--- | :--- |
| `python/sglang/srt/layers/attention/dsv4/v41_indexer/relu_head_sum.py` & `scoring.py` | 将稀疏注意力索引器中的三遍 `[tokens, 32, n]` 逐元素张量读写融合为单次 Triton 核函数，并直接读取 CPU 常驻批次元数据以消除 61 层 `cu_seqlens_ks[-1].item()` 强制流同步（见论文附录 E 代码清单 3）。 |
| `python/sglang/srt/distributed/device_communicators/pynccl.py` & `layers/dp_attention.py` | 打通 `Attention-DP8 × EP8` 拓扑下的变长 `GatherV` 与 NVLS 对称显存集合通信，消除跨 DP Rank 空填充带宽浪费。 |
| `python/sglang/srt/managers/data_parallel_controller.py` & `dsv41_segment_cache.py` | 实现前缀亲和有界负载 DP 路由（前缀命中率从 `0%` 提升至 `74.6%`）与多轮对话 `O(Δ)` 增量分词缓存（`100%` 比特级等价）。 |

## 3. 一键构建、启动与端到端无损精度校验

```bash
cd engines/releases/sglang-8xGPU-HM-DS-V4.1

# 1) 从公开上游仓库（或本地 SOURCE_ENGINE_REPO）克隆隔离工作树并打入 engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) 一键启动 RedRSI-Serve 优化服务（默认 MODE=full；支持 MODE=vanilla-engine 与 MODE=minimal 受控对比）
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) 运行端到端确定性解码与对数概率分布误差 (Δp) 无损校验
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
