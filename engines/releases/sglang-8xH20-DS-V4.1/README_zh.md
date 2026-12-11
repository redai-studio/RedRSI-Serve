# `sglang-8xH20-DS-V4.1` — RedRSI-Serve 无损优化引擎发布包

[English README](./README.md)

## 1. 公开版基础引擎起点与技术报告结果

- **目标硬件集群**：8× NVIDIA H20 (141GB HBM3e, NVSwitch, Compute-Bound SM90)
- **评测模型**：`DS-V4.1 (685B Sparse MLA + MoE)`
- **公开版基础引擎**：`SGLang`（[`https://github.com/sgl-project/sglang.git`](https://github.com/sgl-project/sglang.git)）
- **引擎版本/Commit 起点**：`baa9befa3815 (public SGLang v0.4.6 / main)`
- **对应技术报告章节**：Table 3 (Online `1.27×`), Table 4 (Batch `2.03×`), Appendix D Table 9 (Roofline Sign Reversal), & Figure 15(b) (`282`-Round Evolution)
- **实测无损加速指标**：在线服务：`709.5 -> 898.6 tok/s`（**`1.27×`**，对比 `Direct-Goal` `1.00×` 与 `Sequential` `1.02×`）；离线高并发 Batch：`504.3 -> 1026.1 tok/s`（**`2.03×`**，$\overline{\Delta p} = 0.0000$）
- **开源内容边界**：仅包含公开版上游引擎起点引用 + RedRSI-Serve 纯净无损补丁 [`engine.patch`](./engine.patch)（零私有权重、零有损 KV 降精、零输出截断）。

## 2. 相对公开版 `SGLang` 的具体修改内容

| 修改的引擎文件 / 层级 | 相对公开版基础引擎的具体优化内容 |
| :--- | :--- |
| `python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py` & `fp4_indexer.py` | 针对 H20 高显存带宽、算力受限的 Roofline 特征定制向量化 KV 反量化与 `sparse_q8` 稀疏索引核函数（论文表 7 验证的跨硬件性能符号反转算子）。 |
| `python/sglang/kernels/ops/layernorm/hc_combine_norm.py`、`mhc.py` & `mhc_post_split_h.py` | 融合多流 Hyper-Connections (`mHC`) 拆分/合并与 RMSNorm Triton 算子，消除多层中间激活张量的 HBM 往返读写。 |
| `python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py` & `dsv41_sparse.py` | 校准 SM90 H20 下的 CUTLASS MoE GEMM Tactic 选择，并消除稀疏注意力分发中的主机同步。 |

## 3. 一键构建、启动与端到端无损精度校验

```bash
cd engines/releases/sglang-8xH20-DS-V4.1

# 1) 从公开上游仓库（或本地 SOURCE_ENGINE_REPO）克隆隔离工作树并打入 engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) 一键启动 RedRSI-Serve 优化服务（默认 MODE=full；支持 MODE=vanilla-engine 与 MODE=minimal 受控对比）
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) 运行端到端确定性解码与对数概率分布误差 (Δp) 无损校验
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
