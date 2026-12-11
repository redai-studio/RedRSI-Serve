# `sglang-4xH20-Hy4-Flash` — RedRSI-Serve 无损优化引擎发布包

[English README](./README.md)

## 1. 公开版基础引擎起点与技术报告结果

- **目标硬件集群**：4× NVIDIA H20 (141GB HBM3e, NVSwitch)
- **评测模型**：`Hy4-Flash (Speculative-Draft Architecture)`
- **公开版基础引擎**：`SGLang`（[`https://github.com/sgl-project/sglang.git`](https://github.com/sgl-project/sglang.git)）
- **引擎版本/Commit 起点**：`baa9befa3815 (public SGLang v0.4.6 / main)`
- **对应技术报告章节**：Table 3 (Online `1.32×`), Table 4 (Batch `1.44×`), & Figure 10(e)
- **实测无损加速指标**：在线服务：`717.8 -> 949.2 tok/s`（**`1.32×`**，时延 `16.92s -> 11.52s`）；高并发 Batch：`594.9 -> 854.4 tok/s`（**`1.44×`**，$\overline{\Delta p} = 0.0000$）
- **开源内容边界**：仅包含公开版上游引擎起点引用 + RedRSI-Serve 纯净无损补丁 [`engine.patch`](./engine.patch)（零私有权重、零有损 KV 降精、零输出截断）。

## 2. 相对公开版 `SGLang` 的具体修改内容

| 修改的引擎文件 / 层级 | 相对公开版基础引擎的具体优化内容 |
| :--- | :--- |
| `python/sglang/srt/layers/attention/qsa/mqa.py` | 针对算力受限的 4×H20 融合注意力缩放与稀疏前后缀区间掩码，加速投机解码目标模型并行验证。 |
| `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py` | 对齐 4 卡 TP4 下的 Triton MoE 分块尺寸，消除 H20 SM 波次尾部量化损耗。 |
| `python/sglang/srt/managers/scheduler.py` | 优化重叠调度（Overlap Scheduling）连续解码步步调与草稿树验证协同。 |

## 3. 一键构建、启动与端到端无损精度校验

```bash
cd engines/releases/sglang-4xH20-Hy4-Flash

# 1) 从公开上游仓库（或本地 SOURCE_ENGINE_REPO）克隆隔离工作树并打入 engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) 一键启动 RedRSI-Serve 优化服务（默认 MODE=full；支持 MODE=vanilla-engine 与 MODE=minimal 受控对比）
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) 运行端到端确定性解码与对数概率分布误差 (Δp) 无损校验
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
