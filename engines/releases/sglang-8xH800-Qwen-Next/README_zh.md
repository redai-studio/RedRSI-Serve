# `sglang-8xH800-Qwen-Next` — RedRSI-Serve 无损优化引擎发布包

[English README](./README.md)

## 1. 公开版基础引擎起点与技术报告结果

- **目标硬件集群**：8× NVIDIA H800 (80GB HBM3, NVSwitch)
- **评测模型**：`Qwen-Next (Hybrid Linear-Attention + MoE)`
- **公开版基础引擎**：`SGLang`（[`https://github.com/sgl-project/sglang.git`](https://github.com/sgl-project/sglang.git)）
- **引擎版本/Commit 起点**：`baa9befa3815 (public SGLang v0.4.6 / main)`
- **对应技术报告章节**：Table 3 (Online `1.91×`), Table 4 (Batch `1.79×`), & Figure 9(b) Dynamic vs. Static Ablation
- **实测无损加速指标**：在线服务：`1436.6 -> 2742.9 tok/s`（**`1.91×`**，中位时延 `2.84s`）；离线高并发 Batch：`1245.0 -> 2229.6 tok/s`（**`1.79×`**，$\overline{\Delta p} = 0.0000$）
- **开源内容边界**：仅包含公开版上游引擎起点引用 + RedRSI-Serve 纯净无损补丁 [`engine.patch`](./engine.patch)（零私有权重、零有损 KV 降精、零输出截断）。

## 2. 相对公开版 `SGLang` 的具体修改内容

| 修改的引擎文件 / 层级 | 相对公开版基础引擎的具体优化内容 |
| :--- | :--- |
| `python/sglang/srt/layers/attention/qsa/mqa.py` | 融合 TileLang QSA 缩放与稀疏无效区间掩码（将全行扫描降为仅遍历无效前后缀），消除多余张量写带宽。 |
| `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py` | 优化混合线性注意力（GDN）+ 稀疏 MoE 层在 SM90a 上的 FP8 MoE 核函数调度。 |
| `python/sglang/srt/managers/scheduler.py` | 协同混合状态缓存分块 Prefill 准入与投机验证 CUDA Graph 捕获包络。 |

## 3. 一键构建、启动与端到端无损精度校验

```bash
cd engines/releases/sglang-8xH800-Qwen-Next

# 1) 从公开上游仓库（或本地 SOURCE_ENGINE_REPO）克隆隔离工作树并打入 engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) 一键启动 RedRSI-Serve 优化服务（默认 MODE=full；支持 MODE=vanilla-engine 与 MODE=minimal 受控对比）
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) 运行端到端确定性解码与对数概率分布误差 (Δp) 无损校验
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
