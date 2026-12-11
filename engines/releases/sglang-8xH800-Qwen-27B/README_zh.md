# `sglang-8xH800-Qwen-27B` — RedRSI-Serve 无损优化引擎发布包

[English README](./README.md)

## 1. 公开版基础引擎起点与技术报告结果

- **目标硬件集群**：8× NVIDIA H800 (80GB HBM3, NVSwitch)
- **评测模型**：`Qwen-27B`
- **公开版基础引擎**：`SGLang`（[`https://github.com/sgl-project/sglang.git`](https://github.com/sgl-project/sglang.git)）
- **引擎版本/Commit 起点**：`baa9befa3815 (public SGLang v0.4.6 / main)`
- **对应技术报告章节**：Table 3 & Figure 10(a) — Online Serving
- **实测无损加速指标**：`1069.6 -> 5059.3 tok/s`（**`4.73×` 无损加速**，中位时延 `19.65s -> 4.86s`，显著优于 `Direct-Goal` 的 `2.31×` 与 `Sequential` 的 `3.85×`；端到端精度误差 $\overline{\Delta p} = 0.0000$）
- **开源内容边界**：仅包含公开版上游引擎起点引用 + RedRSI-Serve 纯净无损补丁 [`engine.patch`](./engine.patch)（零私有权重、零有损 KV 降精、零输出截断）。

## 2. 相对公开版 `SGLang` 的具体修改内容

| 修改的引擎文件 / 层级 | 相对公开版基础引擎的具体优化内容 |
| :--- | :--- |
| `python/sglang/srt/layers/attention/qsa/mqa.py` | 将 QSA 注意力缩放因子（`reduced / Scale`）直接融合进 TileLang MQA 归约核函数，消除切片后的冗余矩阵拷贝，并将掩码遍历严格收敛至无效前后缀区间 `[0, prefix) ∪ [suffix, keys)`。 |
| `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py` | 针对 Hopper SM90a 调整 `fused_moe` 分块参数，消除 `TP4×DP2` 并发下的冗余中间类型转换。 |
| `python/sglang/srt/managers/scheduler.py` | 消除连续批处理准入气泡，协同 `TP4×DP2` 数据并行注意力路由与多步投机解码 CUDA Graph。 |

## 3. 一键构建、启动与端到端无损精度校验

```bash
cd engines/releases/sglang-8xH800-Qwen-27B

# 1) 从公开上游仓库（或本地 SOURCE_ENGINE_REPO）克隆隔离工作树并打入 engine.patch -> ./engine_patched
bash ./install_engine.sh

# 2) 一键启动 RedRSI-Serve 优化服务（默认 MODE=full；支持 MODE=vanilla-engine 与 MODE=minimal 受控对比）
MODEL_PATH=/path/to/model bash ./start_server.sh

# 3) 运行端到端确定性解码与对数概率分布误差 (Δp) 无损校验
python3 ../../verify_lossless.py --endpoint http://127.0.0.1:30000
```
