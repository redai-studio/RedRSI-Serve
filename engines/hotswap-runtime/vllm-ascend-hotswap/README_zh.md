# 支持昇腾 NPU ACLGraph 原地重捕获与热更新的 vLLM-Ascend RSI 定制基础引擎 (`vllm-ascend-hotswap`)

[English README](./README.md)

本目录开源了 *RedRSI-Serve 技术报告* 第 4.3 节所述的 **面向 RSI 定制的热更新推理引擎运行时（RSI-Adapted Serving Engine）**，方便用户一键跑通 `Tier-1`（秒级策略热刷新）、`Tier-2`（10 秒级代码与静态图原地热切换）与 `Tier-3`（30 秒级零磁盘 I/O 缓存快速重启）全流程。

## 1. 公开版基础引擎起点

- **公开上游仓库**：[`vllm-project/vllm-ascend`](https://github.com/vllm-project/vllm-ascend.git)
- **基线版本起点**：`v0.8.5rc1 / v0.9.0-dev (CANN 8.0–9.2, Ascend 910C & 950DT)`
- **开源协议**：Apache-2.0（仅依赖公开版上游代码 + RedRSI-Serve 热更新补丁与运行时 Hook）

## 2. 相对公开版 `vllm-project/vllm-ascend` 的具体修改内容

完整参考补丁见 [`hotswap_vllm_ascend.patch`](./hotswap_vllm_ascend.patch)：

| 修改 / 挂载组件 | 相对公开版基础引擎的二次开发内容 |
| :--- | :--- |
| `RSIWorkerExtension` 昇腾 `ACLGraphWrapper` 图内存池安全重建 | 在清理所有 `ACLGraphWrapper.concrete_aclgraph_entries` 后主动触发 GC 并重新申请全新的 `torch_npu` 全局图内存池句柄（`cur_plat.get_global_graph_pool()`），彻底解决昇腾 `NPUCachingAllocator` 原地重捕获静态图时的 C++ `use_count > 0` 断言崩溃。 |
| 昇腾 CustomOp 与 Triton-Ascend 算子幂等热替换 | 支持在 `~5-12s` 内原地热替换 `@CustomOp.register` 自定义层、`torch_npu` 融合算子与 Triton-Ascend 核函数，无需卸载 96GB+ NPU HBM 模型权重。 |
| 持久化 CANN `StaticKernel` 与编译算子缓存 | 跨 Tier-3 分布式 `xP:yD` 拓扑重启复用已编译的 CANN TND / FIA / 静态图二进制缓存，消除重复算子编译耗时。 |

## 3. 一键准备与启动 RedRSI-Serve 全流程

```bash
# 方式一：在仓库根目录通过 CLI 一键拉取公开版引擎并注入热更新运行时
./redrsi-serve prepare-engine --backend vllm-ascend --target ./workspace/vllm-ascend-hotswap

# 一键启动自进化多 Agent 优化 + 中英双语终端 TUI & 网页监控面板
./redrsi-serve start --model /path/to/model --engine-src ./workspace/vllm-ascend-hotswap --engine-kind vllm

# 方式二：直接执行安装脚本（若内网环境已有本地公开引擎克隆，可传 SOURCE_ENGINE_REPO=/path/to/repo）
bash engines/hotswap-runtime/vllm-ascend-hotswap/install_hotswap_engine.sh ./workspace/vllm-ascend-hotswap
```
