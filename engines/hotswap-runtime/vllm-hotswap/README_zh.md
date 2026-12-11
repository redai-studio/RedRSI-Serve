# 支持三层热更新与持久化编译图缓存的 vLLM RSI 定制基础引擎 (`vllm-hotswap`)

[English README](./README.md)

本目录开源了 *RedRSI-Serve 技术报告* 第 4.3 节所述的 **面向 RSI 定制的热更新推理引擎运行时（RSI-Adapted Serving Engine）**，方便用户一键跑通 `Tier-1`（秒级策略热刷新）、`Tier-2`（10 秒级代码与静态图原地热切换）与 `Tier-3`（30 秒级零磁盘 I/O 缓存快速重启）全流程。

## 1. 公开版基础引擎起点

- **公开上游仓库**：[`vllm-project/vllm`](https://github.com/vllm-project/vllm.git)
- **基线版本起点**：`v0.8.5 (compatible with v0.8.x+ V1 EngineCore)`
- **开源协议**：Apache-2.0（仅依赖公开版上游代码 + RedRSI-Serve 热更新补丁与运行时 Hook）

## 2. 相对公开版 `vllm-project/vllm` 的具体修改内容

完整参考补丁见 [`hotswap_vllm.patch`](./hotswap_vllm.patch)：

| 修改 / 挂载组件 | 相对公开版基础引擎的二次开发内容 |
| :--- | :--- |
| `redrsi_serve/vllm_entrypoint.py`（`/orsi/control` 鉴权控制路由） | 在不开启非安全开发者接口的前提下，为原生 vLLM V1 服务挂载基于 `HMAC` Bearer Token 鉴权的本地 `/orsi/control` 路由，通过 `collective_rpc` 向所有 TP/DP Worker 广播热更新事务。 |
| `redrsi_serve/vllm_worker_extension.py`（`RSIWorkerExtension`） | 通过 `--worker-extension-cls` 注入 GPU Worker：支持 Tier-1（`<0.2s`）图外采样器/批次逻辑热替换，以及 Tier-2（`~4-10s`）幂等 `@CustomOp.register` 算子重绑定与 `CUDAGraphWrapper` 原地清理重捕获（0 秒权重重载）。 |
| 持久化 `VLLM_CACHE_ROOT` 与主机内存 PageCache（Tier-3 快速重启） | 跨进程持久化保存 `torch.compile` 与 Triton 编译产物及权重内存页缓存，将必须重启的拓扑变更耗时压缩至 `~20-35s`。 |

## 3. 一键准备与启动 RedRSI-Serve 全流程

```bash
# 方式一：在仓库根目录通过 CLI 一键拉取公开版引擎并注入热更新运行时
./redrsi-serve prepare-engine --backend vllm --target ./workspace/vllm-hotswap

# 一键启动自进化多 Agent 优化 + 中英双语终端 TUI & 网页监控面板
./redrsi-serve start --model /path/to/model --engine-src ./workspace/vllm-hotswap --engine-kind vllm

# 方式二：直接执行安装脚本（若内网环境已有本地公开引擎克隆，可传 SOURCE_ENGINE_REPO=/path/to/repo）
bash engines/hotswap-runtime/vllm-hotswap/install_hotswap_engine.sh ./workspace/vllm-hotswap
```
