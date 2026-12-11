# 支持三层热更新与常驻 IPC 缓存的 SGLang RSI 定制基础引擎 (`sglang-hotswap`)

[English README](./README.md)

本目录开源了 *RedRSI-Serve 技术报告* 第 4.3 节所述的 **面向 RSI 定制的热更新推理引擎运行时（RSI-Adapted Serving Engine）**，方便用户一键跑通 `Tier-1`（秒级策略热刷新）、`Tier-2`（10 秒级代码与静态图原地热切换）与 `Tier-3`（30 秒级零磁盘 I/O 缓存快速重启）全流程。

## 1. 公开版基础引擎起点

- **公开上游仓库**：[`sgl-project/sglang`](https://github.com/sgl-project/sglang.git)
- **基线版本起点**：`v0.4.6 (compatible with v0.4.x+ / main)`
- **开源协议**：Apache-2.0（仅依赖公开版上游代码 + RedRSI-Serve 热更新补丁与运行时 Hook）

## 2. 相对公开版 `sgl-project/sglang` 的具体修改内容

完整参考补丁见 [`hotswap_sglang.patch`](./hotswap_sglang.patch)：

| 修改 / 挂载组件 | 相对公开版基础引擎的二次开发内容 |
| :--- | :--- |
| `python/sglang/srt/mem_cache/memory_pool.py` | 新增 `ReqToTokenPool.orsi_expand_in_place()`，支持在显存中原地扩容 `req_to_token` 与 `req_generation` 张量（`<5ms`，0 秒权重重载），并保持各 Attention Backend 持有的张量对象引用不变。 |
| `python/sglang/srt/model_executor/graph_shared_output.py` | 新增 `GraphSharedOutput.orsi_expand_in_place()`，支持向上热调整 `cuda_graph_max_bs_decode` 时动态扩展共享 logits 缓冲区，无需重启进程。 |
| `python/sglang/srt/arg_groups/model_path_hook.py` & `weight_cache/ipc_loader.py` | 打通零拷贝 CUDA IPC 权重缓存守护进程（`--weight-cache-mode client`）与投机解码（`MTP` / `EAGLE`）共存机制：主模型权重 `<0.8s` 零磁盘 I/O 映射，单层草稿头平滑回退至主机内存 PageCache。 |
| `hook_site/sitecustomize.py` -> `redrsi_serve/sglang_hot_hook.py` | 全 Rank ZMQ 控制通道热更新钩子，扩展 `/set_internal_state` 支持 Tier-1 调度策略毫秒级热刷新（`~0.08s`）、Tier-2 算子/层方法原地重绑定与 `CudaGraphRunner` 重捕获（`~2-8s`）、调用计数器检测死分支及原子回滚。 |

## 3. 一键准备与启动 RedRSI-Serve 全流程

```bash
# 方式一：在仓库根目录通过 CLI 一键拉取公开版引擎并注入热更新运行时
./redrsi-serve prepare-engine --backend sglang --target ./workspace/sglang-hotswap

# 一键启动自进化多 Agent 优化 + 中英双语终端 TUI & 网页监控面板
./redrsi-serve start --model /path/to/model --engine-src ./workspace/sglang-hotswap --engine-kind sglang

# 方式二：直接执行安装脚本（若内网环境已有本地公开引擎克隆，可传 SOURCE_ENGINE_REPO=/path/to/repo）
bash engines/hotswap-runtime/sglang-hotswap/install_hotswap_engine.sh ./workspace/sglang-hotswap
```
