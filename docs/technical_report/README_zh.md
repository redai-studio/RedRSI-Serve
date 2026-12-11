# RedRSI-Serve 技术报告（Technical Report）

[English Version](./README.md) · [返回仓库首页](../../README_zh.md)

## 报告基本信息

- **标题**：*RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving*
- **作者**：RedRSI Team, RAI Studio（Juntong Wu, Junyi Chen, Yifei Liu, Rongqian Wang, Xuwei Li, Hao Zeng, Junbin Pan, Siqi Fan, Minghao Li, Liujie Zhang, Xianwei Zhao, Weihang Chen）
- **完整版技术报告 PDF**：[**`docs/RedRSI-Serve_Technical_Report.pdf`**](../RedRSI-Serve_Technical_Report.pdf)

---

## 摘要（Abstract）

在异构算力集群与多样化线上负载下部署大语言模型（LLM）与多模态视觉语言模型（VLM），需要对算子核函数、静态计算图、请求连续批调度以及分布式集合通信进行跨层协同优化。尽管近期代码智能体在孤立算子生成任务上展现出潜力，但在生产级全栈推理引擎中落地基础设施递归自我进化（Infra RSI）仍面临严峻的可靠性与效率瓶颈：无约束自由探索易引发越界修改或进程崩溃、静态角色配置难以随瓶颈迁移自适应演化并沉淀跨轮经验、串行“智能体–加速器”闭环存在严重的双向空等气泡、黑盒冷重启带来分钟级权重重复加载开销。

为此，本报告提出 **内外双环自进化多智能体 Infra RSI 工作流**——在并行运行多个领域专家智能体流的同时，跨轮次联合自适应演化活跃专家组合、单智能体内部工作流阶段以及硬件作用域经验库——并与面向自进化协同设计的推理优化系统 **RedRSI-Serve** 深度融合。RedRSI-Serve 通过零信任引擎内沙盒与端到端无损精度门禁（$\overline{\Delta p}$）确保所有修改严格限制在合法推理引擎层内，并在当前加速器评测后台异步重叠下一候选的 CPU 语法校验与算子编译；通过时间感知最短作业优先（SJF）验证调度器消除多智能体与加速器之间的等待气泡；同时引入基于持久化权重与编译图缓存的三层热更新推理引擎运行时（`Tier-1 / Tier-2 / Tier-3`），在不重启进程的前提下原地热更新调度策略与算子代码，将单轮验证耗时最高压缩 `90%`。在横跨异构 NVIDIA GPU 与华为昇腾 NPU、四大主流模型家族及三大生产级基础引擎（`SGLang`、`vLLM`、`vLLM-Ascend`）的严格无损评测中，RedRSI-Serve 实现 `100%` 零崩溃完成率，将加速器有效评测占空比提升 `1.5×`–`3.9×`（平均 `2.5×`）、收敛速度相对串行闭环最高提升 `5.8×`，并在受控在线服务中取得最高 **`4.73×`** 无损加速、高并发批处理最高 **`4.46×`** 吞吐加速，以及 `16× Ascend 950DT` 从零起步长程演化 **`19.2×`**（超越人类专家基线 **`3.0×`**）的端到端生产级无损加速。

---

## 技术报告章节与代码实现对照表

| 技术报告章节 | 核心机制 | 仓库对应源码与复现资产 |
| :--- | :--- | :--- |
| **§3.1 系统总体架构** | 四大子系统协同流水线（多智能体工作流池、零信任沙盒、验证调度器、热更新引擎） | [`redrsi_serve/run.py`](../../redrsi_serve/run.py)、[`./redrsi-serve`](../../redrsi-serve)、[`assets/figures/fig_system_architecture.png`](../../assets/figures/fig_system_architecture.png) |
| **§3.2–§3.4 内外双环自进化多智能体工作流** | 内环动态角色增删（`+Add / -Prune`）+ 外环单调 Pareto 轨迹审计与硬件作用域 Markdown 经验库 | [`redrsi_serve/workflow_evolution.py`](../../redrsi_serve/workflow_evolution.py)、[`redrsi_serve/outer_evolution.py`](../../redrsi_serve/outer_evolution.py)、[`redrsi_serve/skills_kb.py`](../../redrsi_serve/skills_kb.py)、[`skills/`](../../skills/) |
| **§4.1 零信任修改沙盒与无损精度门禁** | 角色级文件写权限隔离、异步 CPU AST/算子预检与两级 $\overline{\Delta p}$ 端到端无损验收门禁 | [`redrsi_serve/governance/`](../../redrsi_serve/governance/)、[`redrsi_serve/board.py`](../../redrsi_serve/board.py)、[`redrsi_serve/reference_pack.py`](../../redrsi_serve/reference_pack.py)、[`redrsi_serve/quality_retest.py`](../../redrsi_serve/quality_retest.py) |
| **§4.2 多智能体并发编排与时间感知调度器** | 领域专家并发流 + 带线性老化（Aging）的 SJF 最短作业优先调度，消除 CPU–GPU/NPU 双向等待气泡 | [`redrsi_serve/orchestration/`](../../redrsi_serve/orchestration/)、[`redrsi_serve/scheduler_and_agents.py`](../../redrsi_serve/scheduler_and_agents.py) |
| **§4.3 面向 RSI 定制的三层热更新推理引擎** | `Tier-1`（~1s 策略热刷新）、`Tier-2`（~10s 算子/静态图原地热替换）、`Tier-3`（~30s 常驻 IPC 权重与编译图缓存重启） | [`redrsi_serve/runtime/`](../../redrsi_serve/runtime/)、[`redrsi_serve/engine.py`](../../redrsi_serve/engine.py)、[`redrsi_serve/sglang_hot_hook.py`](../../redrsi_serve/sglang_hot_hook.py)、[`redrsi_serve/vllm_worker_extension.py`](../../redrsi_serve/vllm_worker_extension.py)、[`engines/hotswap-runtime/`](../../engines/hotswap-runtime/) |
| **§5 实验评测与附录 B–G** | 受控三臂在线对比（Table 3）、高并发 Batch 泛化（Table 4）、`16× Ascend 950DT` `19.2×` 23 里程碑账本（Table 10）与自主源码补丁（Appendix F） | [`engines/releases/`](../../engines/releases/)、[`engines/run_3way_ablation.py`](../../engines/run_3way_ablation.py)、[`engines/verify_lossless.py`](../../engines/verify_lossless.py) |

---

## 技术报告统一硬件与模型命名规范

本仓库全部文档、图表与场景发布包均与技术报告保持严格统一命名：

- **评测算力平台**：`Hopper-H800`（`8× NVIDIA H800`）、`Hopper-H20-8x`（`8× NVIDIA H20`）、`Hopper-H20-4x`（`4× NVIDIA H20`）、`GPU-HM`（`8× High-Memory GPU` 大显存 GPU 节点）、`Ascend-910C`（`16× Ascend 910C`）与 `Ascend-950DT`（`16× Ascend 950DT`）。
- **评测模型家族**：
  - 混合 Gated DeltaNet（`GDN`）线性注意力 MoE：`Qwen-27B`、`Qwen-Next`、`Qwen-Flash`
  - 多模态视觉语言模型（VLM）：`Qwen-VL`
  - 带流形约束超连接（`mHC`）的大规模稀疏 MoE：`DS-V4.1`（685B）
  - 紧凑型稀疏 MoE：`Hy4-Flash`

---

## 引用格式（Citation）

```bibtex
@techreport{redrsi_serve2026,
  title       = {RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving},
  author      = {{RedRSI Team} and Juntong Wu and Junyi Chen and Yifei Liu and Rongqian Wang and Xuwei Li and Hao Zeng and Junbin Pan and Siqi Fan and Minghao Li and Liujie Zhang and Xianwei Zhao and Weihang Chen},
  year        = {2026},
  url         = {https://github.com/redai-studio/RedRSI-Serve},
  note        = {Technical Report}
}
```
