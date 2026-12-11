# RedRSI-Serve Technical Report

[中文说明](./README_zh.md) · [Back to Repository Root](../../README.md)

## Report Information

- **Title**: *RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving*
- **Authors**: RedRSI Team, RAI Studio (Juntong Wu, Junyi Chen, Yifei Liu, Rongqian Wang, Xuwei Li, Hao Zeng, Junbin Pan, Siqi Fan, Minghao Li, Liujie Zhang, Xianwei Zhao, Weihang Chen)
- **Full PDF**: [**`docs/RedRSI-Serve_Technical_Report.pdf`**](../RedRSI-Serve_Technical_Report.pdf)

---

## Abstract

Deploying large language models (LLMs) across heterogeneous accelerators and diverse serving workloads demands coordinated optimization across operator kernels, computation graphs, request schedulers, and collective communication. Recent coding agents have shown strong promise in isolated operator synthesis, motivating broader recursive self-improvement for AI infrastructure (Infra RSI) across full-stack serving engines. In production deployments, however, existing Infra RSI pipelines remain fragile and slow: unconstrained agents risk out-of-bounds edits or runtime crashes, static agent setups fail to adapt or accumulate knowledge as bottlenecks shift, sequential agent–accelerator loops suffer severe mutual-waiting bubbles, and black-box engine restarts incur heavy checkpoint-reload delays.

To address these limitations, we propose a **dual-evolving multi-agent Infra RSI workflow**—maintaining concurrent domain-specialized agent streams whose active agent selection and per-agent internal workflows both adapt and meta-evolve across runs alongside hardware-scoped experience memory—together with **RedRSI-Serve**, a co-designed serving optimization system. RedRSI-Serve confines all agent modifications strictly inside legitimate serving-engine layers while overlapping CPU validation and compilation behind active accelerator runs under an end-to-end lossless fidelity gate, pipelines concurrent specialist agents through a verification task scheduler, and introduces an RSI-adapted serving engine backed by persistent weight and compiled-graph caches—updating policies and kernel code live without restarts while cutting per-trial verification latency by up to `90%`. Across heterogeneous NVIDIA GPUs and Huawei Ascend NPUs, four LLM families, and three production base engines (`SGLang`, `vLLM`, and `vLLM-Ascend`) with strictly lossless accuracy, RedRSI-Serve achieves `100%` crash-free completion, boosts active accelerator utilization by `1.5×`–`3.9×` (`2.5×` on average) with up to `5.8×` faster convergence than sequential loops, and delivers up to **`4.73×`** controlled online serving speedup, **`4.46×`** batch throughput speedup, and **`19.2×`** (`3.0×` human-expert throughput) end-to-end bring-up-to-production lossless acceleration.

---

## Technical Report Section-to-Codebase Map

| Report Section | Core Mechanism | Repository Implementation & Artifacts |
| :--- | :--- | :--- |
| **§3.1 System Overview** | Unified 4-subsystem pipeline across multi-agent workflows, sandboxed verification, task scheduling, and RSI-adapted serving | [`redrsi_serve/run.py`](../../redrsi_serve/run.py), [`./redrsi-serve`](../../redrsi-serve), [`assets/figures/fig_system_architecture.png`](../../assets/figures/fig_system_architecture.png) |
| **§3.2–§3.4 Dual-Loop Self-Evolving Multi-Agent Workflow** | Inner-loop dynamic agent spawning/pruning (`+Add / -Prune`) + Outer-loop monotonic Pareto trajectory audit & hardware-scoped Markdown KB | [`redrsi_serve/workflow_evolution.py`](../../redrsi_serve/workflow_evolution.py), [`redrsi_serve/outer_evolution.py`](../../redrsi_serve/outer_evolution.py), [`redrsi_serve/skills_kb.py`](../../redrsi_serve/skills_kb.py), [`skills/`](../../skills/) |
| **§4.1 Zero-Trust Sandbox & Lossless Fidelity Gate** | Role-scoped write ACLs, async CPU AST/kernel precheck, and two-level $\overline{\Delta p}$ end-to-end fidelity gate | [`redrsi_serve/governance/`](../../redrsi_serve/governance/), [`redrsi_serve/board.py`](../../redrsi_serve/board.py), [`redrsi_serve/reference_pack.py`](../../redrsi_serve/reference_pack.py), [`redrsi_serve/quality_retest.py`](../../redrsi_serve/quality_retest.py) |
| **§4.2 Multi-Agent Orchestration & Verification Task Scheduler** | Concurrent domain specialists + duration-aware Shortest-Job-First (SJF) dispatch with linear aging eliminating CPU–accelerator bubbles | [`redrsi_serve/orchestration/`](../../redrsi_serve/orchestration/), [`redrsi_serve/scheduler_and_agents.py`](../../redrsi_serve/scheduler_and_agents.py) |
| **§4.3 RSI-Adapted Serving Engine (Three-Tier Hot-Swap)** | `Tier-1` (~1s) live policy refresh, `Tier-2` (~10s) kernel/graph hot-swap, `Tier-3` (~30s) IPC weight & compiled-graph cache | [`redrsi_serve/runtime/`](../../redrsi_serve/runtime/), [`redrsi_serve/engine.py`](../../redrsi_serve/engine.py), [`redrsi_serve/sglang_hot_hook.py`](../../redrsi_serve/sglang_hot_hook.py), [`redrsi_serve/vllm_worker_extension.py`](../../redrsi_serve/vllm_worker_extension.py), [`engines/hotswap-runtime/`](../../engines/hotswap-runtime/) |
| **§5 Evaluation & Appendices B–G** | Controlled 3-arm online benchmarks (Table 3), high-concurrency batch generalization (Table 4), `16× Ascend 950DT` `19.2×` 23-milestone ledger (Table 10), & verbatim source patches (Appendix F) | [`engines/releases/`](../../engines/releases/), [`engines/run_3way_ablation.py`](../../engines/run_3way_ablation.py), [`engines/verify_lossless.py`](../../engines/verify_lossless.py) |

---

## Unified Model & Platform Naming Convention

To match the Technical Report across all code, documentation, and release bundles:

- **Evaluated Clusters**: `Hopper-H800` (`8× NVIDIA H800`), `Hopper-H20-8x` (`8× NVIDIA H20`), `Hopper-H20-4x` (`4× NVIDIA H20`), `GPU-HM` (`8× High-Memory GPU`), `Ascend-910C` (`16× Ascend 910C`), and `Ascend-950DT` (`16× Ascend 950DT`).
- **Evaluated Model Families**:
  - Hybrid Gated DeltaNet (`GDN`) linear-attention MoE: `Qwen-27B`, `Qwen-Next`, `Qwen-Flash`
  - Multimodal vision-language VLM: `Qwen-VL`
  - Large-scale sparse MoE with Manifold-Constrained Hyper-Connections (`mHC`): `DS-V4.1` (685B)
  - Compact sparse MoE: `Hy4-Flash`

---

## Citation

```bibtex
@techreport{redrsi_serve2026,
  title       = {RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving},
  author      = {{RedRSI Team} and Juntong Wu and Junyi Chen and Yifei Liu and Rongqian Wang and Xuwei Li and Hao Zeng and Junbin Pan and Siqi Fan and Minghao Li and Liujie Zhang and Xianwei Zhao and Weihang Chen},
  year        = {2026},
  url         = {https://github.com/redai-studio/RedRSI-Serve},
  note        = {Technical Report}
}
```
