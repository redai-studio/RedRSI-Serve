---
name: batch-wave-and-slo-scheduling
description: Batch wave alignment, chunked prefill scaling, CUDA Graph bucket coverage, and online TTFT/TPOT SLO scheduling guide.
---

# Batch Wave, Prefill Budget & Online SLO Scheduling Skill

## 1. Batch-Wave Tail Elimination (Highest Early ROI)
- Inspect workload `concurrency` vs current `max_running_requests` (and `dp_size`):
  - If `concurrency = 64` and `max_running_requests = 48` (with `dp_size = 1`), 64 requests split into a full wave of 48 + a **16-request tail wave**, wasting ~25% of decode steps! Raising `max_running_requests = 64` (or `>= concurrency // dp_size`) eliminates the tail wave in a single parameter change (**+15% to +30%**).
- Always align **CUDA Graph decode max batch size** (`cuda_graph_max_bs` or `cuda_graph_max_bs_decode` — check `server_args_schema` for the exact flag name in this SGLang version!) with `max_running_requests // dp_size` so full waves never fall back to eager PyTorch execution.

## 2. Prefill Chunking & Token Budget Coupling
- **Offline Throughput**: Scaling `chunked_prefill_size` (`4096 -> 8192 -> 16384 -> 32768`) and matching `max_prefill_tokens` halves prefill iterations, amortizes MoE expert weight loads, and cuts NCCL barrier count.
  - *Exception*: On PCIe-only nodes or models with `_short_conv` workspace limits, overly large chunks (`>=16384`) can either elongate blocking PCIe AllReduce windows or exceed conv kernel workspace; step up/down one power of 2 and verify.
- **Online Strict TTFT / TPOT SLO (`slo_qps`)**:
  - Increasing `chunked_prefill_size` boosts prefill throughput (`TTFT`), but an oversized chunk stalls interleaved decode steps and spikes `TPOT`! Check current `ttft_p50_ms` vs `tpot_avg_ms` headroom in `accepted_metrics` before moving `chunked_prefill_size` or `prefill_decode_interval`.

## 3. Prefix Cache & CPU Scheduler Overhead
- When workload uses independent unshared prompts (zero prefix reuse across requests), RadixCache tree hashing/insertion/eviction adds pure CPU scheduler overhead; `disable_radix_cache=True` (when compatible with hybrid SWA/Mamba cache) trims per-step host overhead.
- Check `mem_fraction_static` headroom: leaving `0.65–0.78` avoids OOM during large CUDA Graph capture (`bs=128/256`) or DeepSeek-V4 SWA/Full KV pool partitioning (`SWA pool cap leaves no room for full KV pool`).
