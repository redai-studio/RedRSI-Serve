# RedRSI-Serve Codebase Architecture

RedRSI-Serve is organized as a **layered, zero-external-dependency Python package** (`redrsi_serve/`) whose subpackages directly mirror the four subsystems of the Technical Report (Section 3 & Section 4, Figure 3).

```text
redrsi_serve/
├── run.py                          # Unified CLI entrypoint (`start`, `doctor`, `tui`, `web`, `demo`, `evolve`, `stop`)
├── doctor.py                       # Preflight environment & AI-agent JSON readiness probe
├── board.py                        # Thread-safe `SharedOptimizationBoard` (facade re-exporting `governance/*`)
├── scheduler_and_agents.py         # Backward-compatible facade re-exporting `orchestration/*`
├── engine.py                       # `ResidentSGLangEngine` composed from `runtime/*` mixins (facade)
├── nested_workflow.py              # `ParallelNestedWorkflowRunner` (6-step per-agent inner workflow)
│
├── governance/                     # Layer 1 — Zero-Trust Contracts, Write Sandbox & Roofline (§4.1)
│   ├── contracts.py                # Mutable Red records and immutable snapshots, candidates, execution identities, receipts and verdicts
│   ├── benchmark.py                # Trial planning and aggregation contracts, full-batch default
│   ├── gate.py                     # Numerical, screening, SLO and promotion rules
│   ├── sandbox.py                  # Engine-only write ACLs, AST symbol fences, model/engine graph introspector
│   └── roofline.py                 # Analytical heterogeneous accelerator Speed-of-Light (Roofline) model
│
├── orchestration/                  # Layer 2 — Multi-Agent Workflows & Verification Task Scheduler (§3.2–§3.4, §4.2)
│   ├── llm_client.py               # Zero-dependency OpenAI-compatible solver client & JSON proposal extractor
│   ├── scheduler.py                # Duration-aware SJF + linear aging `CentralGPUScheduler` & CPU precheck pool
│   ├── team.py                     # Concurrent specialist team specs, role prompts, & `AgentTeamManager`
│   └── workflow_helpers.py         # `ThreadSafeTaskNotes`, workload diagnostics, & source-span inspector
│
├── runtime/                        # Layer 3 — RSI-Adapted Serving Engine Runtime (§4.3)
│   ├── hardware.py                 # GPU/NPU/ROCm discovery, serving Python resolution, HTTP/network helpers
│   ├── workspace.py                # `EngineWorkspaceMixin`: isolated git worktrees, peer SSH sync, CPU compile
│   ├── lifecycle.py                # `EngineLifecycleMixin`: worker launch/stop, IPC resident weight-cache daemon
│   ├── slot.py                     # EngineSlot protocol and native resident engine transitions
│   ├── evaluation.py               # Numerical evidence collection and benchmark dispatch
│   ├── hotswap.py                  # `EngineHotSwapMixin`: Tier-1/2/3 hot-swap routing & git commit/revert
│   └── profiling.py                # `EngineProfilingMixin`: stage waterfall & hardware hotspot trace attribution
│
├── data/                           # Static packaged assets (no inline HTML blobs in Python)
│   ├── workflow_policy.json        # Universal 6-step workflow policy defaults
│   └── observatory.html            # Bilingual Web Observatory frontend template
│
└── Supporting Modules
    ├── workflow_evolution.py       # Inner-loop dynamic agent spawning/pruning (`+Add / -Prune`)
    ├── outer_evolution.py          # Outer-loop Pareto trajectory auditing & scoped Markdown KB distillation
    ├── skills_kb.py                # Hardware-scoped Markdown experience memory
    ├── engine_taxonomy.py          # AST-based Tier-1/2/3 modification classifier
    ├── sglang_hot_hook.py          # SGLang ZMQ worker hot-swap hook
    ├── vllm_entrypoint.py          # Authenticated `/orsi/control` vLLM API server wrapper
    ├── vllm_worker_extension.py    # vLLM / vLLM-Ascend `RSIWorkerExtension`
    ├── investigator.py             # Bounded ReAct code investigator & task notes
    ├── bootstrap.py                # Autonomous startup failure recovery
    ├── reference_pack.py           # Immutable golden numerical reference serialization
    ├── operator_probe.py           # Graph-replay resident micro-operator diagnostic
    ├── async_benchmark.py          # Asyncio HTTP/1.1 bounded-concurrency load generator
    ├── agent_session_bench.py      # Multi-turn multimodal agent session benchmark
    ├── gui.py / web_dashboard.py   # Bilingual Terminal Kanban TUI & Web Observatory server
    └── demo.py                     # 0-GPU showcase generator
```

## Identity and evidence

A `Snapshot` identifies the published revision, deployment and baseline metrics. A `Candidate` detaches a proposal from its mutable `PatchRequest` and can retain the snapshot it targets. The existing scheduler continues to deduplicate with `PatchRequest.normalized_fingerprint()`.

An `ExecutionIdentity` names the exact deployment, workload, reference and device binding. It excludes queue position, proposer and promotion threshold. A `MeasurementReceipt` carries measured values. A `GateVerdict` describes eligibility for publication. Converting an existing `AttemptRecord` preserves its historical publication fields separately, including absent measurements. A new receipt alone cannot reconstruct a publication record.

## Resident engine state

Each `ResidentSGLangEngine` owns one `slot`. The `EngineSlot` protocol exposes `inspect / plan / apply / verify / commit / rollback / recover`. The resident adapter reuses the SGLang and vLLM control channels. Another adapter, including RSInfer, can implement the protocol without adding an engine to the scheduler. Only the original Red execution path is active.

| Identity | Evidence and limit |
| --- | --- |
| Hot compatibility | Model, backend, device binding, topology, environment overrides and cold settings. Only the SGLang hot keys can be omitted. The existing classifier and native capacity checks still determine the transition. |
| Exact deployment | Materialized source ID, all launch and stage settings, environment and binding. Without a supplied source ID, inspection uses the clean Git tree and reports an unknown ID for an uncommitted workspace. |
| Observed runtime | Current generation, run directory, live process and acknowledged worker evidence. SGLang supplies rank-zero observations per stage. vLLM verifies every expected worker and rank. Stopped, dirty, cold-only and unverified instances have no confirmed runtime ID. |

`inspect()` reads the last native observation without a new worker request. Explicit `verify()` refreshes the handshake independently of numerical acceptance. Startup and accepted-state refresh reuse their existing replies. Native commit and rollback affect resident state only. Recovery before an operator probe retains its separate numerical check.

## Evaluation, Benchmark and Gate

`runtime.evaluation.evaluate` calls `Benchmark.prepare` once. Each `plan_trials` result is an independent batch. The dispatcher returns one receipt per trial ID. Evaluation validates the batch before calling `consume` in plan order, even for out-of-order results. An empty plan ends the measurement with `finalize`. A capacity-search benchmark could select another batch from the previous evidence. A pool dispatcher could execute the batch concurrently. Neither Goodput search nor parallel dispatch is enabled.

The Red candidate path retains its early numerical checks, untimed warmups, diagnostic FastProbe and conditional matched-wave screen. The formal `FullBatchBenchmark` issues exactly one trial. The request benchmark reports whole-batch throughput. The optional session benchmark keeps its P90 TTFT objective and separate wall throughput. The pure Gate checks the error-rate contract first and qualifies a latency at or below `best_ms / (1 + min_gain_pct / 100)`, with the existing 0.35% default. Re-evaluating a receipt never runs inference or publishes a change.

## Measurement evidence

The scheduler owns submissions and diagnostic probes. The runtime labels the actual exit from verification. The board persists aggregate counters in `shared_board.json` under `micro_metrics`, outside agent snapshots, evolution inputs and stopping rules.

| Evidence | Counting rule |
| --- | --- |
| `investigations`, `operator_probes` | One investigation start per first step. A standalone operator probe has its own outcome, even if it fails or is cancelled. Neither creates a candidate. |
| `scheduler` | Candidate submissions, dispatches, dispatched queue and CPU precheck seconds. CPU compilation time can overlap other work. |
| `candidate_terminals` | One terminal per request ID. Submission, precheck, compilation, unit test, application, runtime, commit and interruption failures remain separate. |
| Verification | Accuracy, FastProbe, inactive code and matched-wave exits precede the full batch. A full-batch SLO rejection differs from insufficient performance. Only a successful commit counts as accepted. |
| `agent_rounds`, `investigation_tools` | Count round outcomes, repairs, claims and submissions separately. Tool novelty uses the investigator's existing per-round call and result digest. |
| `llm`, `llm_stage:*`, `llm_agent:*` | One logical call can have several wire attempts. Count usage for every reported response, including retries. Stage and agent breakdowns are subsets of the total. Cache hit rate divides cached tokens by input tokens on responses with valid cache accounting. Coverage reports the share of responses with this evidence. USD per valid trial requires explicit costs on all attempts. |
| `gpu` | One monotonic timeline partitions target capacity into exclusive card-seconds. Nested cleanup pauses the outer phase. Warmup includes embedded JIT. CPU precompilation uses no devices and is reported in CPU seconds. Only separately timed device compilation belongs to `compile`. Failed or interrupted formal windows have their own bucket. |
| `control`, `device_samples` | Board serialization and write time through the previous flush, plus external sampler counts and collection time when available. These can overlap the device timeline. |

`attempts.jsonl` records `measurement_terminal` beside each legacy attempt. A cancelled request may have no attempt. Resume carries the counters independently of the recent-rejection window. Older runs without counters have no retrospective coverage. The legacy accepted and rejected ledgers retain their original semantics.

`shared_board.json.micro_gate` summarizes evidence for offline comparisons. Valid trials include complete SLO-compliant performance measurements even when publication fails. The hourly rates use observed controller time including startup and exclude downtime between processes. The existing `gpu_lock.gpu_busy_ratio_pct` measures mutex occupancy. Hardware busy time requires fresh device samples. Pool allocation stays null without a pool lease record.

Use `redrsi_serve.board.compare_reports(reference, trial, limits)` with matched `micro_gate` reports and an explicit mapping from metric to `("higher" | "lower", absolute_AA_margin)`. A failed invariant or a missing requested value prevents a pass. This comparison has no effect on the full-batch objective, the 0.35% default threshold or agent decisions.

## Design Principles

1. **Strict Separation of Concerns**:
   - **`governance/`** is pure CPU logic with zero subprocess or network side effects (contracts, AST fences, roofline math).
   - **`orchestration/`** owns concurrency, LLM communication, SJF verification scheduling, and specialist fleet lifecycle without touching engine internals.
   - **`runtime/`** isolates process management, distributed IPC caching, hot-swap execution, and numerical verification into orthogonal mixins composed into `ResidentSGLangEngine`.
   - **Static Frontend Isolation**: The Web Observatory UI lives in `redrsi_serve/data/observatory.html` instead of inside Python source.
2. **Facade Pattern for 100% Backward Compatibility**:
   - Top-level modules (`redrsi_serve.board`, `redrsi_serve.scheduler_and_agents`, `redrsi_serve.engine`, `redrsi_serve.nested_workflow`) remain stable public facades re-exporting symbols from their respective subpackages, ensuring zero breakage for downstream scripts and all 120+ unit tests.
3. **Zero Mandatory Third-Party Dependencies**:
   - Every layer above uses only the Python ($\ge 3.9$) standard library (`dependencies = []` in `pyproject.toml`), allowing drop-in deployment on air-gapped NVIDIA GPU and Huawei Ascend NPU pods.
