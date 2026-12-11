"""RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving.

Layered package overview (see `docs/ARCHITECTURE.md` for full diagram):
- `redrsi_serve.governance`    : Typed contracts, zero-trust write sandbox, and roofline model.
- `redrsi_serve.orchestration` : Solver LLM client, SJF verification scheduler, and specialist team.
- `redrsi_serve.runtime`       : Hardware probes, workspace/lifecycle/evaluation/hotswap/profiling mixins.
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
