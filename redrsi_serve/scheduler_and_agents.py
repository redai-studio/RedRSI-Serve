"""Backward-Compatible Facade for `redrsi_serve.orchestration`.

The orchestration layer is decomposed into focused submodules:
- `redrsi_serve.orchestration.llm_client` : OpenAI-compatible solver client & JSON extractor
- `redrsi_serve.orchestration.scheduler`  : Duration-aware SJF + aging verification scheduler
- `redrsi_serve.orchestration.team`       : Dynamic multi-agent specialist fleet manager
"""

from __future__ import annotations

from redrsi_serve.board import verify_role_write_acl_and_hygiene
from redrsi_serve.orchestration.llm_client import (
    _DIRECT_OPENER,
    _ENV_OPENER,
    _PROPOSAL_SCHEMA_KEYS,
    OpenAICompatibleLLMClient,
    _extract_json_dict,
    _is_private_or_local_url,
    load_dotenv_if_present,
)
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler, _QueuedItem
from redrsi_serve.orchestration.team import (
    AGENT_TEAM_SPECS,
    AgentTeamManager,
    DeepSeekAgentWorker,
    build_system_prompt_for_role,
)

__all__ = [
    "AGENT_TEAM_SPECS",
    "AgentTeamManager",
    "CentralGPUScheduler",
    "DeepSeekAgentWorker",
    "OpenAICompatibleLLMClient",
    "build_system_prompt_for_role",
    "load_dotenv_if_present",
    "verify_role_write_acl_and_hygiene",
]
