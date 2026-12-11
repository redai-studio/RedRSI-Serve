"""Orchestration layer: solver LLM client, SJF verification scheduler, specialist team, and workflow helpers."""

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
]
