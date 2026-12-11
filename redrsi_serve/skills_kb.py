"""Scenario-Isolated Runtime Experience Store (`skills_kb.py`).

Design Principles for Strict Universality:
1. ZERO external static `SKILL.md` mounting by default (prevents legacy schema clashes & biased recipes).
2. ZERO hardcoded model/hardware priors (works identically on NVIDIA GPUs, Ascend 950DT NPUs, AMD ROCm, etc.).
3. ZERO cross-scenario experience leakage: experiences are strictly scoped to the exact current
   `(engine_kind, model_id, accelerator_name, world_size)` scenario fingerprint inside `run_dir`.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import threading
import time
from typing import Any, Dict, List, Tuple


def compute_scenario_id(
    engine_kind: str,
    model_name: str,
    accelerator_name: str,
    tp_size: int,
) -> str:
    raw = f"{engine_kind.strip().lower()}|{model_name.strip().lower()}|{accelerator_name.strip().lower()}|tp{int(tp_size)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


class RoleSkillsAndKnowledgeBase:
    """Strictly scenario-local experience ledger (no external Skills or cross-scenario KB contamination)."""

    def __init__(
        self,
        repo_root: pathlib.Path,
        run_dir: pathlib.Path,
        scenario_id: str = "",
        enable_external_skills: bool = False,
    ) -> None:
        self.repo_root = repo_root
        self.run_dir = run_dir
        self.scenario_id = scenario_id or "local_run"
        self.enable_external_skills = enable_external_skills
        self.run_kb_file = run_dir / "scenario_experience.jsonl"
        self._lock = threading.Lock()

    def build_role_context(self, role: str, model_name: str = "") -> Tuple[str, List[str], int]:
        """Return `(formatted_markdown_context, mounted_skill_names, matched_kb_count)` for THIS scenario only."""
        entries: List[Dict[str, Any]] = []
        with self._lock:
            if self.run_kb_file.is_file():
                for ln in self.run_kb_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    # Strict scenario isolation: ignore any record whose scenario_id does not match
                    if str(obj.get("scenario_id") or "") != self.scenario_id:
                        continue
                    entries.append(obj)

        bullets: List[str] = []
        for entry in reversed(entries):
            e_role = str(entry.get("role") or "")
            kind = str(entry.get("kind") or "")
            gain = entry.get("primary_gain_pct")
            # Show all adopted wins across roles (so team coordinates) + role-local negative boundaries
            if kind == "negative_boundary" and e_role and e_role != role:
                continue
            summary = str(entry.get("summary") or "").strip()
            if not summary:
                continue
            tag = f"+{float(gain):.2f}% ADOPTED" if (gain is not None and float(gain) > 0) else "NEGATIVE_BOUNDARY"
            bullets.append(f"- [{tag}] {summary[:220]}")
            if len(bullets) >= 12:
                break

        if not bullets:
            return "", [], 0

        section = (
            f"### Verified Findings in Current Scenario (`{self.scenario_id}` Only)\n"
            + "\n".join(bullets)
        )
        return section, [], len(bullets)

    def record_accepted_experience(
        self,
        role: str,
        model_name: str,
        target_scope: str,
        speedup_pct: float,
        after_tok_s: float,
        hypothesis: str,
        launch_updates: Dict[str, Any],
    ) -> None:
        item = {
            "ts": round(time.time(), 2),
            "scenario_id": self.scenario_id,
            "kind": "adopted_recipe",
            "role": role,
            "model_name": model_name,
            "target_scope": target_scope,
            "primary_gain_pct": round(float(speedup_pct), 2),
            "after_metric": round(float(after_tok_s), 2),
            "launch_overrides": dict(launch_updates or {}),
            "summary": f"[{role}] `{target_scope}` -> +{speedup_pct:.2f}% ({after_tok_s} tok/s): {hypothesis[:140]}",
        }
        with self._lock:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with self.run_kb_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    def record_negative_experience(
        self,
        role: str,
        model_name: str,
        target_scope: str,
        reject_reason: str,
    ) -> None:
        item = {
            "ts": round(time.time(), 2),
            "scenario_id": self.scenario_id,
            "kind": "negative_boundary",
            "role": role,
            "model_name": model_name,
            "target_scope": target_scope,
            "primary_gain_pct": 0.0,
            "summary": f"[{role}] `{target_scope}` rejected: {reject_reason[:150]}",
        }
        with self._lock:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with self.run_kb_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
