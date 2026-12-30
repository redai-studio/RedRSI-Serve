"""Zero-leakage Direct-Goal control arm: free tool/action loop without RedRSI-Serve context or hot runtime.

Strictly isolates Direct-Goal from RedRSI-Serve's system contributions:
1. Context isolation: receives ONLY bare `/goal` user-visible base information (`model_name`, `gpu_name`,
   `topology_summary`, `engine_dir`, `current_launch`, `baseline_tok_s`, `current_best_tok_s`,
   `search_elapsed_sec`, `search_budget_minutes`) plus its own prior `(action, result)` history.
   NEVER receives `stage_waterfall`, `roofline`, `sol_ratio_pct`, `hotspots`, `profiler_verified_python_hotpaths`,
   `workload_observation`, `hot_resident_launch_keys`, or `valid_launch_flags_schema`.
2. Tool isolation: exposes ONLY bare source inspection tools (`read_file_range | search_codebase | check_python_syntax`);
   excludes `request_micro_probe` and `inspect_runtime_state`. Any CLI flags must be discovered by reading engine code.
3. Runtime isolation: evaluated via cold black-box engine restarts against the same frozen `reference_pack.json`
   without Tier-1/2 weight-resident hot-swaps or Tier-3 IPC WeightCache.
"""
import concurrent.futures
import dataclasses
import json
import time
import uuid

from redrsi_serve.investigator import InvestigationToolbox
from redrsi_serve.source_control import published_source_dir
from redrsi_serve.board import PatchRequest, FileEdit, CudaExtensionSpec


_BARE_DIRECT_TOOLS = ("read_file_range", "search_codebase", "check_python_syntax")


class DirectGoalRunner:
    def __init__(self, agent_id, llm, scheduler, board, engine_dir):
        self.agent_id, self.llm, self.scheduler, self.board = agent_id, llm, scheduler, board
        self.engine_dir = engine_dir
        self.history = []
        self.last_feedback = ''
        self.step = 0
        self.root = board.run_dir / 'direct_goal'
        self.root.mkdir(exist_ok=True)

    def run_one_workflow_round(self, stop_ev):
        self.step += 1
        with self.board._lock:
            commit = self.board.current_commit
            snapshot = self.board.bare_snapshot_for_direct_goal(self.engine_dir)
        source_dir = published_source_dir(self.engine_dir, self.board.run_dir, commit)
        snapshot['engine_dir'] = str(source_dir)
        snapshot['tool_arguments'] = {
            k: v for k, v in InvestigationToolbox.TOOL_ARGUMENTS.items() if k in _BARE_DIRECT_TOOLS
        }
        system = (
            'Optimize the target inference engine for the highest verified throughput within the supplied time budget. '
            'Preserve model semantics and satisfy the frozen accuracy/performance gate. You may inspect the engine source '
            'tree and propose source/config changes. Choose your own strategy and sequence of actions. '
            'Return one JSON action: '
            '{"action":"tool","tool":"read_file_range|search_codebase|check_python_syntax","args":{...}} '
            'or {"action":"submit","target_scope":"...","hypothesis":"...",'
            '"edits":[{"file_path":"...","symbol_name":"...","search_code":"exact source","replace_code":"..."}],'
            '"launch_updates":{},"env_updates":{},"prefill_launch_updates":{},"decode_launch_updates":{},'
            '"unit_test_code":"","cuda_extension":null} '
            'or {"action":"finish","summary":"..."}. '
            'To discover valid CLI/server arguments, read the engine source files directly (e.g. server_args.py). '
            'For CUDA extension, use {"ext_name":"...","cuda_source":"...","cpp_source":"...","extra_cuda_cflags":[]}.'
        )
        self.board.update_agent_status(self.agent_id, 'global_coordinator', 'direct_goal_reasoning', f'Free action {self.step}')
        recent_hist = self.history[-16:]
        compact_hist = []
        for idx_h, h_item in enumerate(recent_hist):
            cap = 8000 if idx_h >= len(recent_hist) - 4 else 1600
            r_raw = h_item.get('result')
            r_str = json.dumps(r_raw, ensure_ascii=False) if not isinstance(r_raw, str) else r_raw
            compact_r = r_raw if len(r_str) <= cap else (r_str[:cap] + f"... [truncated {len(r_str) - cap} chars]")
            compact_hist.append({'action': h_item.get('action'), 'result': compact_r})
        proposal, seconds, tokens_s = self.llm.chat_json_with_stats(
            system,
            json.dumps({'runtime': snapshot, 'history': compact_hist, 'last_error': self.last_feedback}, ensure_ascii=False),
            temperature=0.3,
        )
        (self.root / f'{self.step:05d}-proposal.json').write_text(json.dumps(proposal, ensure_ascii=False, indent=2))
        if stop_ev.is_set():
            return
        action = proposal.get('action')
        if action == 'tool':
            tool_name = str(proposal.get('tool', '')).strip()
            if tool_name not in _BARE_DIRECT_TOOLS:
                result = {
                    'ok': False,
                    'error': f'Tool {tool_name!r} is not available in bare direct-goal mode; allowed tools: {list(_BARE_DIRECT_TOOLS)}',
                }
            else:
                result, _ = InvestigationToolbox(
                    engine_dir=source_dir,
                    runtime_snapshot=snapshot,
                    micro_probe_fn=None,
                ).execute_tool(tool_name, proposal.get('args') or {})
        elif action == 'submit':
            req = PatchRequest(
                req_id=f'direct-{self.step}-{uuid.uuid4().hex[:6]}',
                agent_id=self.agent_id,
                role='global_coordinator',
                target_scope=proposal.get('target_scope', 'direct-proposal'),
                hypothesis=proposal.get('hypothesis', ''),
                edits=[FileEdit(**e) for e in proposal.get('edits', [])],
                launch_updates=proposal.get('launch_updates') or {},
                env_updates=proposal.get('env_updates') or {},
                prefill_launch_updates=proposal.get('prefill_launch_updates') or {},
                decode_launch_updates=proposal.get('decode_launch_updates') or {},
                unit_test_code=proposal.get('unit_test_code') or '',
                cuda_extension=CudaExtensionSpec(**proposal['cuda_extension']) if proposal.get('cuda_extension') else None,
            )
            self.board.update_agent_status(
                self.agent_id, 'global_coordinator', 'queued_gpu', req.hypothesis, req.target_scope,
                think_sec=seconds, llm_tok_s=tokens_s,
            )
            fut = self.scheduler.submit(req)
            while True:
                try:
                    raw_rec = dataclasses.asdict(fut.result(timeout=5))
                    break
                except concurrent.futures.TimeoutError:
                    if stop_ev.is_set() and fut.cancel():
                        return
            # Return only black-box evaluation outcome (strip RedRSI-Serve internal eval_telemetry)
            result = {
                'accepted': raw_rec.get('accepted'),
                'apply_mode': raw_rec.get('apply_mode'),
                'before_tok_s': raw_rec.get('before_tok_s'),
                'after_tok_s': raw_rec.get('after_tok_s'),
                'before_ms': raw_rec.get('before_ms'),
                'after_ms': raw_rec.get('after_ms'),
                'speedup_pct': raw_rec.get('speedup_pct'),
                'gpu_eval_sec': raw_rec.get('gpu_eval_sec'),
                'reject_reason': raw_rec.get('reject_reason'),
                'git_commit': raw_rec.get('git_commit'),
            }
        elif action == 'finish':
            self.board.request_manual_stop('Direct-goal agent finished: ' + str(proposal.get('summary', ''))[:200])
            result = {'finished': True}
        else:
            result = {'error': 'Unknown action; use tool, submit or finish'}
        self.last_feedback = ''
        self.history.append({'action': proposal, 'result': result})
        (self.root / f'{self.step:05d}-result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
