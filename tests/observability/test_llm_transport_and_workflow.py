"""Solver requests, workflow decisions and usage recorded at each stage."""

import concurrent.futures
import contextlib
import hashlib
import io
import json
import os
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

from redrsi_serve.investigator import InvestigationBudget, NativeReActInvestigator, TaskNotesManager
from redrsi_serve.orchestration.llm_client import OpenAICompatibleLLMClient, _DIRECT_OPENER
from redrsi_serve.nested_workflow import ParallelNestedWorkflowRunner, ThreadSafeTaskNotes
from tests._support import make_board


_provider_settings = contextlib.ExitStack()


def setUpModule():
    # Keep local provider settings out of the mocked wire contracts.
    _provider_settings.enter_context(patch("redrsi_serve.orchestration.llm_client.load_dotenv_if_present"))
    _provider_settings.enter_context(patch.dict(
        os.environ, ORSI_LLM_CONCURRENCY="6", REDRSI_LLM_DISABLE_THINKING="1",
    ))


def tearDownModule():
    _provider_settings.close()


def wire_response(body):
    return io.BytesIO(json.dumps(body).encode())


def reply(content='{"action":"abstain"}', reason="stop", **usage):
    return wire_response({
        "choices": [{"message": {"content": content}, "finish_reason": reason}], "usage": usage,
    })


def fixture_client(**options):
    return OpenAICompatibleLLMClient("http://localhost/v1", "unit-fixture", "model", **options)


class _WorkflowCase(unittest.TestCase):
    def setUp(self):
        self.board = make_board(self)
        self.root = self.board.run_dir
        self.board.set_baseline("base", 100, 1000, {}, {})

    def metrics(self):
        self.board.finalize_shutdown()
        return json.loads(self.board.board_file.read_text())["micro_metrics"]

    def make_runner(self, llm, scheduler, repo_root=None):
        return ParallelNestedWorkflowRunner(
            agent_id="a", role="schedule", mission="test", llm=llm, board=self.board,
            scheduler=scheduler, engine_dir=self.root, repo_root=repo_root or self.root,
            task_notes=ThreadSafeTaskNotes(self.root),
        )


class LLMAndAgentMetricsTests(_WorkflowCase):
    """Wire, logical-call and agent counts must not change the solver contract."""

    def setUp(self):
        super().setUp()
        self.client = fixture_client()
        self.client.metrics_board = self.board
        self.client.audit_dir = self.root / "llm_calls"

    def test_billed_retries_are_counted_but_do_not_change_requests(self):
        replies = [
            reply("", "length", prompt_tokens=100, completion_tokens=10,
                  prompt_tokens_details={"cached_tokens": 90}, prompt_cache_hit_tokens=90),
            reply('{"summary":"..."}', prompt_tokens=20, completion_tokens=2,
                  prompt_cache_hit_tokens=0, completion_tokens_details={"reasoning_tokens": 1}),
            reply(prompt_tokens=50, completion_tokens=4, cost_usd=0.003),
        ]
        with patch.object(_DIRECT_OPENER, "open", side_effect=replies) as send:
            obj, _, _ = self.client.chat_json_with_stats("role", "task", board=self.board, agent_id="a")
        self.assertEqual(obj, {"action": "abstain"})
        requests = [call.args[0].data for call in send.call_args_list]
        self.assertEqual([json.loads(p)["max_tokens"] for p in requests], [8192, 16384, 32768])
        self.assertEqual(json.loads(requests[0]), {
            "model": "model", "messages": [{"role": "system", "content": "role"},
                                           {"role": "user", "content": "task"}],
            "temperature": .35, "max_tokens": 8192, "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"thinking": False},
        })
        audits = [json.loads(p.read_text()) for p in self.client.audit_dir.glob("*.json")]
        self.assertEqual(len({a["call_id"] for a in audits}), 1)
        self.assertCountEqual([a["request_sha256"] for a in audits],
                              [hashlib.sha256(p).hexdigest() for p in requests])
        counts = self.metrics()
        self.assertEqual(counts["llm"], counts["llm_agent:a"])
        self.assertNotIn("unit-fixture", json.dumps([counts, audits]))
        self.assertNotIn("micro_metrics", self.board.full_dict())
        m = counts["llm"]
        self.assertEqual((m["logical_calls"], m["attempts"], m["retries"], m["succeeded"]), (1, 3, 2, 1))
        self.assertEqual((m["truncated"], m["placeholder"], m["reasoning_tokens"]), (1, 1, 1))
        self.assertEqual((m["input_tokens"], m["output_tokens"]), (170, 16))
        self.assertEqual((m["cache_reported"], m["cached_input_tokens"], m["cache_eligible_tokens"]), (2, 90, 120))
        self.assertEqual((m["cost_reported"], m["cost_usd"]), (1, 0.003))
        self.assertEqual(self.client.total_calls, 3)  # legacy response count

    def test_absent_malformed_and_out_of_range_cache_not_observed_as_zero(self):
        with patch.object(_DIRECT_OPENER, "open", side_effect=[
            reply(prompt_tokens=10, prompt_tokens_details="unknown"),
            reply(prompt_tokens=10, prompt_cache_hit_tokens=11),
            reply(prompt_tokens=10, prompt_cache_hit_tokens=-1),
        ]):
            for _ in range(3):
                self.client.chat_json("s", "u")
        m = self.metrics()["llm"]
        self.assertEqual(m["input_tokens"], 30)
        self.assertNotIn("cache_eligible_tokens", m)
        self.assertNotIn("cost_usd", m)

    def test_http_fallback_and_timeout_preserve_control_flow(self):
        bad_request = HTTPError("http://localhost", 400, "", {}, io.BytesIO(b"{}"))
        self.addCleanup(bad_request.close)
        with patch.object(_DIRECT_OPENER, "open", side_effect=[bad_request, reply(), TimeoutError()]) as send:
            self.client.chat_json("s", "u")
            with self.assertRaises(TimeoutError):
                self.client.chat_json("s", "u")
        self.assertEqual(send.call_count, 3)
        m = self.metrics()["llm"]
        self.assertEqual((m["logical_calls"], m["attempts"], m["retries"]), (2, 3, 1))
        self.assertEqual((m["parameter_fallbacks"], m["timeouts"], m["failed"], m["succeeded"]), (1, 1, 1, 1))
        self.assertEqual(self.client.total_calls, 1)

    def test_bounded_parse_failures_do_not_gain_an_attempt(self):
        with patch.object(_DIRECT_OPENER, "open", side_effect=[reply("bad") for _ in range(3)]):
            with self.assertRaisesRegex(ValueError, "bounded retries"):
                self.client.chat_json("s", "u")
        m = self.metrics()["llm"]
        self.assertEqual((m["failed"], m["invalid_json"], m["attempts"]), (1, 3, 3))

    def test_actual_concurrency_and_usage_are_thread_local(self):
        barrier = threading.Barrier(2)

        def send(req, **kw):
            n = int(json.loads(req.data)["messages"][1]["content"])
            barrier.wait(timeout=3)
            return reply(prompt_tokens=n)

        def call(n):
            self.client.chat_json("s", str(n))
            return self.client.last_call_metrics["input_tokens"]

        with patch.object(_DIRECT_OPENER, "open", side_effect=send), concurrent.futures.ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(call, [7, 11])), [7, 11])
        m = self.metrics()["llm"]
        self.assertEqual((m["concurrency_1"], m["concurrency_2"], m["input_tokens"]), (1, 1, 18))

    def test_source_repetition_is_measured_outside_step_context(self):
        def step(name, prompt, ctx, out):
            self.assertNotIn("tool_metrics", json.dumps(ctx))
            return {"action": "tool", "tool": "search_codebase"}, {"input_tokens": 3}

        report = NativeReActInvestigator(step).investigate(
            round_num=1, toolbox=SimpleNamespace(execute_tool=lambda *_: ({"ok": True}, True)),
            task_notes=TaskNotesManager(self.root), context={}, budget=InvestigationBudget(),
            out_dir=self.root / "investigate",
        )
        self.assertEqual(report["stop_reason"], "zero_new_info_auto_stop")
        m = report["tool_metrics"]
        self.assertEqual((m["novel"], m["repeated"], m["source_calls"]), (1, 2, 3))
        self.assertEqual(report["usage"]["input_tokens"], 9)

    def test_nested_round_uses_the_same_calls_and_observes_abstention(self):
        engine = SimpleNamespace(engine_kind="sglang", gpu_count=1, decode_host="", env_overrides={})
        runner = self.make_runner(self.client, SimpleNamespace(engine=engine), Path(__file__).resolve().parents[2])
        with patch.object(runner, "_get_or_refresh_digest", return_value={}), \
                patch.object(_DIRECT_OPENER, "open", side_effect=[
                    reply('{"action":"insufficient_evidence"}', prompt_tokens=44),
                    reply('{"summary":"investigate later"}'), reply(),
                ]) as send:
            runner.run_one_workflow_round(threading.Event())
        self.assertEqual(send.call_count, 3)
        self.assertNotIn("tool_metrics", send.call_args_list[1].args[0].data.decode())
        m = self.metrics()
        self.assertEqual(m["agent_rounds"]["abstained"], 1)
        self.assertEqual(m["agent:a"]["ended"], 1)
        self.assertEqual(m["llm_stage:investigate"]["input_tokens"], 44)
        self.assertEqual(m["investigations"]["stop_insufficient_evidence"], 1)
        self.assertEqual(m["llm"]["logical_calls"], 3)
        self.assertNotIn("candidate_terminals", m)
