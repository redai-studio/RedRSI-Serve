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
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from redrsi_serve import run
from redrsi_serve.board import SharedOptimizationBoard
from redrsi_serve.direct_goal import DirectGoalRunner
from redrsi_serve.investigator import (
    ExternalCLIInvestigator, InvestigationBudget, NativeReActInvestigator, TaskNotesManager,
)
from redrsi_serve.nested_workflow import ParallelNestedWorkflowRunner, ThreadSafeTaskNotes
from redrsi_serve.operator_probe import queued_probe_callback
from redrsi_serve.orchestration.llm_client import (
    OpenAICompatibleLLMClient, ProviderResponseError, WorkflowResponseError,
    _DIRECT_OPENER, _extract_json_dict,
)
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler
from redrsi_serve.orchestration.team import AgentTeamManager, DeepSeekAgentWorker
from tests._support import make_board, temp_dir


_provider_settings = contextlib.ExitStack()


def setUpModule():
    # Keep local provider settings out of the mocked wire contracts.
    _provider_settings.enter_context(patch("redrsi_serve.orchestration.llm_client.load_dotenv_if_present"))
    _provider_settings.enter_context(patch.dict(
        os.environ, ORSI_LLM_CONCURRENCY="6", REDRSI_LLM_DISABLE_THINKING="1", REDRSI_LLM_PROTOCOL="openai",
    ))


def tearDownModule():
    _provider_settings.close()


def wire_response(body):
    return io.BytesIO(json.dumps(body).encode())


def reply(content='{"action":"abstain"}', reason="stop", **usage):
    return wire_response({
        "choices": [{"message": {"content": content}, "finish_reason": reason}], "usage": usage,
    })


def gemini(answer='{"action":"abstain"}', reason="STOP", **counts):
    parts = [{"text": "private reasoning", "thought": True},
             {"text": answer[:8]}, {"text": answer[8:]}]
    return wire_response({"candidates": [{"finishReason": reason, "content": {"parts": parts}}],
                          "usageMetadata": counts})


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


class NativeTransportTests(unittest.TestCase):
    """Native and compatible transports carry the same prompts and decision schema."""

    def setUp(self):
        env = patch.dict(os.environ, {"GEMINI_API_BASE": "http://localhost/genai/v1beta",
                                     "GEMINI_API_KEY": "fixture", "GEMINI_MODEL": "demo",
                                     "REDRSI_LLM_PROTOCOL": "gemini",
                                     "OPENAI_BASE_URL": "http://localhost/v1", "OPENAI_API_KEY": "other",
                                     "OPENAI_MODEL": "compatible"}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_wire_contract_and_billed_thoughts(self):
        reply = gemini(promptTokenCount=100, cachedContentTokenCount=80,
                       candidatesTokenCount=10, thoughtsTokenCount=40, totalTokenCount=150)
        with patch.object(_DIRECT_OPENER, "open", return_value=reply) as send:
            client = OpenAICompatibleLLMClient()
            obj, _, _ = client.chat_json_with_stats("system", "task", .2, max_tokens=150)
        self.assertEqual(obj, {"action": "abstain"})
        req = send.call_args.args[0]
        self.assertEqual(send.call_count, 1)
        self.assertEqual(req.full_url, "http://localhost/genai/v1beta/models/demo:generateContent")
        self.assertEqual(req.get_header("X-goog-api-key"), "fixture")
        self.assertNotIn("Authorization", dict(req.header_items()))
        self.assertNotIn("fixture", str(req.data))
        self.assertEqual(json.loads(req.data), {
            "systemInstruction": {"parts": [{"text": "system"}]},
            "contents": [{"role": "user", "parts": [{"text": "task"}]}],
            "generationConfig": {"temperature": .2, "maxOutputTokens": 150,
                                 "responseMimeType": "application/json"}})
        m = client.last_call_metrics
        self.assertEqual((m["input_tokens"], m["output_tokens"], m["reasoning_tokens"],
                          m["cached_input_tokens"]), (100, 50, 40, 80))

    def test_truncated_native_text_uses_the_shared_retry_and_does_not_invent_cache(self):
        replies = [gemini('{"action":"wrong"}', "MAX_TOKENS", promptTokenCount=7, candidatesTokenCount=3),
                   gemini(promptTokenCount=9, candidatesTokenCount=5)]
        with patch.object(_DIRECT_OPENER, "open", side_effect=replies) as send:
            client = OpenAICompatibleLLMClient()
            result, _, _ = client.chat_json_with_stats("system", "task", max_tokens=80)
        self.assertEqual(result, {"action": "abstain"})
        m = client.last_call_metrics
        self.assertEqual((m["input_tokens"], m["output_tokens"], m["truncated"]), (16, 8, 1))
        self.assertNotIn("cached_input_tokens", m)
        self.assertEqual([json.loads(c.args[0].data)["generationConfig"]["maxOutputTokens"]
                          for c in send.call_args_list], [80, 160])

    def test_native_http_error_never_retries_with_openai_fallbacks(self):
        err = HTTPError("http://localhost", 400, "invalid", {}, io.BytesIO())
        self.addCleanup(err.close)
        with patch.object(_DIRECT_OPENER, "open", side_effect=err) as send:
            with self.assertRaises(HTTPError):
                OpenAICompatibleLLMClient().chat_json("system", "task")
        self.assertEqual(send.call_count, 1)

    def test_default_protocol_keeps_compatible_payload_even_with_native_profile_present(self):
        del os.environ["REDRSI_LLM_PROTOCOL"]
        reply = wire_response({"choices": [{"message": {"content": '{"action":"abstain"}'}}]})
        with patch.object(_DIRECT_OPENER, "open", return_value=reply) as send:
            self.assertEqual(OpenAICompatibleLLMClient().chat_json("system", "task"), {"action": "abstain"})
        req = send.call_args.args[0]
        self.assertEqual(req.full_url, "http://localhost/v1/chat/completions")
        self.assertEqual(json.loads(req.data)["model"], "compatible")
        self.assertNotIn("X-goog-api-key", dict(req.header_items()))


class WorkflowFutureTimeoutTests(_WorkflowCase):
    """A worker timeout is a terminal error even when polling for a measurement."""

    def setUp(self):
        super().setUp()
        self.future = concurrent.futures.Future()
        self.submit = Mock(return_value=self.future)
        self.stop = threading.Event()
        scheduler = SimpleNamespace(engine=SimpleNamespace(), submit=self.submit)
        self.runner = self.make_runner(None, scheduler)

    def run_round(self):
        proposal = {"action": "propose_candidate", "launch_overrides": {"max_running_requests": 12}}
        with patch.object(self.runner, "_get_or_refresh_digest", return_value={}), \
                patch.object(self.runner, "_call_llm", return_value=(proposal, 0, 0)), \
                patch.object(self.runner, "_validate_candidate_on_cpu", return_value=(True, "")):
            self.runner.run_one_workflow_round(self.stop)

    def assert_terminal(self, outcome):
        self.submit.assert_called_once()
        self.assertFalse(self.board.in_flight_claims)
        rounds = self.metrics()["agent_rounds"]
        self.assertEqual((rounds["ended"], rounds[outcome]), (1, 1))

    def assert_worker_timeout(self, run):
        error = concurrent.futures.TimeoutError("measurement timed out")
        self.future.set_exception(error)
        result = self.future.result

        def bounded_result(timeout):
            # Fail fast if a completed exception is mistaken for a wait timeout.
            if poll.call_count > 1:
                self.fail("repolled a completed Future")
            return result(timeout)

        with patch.object(self.future, "result", side_effect=bounded_result) as poll:
            with self.assertRaises(concurrent.futures.TimeoutError) as caught:
                run()
        self.assertIs(caught.exception, error)

    def test_nested_worker_timeout_releases_claim(self):
        self.assert_worker_timeout(self.run_round)
        self.assert_terminal("error")

    def test_direct_goal_worker_timeout(self):
        llm = Mock()
        llm.chat_json_with_stats.return_value = ({"action": "submit"}, 0, 0)
        direct = DirectGoalRunner("a", llm, self.runner.scheduler, self.board, self.board.run_dir)
        self.assert_worker_timeout(lambda: direct.run_one_workflow_round(self.stop))
        self.submit.assert_called_once()

    def test_operator_probe_worker_timeout(self):
        scheduler = SimpleNamespace(submit_probe=self.submit)
        probe = queued_probe_callback(scheduler, self.board, "a", "schedule", {}, self.stop)
        self.assert_worker_timeout(lambda: probe({"probe_kind": "operator_compare"}))
        self.submit.assert_called_once()

    def test_wait_timeout_keeps_same_submission_until_decision(self):
        record = SimpleNamespace(accepted=False, apply_mode="precheck_reject", reject_reason="rejected",
                                 eval_telemetry={}, seq_id=1, target_scope="launch")
        with patch.object(self.future, "result", side_effect=[concurrent.futures.TimeoutError(), record]):
            self.run_round()
        self.assert_terminal("decided")

    def test_wait_timeout_cancels_queued_request_on_stop(self):
        def stop_while_waiting(timeout):
            self.stop.set()
            raise concurrent.futures.TimeoutError()

        with patch.object(self.future, "result", side_effect=stop_while_waiting):
            self.run_round()
        self.assertTrue(self.future.cancelled())
        self.assert_terminal("interrupted")


class WorkflowResponseTests(unittest.TestCase):
    """Only a complete outer response may produce a workflow decision."""

    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        self.team = Mock()
        self.runner = ParallelNestedWorkflowRunner(
            agent_id="coordinator", role="global_coordinator", mission="", llm=None,
            scheduler=SimpleNamespace(engine=SimpleNamespace(env_overrides={})),
            board=SimpleNamespace(current_launch={}), team_mgr=self.team,
            engine_dir=root, repo_root=root, task_notes=None,
        )

    def test_both_wire_formats_preserve_the_same_valid_and_invalid_decisions(self):
        decision = {"summary": "probe", "target_scope": "scheduler", "launch_overrides": {"max_prefill_tokens": 4096}}
        good = json.dumps(decision)
        for protocol in ("openai", "gemini"):
            client = OpenAICompatibleLLMClient("http://localhost/base", "fixture", "model", protocol=protocol)
            for body in (good, '{"implementation":' + good, json.dumps(dict(decision, launch_overrides=[1]))):
                def response(*_, **kw):
                    wire = ({"choices": [{"message": {"content": body}, "finish_reason": "stop"}]}
                            if protocol == "openai" else
                            {"candidates": [{"content": {"parts": [{"text": body}]}, "finishReason": "STOP"}]})
                    return wire_response(wire)

                with self.subTest(protocol=protocol, body=body), patch.object(_DIRECT_OPENER, "open", response):
                    if body == good:
                        parsed = client.chat_json("system", "task")
                        req, _ = self.runner._parse_proposal_to_patch_request(parsed)
                        self.assertEqual(req.launch_updates, decision["launch_overrides"])
                    else:
                        with self.assertRaises(ValueError):
                            client.chat_json("system", "task")

    def test_never_promote_a_nested_object(self):
        inner = '{"launch_overrides":{"batch":128}}'
        for raw in (
            '{"action":"propose_candidate","implementation":' + inner,
            'Answer: ```json\n{"summary":"tune","config":' + inner + '\n```',
            '{"edits":[{"file_path":"x.py","search_code":"old","replace_code":"new"}]',
            '{"summary":"literal </think>","config":' + inner,
            '{"other":' + inner + '}',
            '[' + inner + ']',
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                _extract_json_dict(raw)

    def test_outer_decision_survives_prose_and_source_literals(self):
        decision = {"summary": "tune } \" {", "implementation": {"launch_overrides": {"batch": 128}}}
        raw = '<think>{"action":"example"}</think>Note: {"unused":true}.\n```json\n'
        self.assertEqual(_extract_json_dict(raw + json.dumps(decision) + '\n```'), decision)
        edit = {"file": "x.py", "search": '<think>', "replace": '</think>'}
        obj = {"search_replace_blocks": [edit]}
        self.assertEqual(_extract_json_dict(json.dumps(obj)), obj)

    def test_closing_only_reasoning_and_prose_labels(self):
        raw = 'Example: {"action":"inspect"}</think>\n[final] {"action":"abstain"}'
        self.assertEqual(_extract_json_dict(raw), {"action": "abstain"})

    def test_dsml_arguments_are_not_decisions(self):
        args = {"action": "example", "summary": "source"}
        invocation = ('<｜DSML｜invoke name="tool"><｜DSML｜parameter name="tool">search_codebase'
                      '</｜DSML｜parameter><｜DSML｜parameter name="args">' + json.dumps(args)
                      + '</｜DSML｜parameter>')
        self.assertEqual(_extract_json_dict(invocation + '</｜DSML｜invoke>'),
                         {"action": "tool", "tool": "search_codebase", "args": args})
        with self.assertRaises(ValueError):
            _extract_json_dict(invocation)
        with self.assertRaisesRegex(ValueError, "args"):
            _extract_json_dict(invocation.replace(json.dumps(args), "[1]") + '</｜DSML｜invoke>')

    def test_bad_fields_cannot_become_abstentions_or_partial_proposals(self):
        for key, value in (
            ("launch_overrides", [1]), ("launch_updates", []), ("env_overrides", ""),
            ("env_updates", {"X": [1]}), ("env_updates", False), ("prefill_launch_updates", None), ("decode_launch_updates", 0),
            ("edits", {}), ("search_replace_blocks", [{"file": "x.py", "search": "a", "replace": "b"}, 1]),
            ("edits", [{}]), ("edits", [{"file": "x.py", "search": [], "replace": "x"}]),
            ("cuda_extension", []), ("cuda_extension", {"cuda_source": "src", "extra_cuda_cflags": "-O2"}),
            ("fleet_actions", [1]), ("inspect_targets", {}), ("action", []), ("args", []),
        ):
            obj = {"summary": "proposal", key: value}
            with self.subTest(key=key, stage="response"), self.assertRaisesRegex(ValueError, key):
                _extract_json_dict(json.dumps(obj))
            with self.subTest(key=key, stage="implement"), self.assertRaisesRegex(ValueError, key):
                self.runner._parse_proposal_to_patch_request(obj)
        with self.assertRaisesRegex(ValueError, "launch_overrides"):
            _extract_json_dict('{"action":"propose_candidate","implementation":{"launch_overrides":[1]}}')
        with self.assertRaisesRegex(ValueError, "launch_updates"):
            self.runner._parse_proposal_to_patch_request({
                "fleet_actions": [{"op": "spawn", "role": "schedule"}],
                "launch_overrides": {"batch": 4}, "launch_updates": [],
            })
        self.team.apply_coordinator_fleet_actions.assert_not_called()

    def test_unknown_knobs_legacy_aliases_and_explicit_abstention_survive(self):
        obj = {
            "launch_updates": {"future_knob": {"action": "x", "batches": [1, 4]}},
            "env_updates": {"CLEAR": None, "N": 2}, "prefill_launch_updates": {"x": False},
            "decode_launch_updates": {"x": 0}, "cuda_extension": None,
            "edits": [{"file_path": "x.py", "search_code": " a ", "replace_code": " b "}],
        }
        req, _ = self.runner._parse_proposal_to_patch_request(_extract_json_dict(json.dumps(obj)))
        self.assertEqual(req.launch_updates, obj["launch_updates"])
        self.assertEqual(req.env_updates, {"CLEAR": None, "N": "2"})
        self.assertEqual(req.prefill_launch_updates, {"x": False})
        self.assertEqual(req.decode_launch_updates, {"x": 0})
        self.assertEqual(req.edits[0].replace_code, " b ")
        self.assertEqual(_extract_json_dict('{"action":"abstain"}'), {"action": "abstain"})


class WorkflowErrorTests(unittest.TestCase):
    """A transport failure or busy scheduler is not a malformed solver decision."""

    def check_round(self, error, kind):
        worker = DeepSeekAgentWorker.__new__(DeepSeekAgentWorker)
        worker.agent_id, worker.role = "a", "schedule"
        worker.board, worker.workflow_runner = Mock(), Mock()
        worker.board.should_stop.return_value = False, ""
        worker.board.snapshot_for_agent.return_value = {}
        worker._stop_ev = threading.Event()
        worker.workflow_runner.run_one_workflow_round.side_effect = error
        with patch.object(worker._stop_ev, "wait", lambda _: worker.stop()):
            worker._loop()
        feedback = worker.workflow_runner.last_feedback
        self.assertEqual("Ensure valid JSON" in feedback, kind == "format")
        self.assertNotIn("untrusted detail", feedback + str(worker.board.update_agent_status.call_args))
        worker.board.observe_counts.assert_called_once_with("workflow_errors", **{kind: 1})

    def test_server_and_network_errors_do_not_blame_solver(self):
        for exc, kind in ((HTTPError("u", 429, "limit", {}, io.BytesIO()), "rate_limit"),
                          (HTTPError("u", 503, "down", {}, io.BytesIO()), "provider"),
                          (URLError("untrusted detail"), "network"),
                          (TypeError("untrusted detail"), "internal"),
                          (WorkflowResponseError("Malformed workflow"), "format")):
            if isinstance(exc, HTTPError):
                self.addCleanup(exc.close)
            with self.subTest(kind=kind):
                self.check_round(exc, kind)

    def test_parse_dotenv_value_handles_quotes_and_inline_comments(self):
        from redrsi_serve.orchestration.llm_client import _parse_dotenv_value

        self.assertEqual(_parse_dotenv_value('"sk-abc"  # production'), "sk-abc")
        self.assertEqual(_parse_dotenv_value("'sk-abc#inner' # trailing"), "sk-abc#inner")
        self.assertEqual(_parse_dotenv_value(r'"a\"b#c" # comment'), 'a"b#c')
        self.assertEqual(_parse_dotenv_value("http://127.0.0.1:8000/v1  # local"), "http://127.0.0.1:8000/v1")
        self.assertEqual(_parse_dotenv_value("model#v2"), "model#v2")

    def test_bad_http_200_envelope_is_not_bad_model_json(self):
        for protocol, raw in (("openai", b'<html>gateway</html>'), ("openai", b'{"error":{}}'),
                              ("openai", b'{"choices":[{}]}'), ("gemini", b'{"candidates":[]}')):
            client = OpenAICompatibleLLMClient("http://localhost", "fixture", "m", protocol=protocol)
            with self.subTest(raw=raw), patch.object(_DIRECT_OPENER, "open", return_value=io.BytesIO(raw)) as send:
                with self.assertRaises(ProviderResponseError) as caught:
                    client.chat_json("system", "user")
                self.check_round(caught.exception, "provider")
                self.assertEqual(send.call_count, 1)

    def test_last_bad_request_after_truncated_answers_is_provider_error(self):
        client = OpenAICompatibleLLMClient("http://localhost", "fixture", "m", protocol="openai")
        truncated = b'{"choices":[{"finish_reason":"length","message":{"content":""}}]}'
        last = HTTPError("u", 400, "invalid", {}, io.BytesIO(b"invalid parameter"))
        self.addCleanup(last.close)
        with patch.object(_DIRECT_OPENER, "open", side_effect=[io.BytesIO(truncated), io.BytesIO(truncated), last]):
            with self.assertRaises(HTTPError):
                client.chat_json("system", "user")

    def test_scheduler_capacity_and_cancellation(self):
        scheduler = CentralGPUScheduler(SimpleNamespace(), Mock())
        self.addCleanup(scheduler.stop)
        scheduler.max_pending_requests = 0
        for exc in (scheduler.submit(SimpleNamespace(req_id="r")).exception(), concurrent.futures.CancelledError()):
            with self.subTest(error=exc):
                self.check_round(exc, "queue")

    def test_model_timeout_and_measurement_timeout_are_distinct(self):
        client = OpenAICompatibleLLMClient("http://localhost", "fixture", "m")
        with patch.object(_DIRECT_OPENER, "open", side_effect=TimeoutError()):
            with self.assertRaises(TimeoutError) as caught:
                client.chat_json("system", "user")
        self.check_round(caught.exception, "network")
        self.check_round(TimeoutError(), "timeout")

    def test_internal_type_error_does_not_resend(self):
        client = OpenAICompatibleLLMClient("http://localhost", "fixture", "m")
        runner = SimpleNamespace(llm=client, board=Mock(), agent_id="a")
        with patch.object(_DIRECT_OPENER, "open", side_effect=TypeError("implementation bug")) as send:
            with self.assertRaisesRegex(TypeError, "implementation bug"):
                ParallelNestedWorkflowRunner._call_llm(runner, "system", "user")
        self.assertEqual(send.call_count, 1)

    def test_legacy_signature_is_selected_before_call(self):
        calls = []

        def invoke(system, user, temperature, timeout):
            calls.append((system, user, temperature, timeout))
            return {"action": "abstain"}, 1, 2
        runner = SimpleNamespace(llm=SimpleNamespace(chat_json_with_stats=invoke), board=Mock(), agent_id="a")
        self.assertEqual(ParallelNestedWorkflowRunner._call_llm(runner, "s", "u")[0]["action"], "abstain")
        self.assertEqual(calls, [("s", "u", 0.3, 210.0)])


class InvestigationUsageTests(_WorkflowCase):
    """Investigation usage must distinguish missing evidence from a reported zero."""

    def setUp(self):
        super().setUp()
        self.runner = self.make_runner(fixture_client(), SimpleNamespace(engine=SimpleNamespace()))

    def investigate(self, *responses):
        # Analyze and Implement usage must stay outside the investigation totals.
        replies = [*responses, reply('{"summary":"later"}', prompt_tokens=70), reply(prompt_tokens=90)]
        with patch.object(self.runner, "_get_or_refresh_digest", return_value={}), \
                patch.object(_DIRECT_OPENER, "open", side_effect=replies) as send:
            self.runner.run_one_workflow_round(threading.Event())
        self.assertEqual(send.call_count, len(replies))
        for call in send.call_args_list:
            self.assertNotIn(b"cached_input_tokens", call.args[0].data)
        metrics = self.metrics()
        report = self.root / "nested_workflows/a/round_001/investigate/investigation_report.json"
        return json.loads(report.read_text()), metrics

    def test_source_investigation_sums_steps_and_billed_retries_once(self):
        (self.root / "module.py").write_text("x = 1")
        report, metrics = self.investigate(
            reply("", "length", prompt_tokens=5, completion_tokens=1, prompt_cache_hit_tokens=2),
            reply('{"action":"tool","tool":"read_file_range","args":{"path":"module.py"}}',
                  prompt_tokens=10, completion_tokens=3, prompt_tokens_details={"cached_tokens": 6}),
            reply('{"action":"insufficient_evidence"}', prompt_tokens=20, completion_tokens=4),
        )
        self.assertEqual(report["tool_metrics"]["source_calls"], 1)
        self.assertEqual(report["steps_used"], 2)
        self.assertEqual(metrics["llm"]["input_tokens"], 195)
        stage = metrics["llm_stage:investigate"]
        self.assertEqual((stage["cache_reported"], stage["cache_eligible_tokens"]), (2, 15))
        for key, value in {"input_tokens": 35, "output_tokens": 8, "cache_eligible_tokens": 15, "cached_input_tokens": 8}.items():
            self.assertEqual(report["usage"][key], value)
            self.assertEqual(stage[key], value)
            self.assertEqual(metrics["investigations"].get(key), value)

    def test_missing_usage_stays_unknown_in_report_and_unobserved_on_board(self):
        report, metrics = self.investigate(reply('{"action":"insufficient_evidence"}'))
        for key in ("input_tokens", "output_tokens", "cache_eligible_tokens", "cached_input_tokens"):
            self.assertIsNone(report["usage"][key])
            self.assertNotIn(key, metrics["investigations"])

    def test_reported_cache_miss_is_zero_even_if_output_is_unreported(self):
        report, metrics = self.investigate(
            reply('{"action":"insufficient_evidence"}', prompt_tokens=20, prompt_cache_hit_tokens=0),
        )
        self.assertEqual(report["usage"]["cached_input_tokens"], 0)
        self.assertIsNone(report["usage"]["output_tokens"])
        self.assertEqual(metrics["investigations"]["cached_input_tokens"], 0)
        self.assertNotIn("output_tokens", metrics["investigations"])

    def test_external_cli_without_usage_does_not_report_zeros(self):
        external = ExternalCLIInvestigator("unit-fixture")
        with patch.object(external, "is_available", return_value=False):
            report = external.investigate(
                round_num=1, toolbox=None, task_notes=None, context={},
                budget=InvestigationBudget(), out_dir=self.root,
            )
        for key in ("input_tokens", "output_tokens", "cache_eligible_tokens", "cached_input_tokens"):
            self.assertIsNone(report["usage"][key])


class ShutdownAccountingTests(unittest.TestCase):
    """The terminal board must include the last wire reply and the owning round."""

    def setUp(self):
        self.root = temp_dir(self)
        self.llm = fixture_client()
        self.skills = Mock()
        self.skills.build_role_context.return_value = ("", [], [])

    def stop_during_call(self, finish_reason, retire=False):
        entered, release = threading.Event(), threading.Event()
        workers = []

        def wire(*args, **kwargs):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("controller never drained the worker")
            return reply('{"action":"insufficient_evidence"}', finish_reason,
                         prompt_tokens=16, prompt_cache_hit_tokens=12, completion_tokens=5)

        def start(team):
            worker = team._spawn_worker(dict(agent_id="a", role="schedule", mission="test"), False)
            workers.append(worker)
            self.assertTrue(entered.wait(3))
            if retire:
                team.MIN_SPECIALISTS = 0
                self.assertTrue(team.remove_agent_online("a", force=True)["ok"])
            team.board.request_manual_stop("deadline")

        root = self.root
        engine = SimpleNamespace(engine_dir=root, engine_kind="sglang", model_introspection={},
            accelerator_profile={}, profiler_report={}, slo_contract={}, accepted_runtime_launch={},
            accepted_runtime_capabilities={}, baseline_startup_sec=0, weight_resident_only=False,
            gpu_name="cpu", topology_summary="1x cpu", total_accelerators=1, request_stop=Mock(),
            reference_pack="", reference_pack_sha256="", stop_server=Mock(side_effect=release.set))
        init = dict(commit="base", baseline_ms=100, baseline_tok_s=1000,
                    launch={}, roofline={"sol_max_output_tok_s":10000}, hotspots=[])
        args = run._build_parser().parse_args(["start", "--model", str(root), "--disable-workflow-evolution"])
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch.multiple(run, signal=Mock(), enable_child_subreaper=Mock(),
            reap_zombie_children=Mock(), _update_latest_symlink=Mock(), load_dotenv_if_present=Mock(),
            ResidentSGLangEngine=Mock(return_value=engine), OpenAICompatibleLLMClient=Mock(return_value=self.llm),
            initialize_with_recovery=Mock(return_value=init), RoleSkillsAndKnowledgeBase=Mock(return_value=self.skills),
            CentralGPUScheduler=Mock(return_value=Mock(engine=engine))))
        stack.enter_context(patch.object(run, "open", lambda *_: (root / "lock").open("a+"), create=True))
        stack.enter_context(patch.object(AgentTeamManager, "start_initial_team", start))
        stack.enter_context(patch.object(ParallelNestedWorkflowRunner, "_get_or_refresh_digest", return_value={}))
        sent = stack.enter_context(patch.object(_DIRECT_OPENER, "open", side_effect=wire))
        try:
            self.assertEqual(run._run_controller_foreground(args, root), 0)
            snapshot = json.loads((root / "shared_board.json").read_text())
        finally:
            release.set()
            for worker in workers:
                worker.stop()
                worker._thread.join(3)
        metrics = snapshot["micro_metrics"]
        for key in ("agent_rounds", "agent:a"):
            rounds = metrics[key]
            self.assertEqual((rounds.get("started"), rounds.get("ended"), rounds.get("interrupted")), (1, 1, 1))
        self.assertEqual(sent.call_count, 1)
        audit, = (root / "llm_calls").glob("*.json")
        self.assertEqual(json.loads(audit.read_text())["finish_reason"], finish_reason)
        for key in ("llm", "llm_stage:investigate", "llm_agent:a"):
            stats = metrics[key]
            self.assertEqual((stats["attempts"], stats["responses"], stats["input_tokens"]), (1, 1, 16))
            self.assertEqual(stats["cached_input_tokens"], 12)
            self.assertEqual(stats["succeeded" if finish_reason == "stop" else "interrupted"], 1)
        self.assertEqual(metrics["investigations"]["input_tokens"], 16)
        self.assertEqual(snapshot["deepseek_telemetry"]["reported_completion_tokens"], 5)
        for name in ("round_balance", "llm_balanced", "attempt_balance"):
            self.assertTrue(snapshot["micro_gate"]["checks"][name])

    def test_stop_after_first_truncated_response_does_not_send_retry(self):
        self.stop_during_call("length")

    def test_retired_worker_can_receive_a_final_response_after_removal(self):
        self.stop_during_call("stop", retire=True)

    def test_shutdown_while_waiting_for_transport_does_not_send(self):
        board = SharedOptimizationBoard(self.root, "model", "cpu", 1)
        team = AgentTeamManager(self.llm, Mock(), board, self.root, self.skills)
        self.llm.metrics_board = board
        # Stop while the logical request waits to acquire a wire slot.
        with patch.object(self.llm, "_llm_sem") as sem, \
                patch.object(_DIRECT_OPENER, "open", return_value=reply()) as send:
            sem.__enter__.side_effect = team.stop_all
            with self.assertRaises(concurrent.futures.CancelledError):
                self.llm.chat_json("role", "task")
        send.assert_not_called()
        board.finalize_shutdown()
        data = json.loads(board.board_file.read_text())
        counts = data["micro_metrics"]["llm"]
        self.assertEqual((counts["interrupted"], counts["logical_calls"], counts.get("attempts", 0)), (1, 1, 0))
        self.assertTrue(data["micro_gate"]["checks"]["attempt_balance"])
        self.assertTrue(data["micro_gate"]["checks"]["llm_balanced"])

    def test_no_new_specialist_after_shutdown(self):
        board = SharedOptimizationBoard(self.root, "model", "cpu", 1)
        team = AgentTeamManager(self.llm, Mock(), board, self.root, self.skills)
        team.stop_all()
        with patch("redrsi_serve.orchestration.team.DeepSeekAgentWorker.start") as start:
            self.assertFalse(team.spawn_agent_online({"role": "schedule"})["ok"])
        start.assert_not_called()

    def rejected_reply(self, protocol, body):
        llm = fixture_client(protocol=protocol)
        llm.audit_dir = self.root / "llm_calls"
        board = SharedOptimizationBoard(self.root, "model", "cpu", 1)
        with patch.object(_DIRECT_OPENER, "open", return_value=wire_response(body)) as send:
            with self.assertRaises(ProviderResponseError) as error:
                llm.chat_json_with_stats("system", "task", agent_id="a", board=board)
        send.assert_called_once()
        board.finalize_shutdown(llm.local_usage())
        snapshot = json.loads(board.board_file.read_text())
        metrics = snapshot["micro_metrics"]
        self.assertEqual(metrics["llm"], metrics["llm_agent:a"])
        self.assertEqual(snapshot["deepseek_telemetry"]["total_calls"], 1)
        record, = llm.audit_dir.glob("*.json")
        audit = json.loads(record.read_text())
        self.assertNotIn("untrusted", str(error.exception) + str(audit) + str(snapshot))
        self.assertFalse(audit["accepted_response"])
        self.assertEqual(audit["error"], "provider")
        for key in ("failed", "provider_errors", "responses", "attempts"):
            self.assertEqual(metrics["llm"][key], 1)
        return audit, metrics["llm"], snapshot["deepseek_telemetry"]

    def test_blocked_gemini_reply_preserves_billed_usage_without_candidate(self):
        audit, stats, live = self.rejected_reply("gemini", {
            "promptFeedback": {"blockReason": "untrusted"},
            "usageMetadata": {"promptTokenCount": 16, "cachedContentTokenCount": 4,
                              "thoughtsTokenCount": 3, "totalTokenCount": 19},
        })
        self.assertEqual(audit["usage"]["completion_tokens"], 3)
        self.assertEqual((stats["input_tokens"], stats["cached_input_tokens"], stats["reasoning_tokens"]), (16, 4, 3))
        self.assertEqual((live["reported_prompt_tokens"], live["reported_completion_tokens"]), (16, 3))

    def test_filtered_openai_reply_cannot_leak_untrusted_metadata(self):
        audit, stats, live = self.rejected_reply("openai", {
            "choices": [{"finish_reason": "content_filter", "message": {"content": "untrusted"}}],
            "usage": {"prompt_tokens": 16, "completion_tokens": 3, "untrusted": 42,
                      "prompt_tokens_details": {"cached_tokens": 0, "raw": "untrusted"}},
        })
        self.assertEqual(audit["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual((stats["input_tokens"], stats["output_tokens"], stats["cached_input_tokens"]), (16, 3, 0))
        self.assertEqual(live["per_agent_usage"]["a"]["completion_tokens"], 3)

    def test_invalid_envelope_without_usage_does_not_create_reported_zeros(self):
        audit, stats, live = self.rejected_reply("openai", {"error": {"message": "untrusted"}})
        self.assertEqual(audit["usage"], {})
        self.assertNotIn("input_tokens", stats)
        self.assertNotIn("output_tokens", stats)
        self.assertEqual(live["reported_usage_calls"], 0)

    def test_native_stop_without_visible_content_does_not_retry(self):
        self.rejected_reply("gemini", {"candidates": [{"finishReason": "STOP"}]})


class WorkflowBudgetTests(unittest.TestCase):
    """The workflow must leave room for a JSON answer after billed reasoning."""

    def run_call(self, protocol, stage, initial, required):
        client = OpenAICompatibleLLMClient("http://localhost", "fixture", "model", protocol=protocol)
        runner = SimpleNamespace(llm=client, board=Mock(), agent_id="a")
        sent = []

        def answer(request, timeout):
            data = json.loads(request.data)
            cap = data["max_tokens"] if protocol == "openai" else data["generationConfig"]["maxOutputTokens"]
            sent.append(cap)
            cut = cap < required
            text = "" if cut else '{"action":"abstain"}'
            thought, visible = (cap, 0) if cut else (required - 6, 6)
            if protocol == "openai":
                body = {"choices": [{"message": {"content": text}, "finish_reason": "length" if cut else "stop"}],
                        "usage": {"completion_tokens": thought + visible,
                                  "completion_tokens_details": {"reasoning_tokens": thought}}}
            else:
                body = {"candidates": [{"content": {"parts": [{"text": text}]},
                                        "finishReason": "MAX_TOKENS" if cut else "STOP"}],
                        "usageMetadata": {"thoughtsTokenCount": thought, "candidatesTokenCount": visible}}
            return wire_response(body)

        def call():
            if stage:
                return ParallelNestedWorkflowRunner._call_llm(runner, "s", "u", stage=stage, max_tokens=initial)
            return client.chat_json_with_stats("s", "u", max_tokens=initial)

        with patch.object(_DIRECT_OPENER, "open", side_effect=answer):
            if required > 32768:
                with self.assertRaises(WorkflowResponseError):
                    call()
            else:
                self.assertEqual(call()[0], {"action": "abstain"})
        self.assertEqual(client.last_call_metrics["output_tokens"], sum(min(cap, required) for cap in sent))
        return sent

    def test_reasoning_and_decision_fit_in_one_workflow_request_on_both_transports(self):
        for protocol in ("openai", "gemini"):
            for stage, initial, required in (("investigate", 2048, 3000), ("analyze", 3584, 5000),
                                             ("implement", 8192, 10000), ("fused", 8192, 10000)):
                with self.subTest(protocol=protocol, stage=stage):
                    self.assertEqual(len(self.run_call(protocol, stage, initial, required)), 1)

    def test_three_truncations_preserve_the_existing_total_limit_and_fail_closed(self):
        for stage, initial in (("investigate", 2048), ("analyze", 3584), ("fused", 8192)):
            caps = self.run_call("gemini", stage, initial, 40000)
            self.assertEqual((len(caps), sum(caps)), (3, 7 * initial))
            self.assertEqual(caps, sorted(caps))

    def test_explicit_limits_and_repair_retain_the_original_backoff(self):
        self.assertEqual(self.run_call("openai", None, 2048, 40000), [2048, 4096, 8192])
        self.assertEqual(self.run_call("gemini", "repair", 4096, 40000), [4096, 8192, 16384])
