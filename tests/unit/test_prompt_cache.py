"""Prompt caching: only a repeated start is marked, and the prompt text never changes."""
import json
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase, mock

import httpx

from backend.shared import prompt_cache
from backend.shared.api_client_manager import APIClientManager
from backend.shared.models import ModelConfig
from backend.shared.openai_codex_client import OpenAICodexClient
from backend.shared.prompt_cache import PromptCachePlanner, apply_openrouter_prompt_cache, prompt_cache_key
from backend.shared.subscription_providers.vllm import VLLM_PROFILE, VllmClient
from backend.shared.xai_grok_client import XAIGrokClient

START = "".join(f"instruction line {number} stays the same\n" for number in range(400))
MARK = {"cache_control": {"type": "ephemeral"}}
SCOPE = "aggregator_submitter_1\nsecret_prompt_words_2026"


def text_of(content) -> str:
    return content if isinstance(content, str) else "".join(block["text"] for block in content)


class PlannerTests(TestCase):
    def setUp(self) -> None:
        self.now = 0.0
        self.planner = PromptCachePlanner(300, clock=lambda: self.now)

    def plan(self, text, namespace="model", **kwargs):
        self.now += 20
        return self.planner.plan(namespace, text, **kwargs)

    def test_first_call_is_unmarked_and_a_repeated_start_is_then_stored_and_read(self) -> None:
        self.assertIsNone(self.plan(START + "a" * 3000))
        stored = self.plan(START + "b" * 3000)
        read = self.plan(START + "c" * 3000)
        self.assertEqual(stored, read)
        self.assertLessEqual(stored.marked[-1], len(START))
        self.assertGreater(stored.marked[-1], len(START) - 2 * 2048)

    def test_blocks_rebuild_the_exact_text_and_mark_only_the_start(self) -> None:
        self.plan(START + "a" * 3000)
        text = START + "\u03b1 \U0001f600 \ud800 tail " * 400
        blocks = self.plan(text).blocks(text, MARK)
        self.assertEqual(text_of(blocks), text)
        self.assertIn("cache_control", blocks[0])
        self.assertNotIn("cache_control", blocks[-1])

    def test_a_growing_start_reads_the_old_part_and_stores_the_new_one(self) -> None:
        longer = START + START.replace("instruction", "accepted idea")
        self.plan(START + "a" * 3000)
        first = self.plan(START + "b" * 3000)
        self.assertEqual(self.plan(longer + "c" * 3000), first)
        grown = self.plan(longer + "d" * 3000)
        self.assertEqual(grown.cuts[:1], first.cuts)
        self.assertEqual(grown.marked, (first.marked[0], grown.cuts[-1]))
        # The next call reads the longer start through the same cuts.
        read = self.plan(longer + "e" * 3000)
        self.assertEqual((read.cuts, read.marked), (grown.cuts, grown.marked[-1:]))

    def test_starts_that_never_repeat_expire_or_belong_elsewhere_are_not_marked(self) -> None:
        self.assertIsNone(self.plan("x\n" + START))
        self.assertIsNone(self.plan("y\n" + START))
        self.assertIsNone(self.plan("y\n" + START, namespace="other model"))
        self.now += 300
        self.assertIsNone(self.plan("y\n" + START))
        self.assertIsNone(self.plan("short"))
        self.assertIsNone(self.plan("short"))

    def test_follow_up_turn_reads_but_never_stores(self) -> None:
        self.plan(START)
        self.assertIsNone(self.plan(START, store=False))
        stored = self.plan(START)
        self.assertEqual(self.plan(START, store=False), stored)

    def test_a_burst_of_parallel_calls_stores_a_start_once(self) -> None:
        self.plan(START)
        burst = [self.planner.plan("model", START + tail * 3000) for tail in "abcdef"]
        self.assertIsNotNone(burst[0])
        self.assertEqual(burst[1:], [None] * 5)
        self.assertEqual(self.plan(START + "g" * 3000), burst[0])

    def test_no_block_is_blank(self) -> None:
        for padding in range(2040, 2056):
            text = START + "z" * padding + "\n" * 5000
            self.plan(text)
            plan = self.plan(text)
            self.assertTrue(all(block["text"].strip() for block in plan.blocks(text, MARK)))

    def test_block_count_and_memory_stay_bounded(self) -> None:
        text = START
        for number in range(80):
            text += f"accepted idea {number}\n" * 150
            for tail in "ab":
                plan = self.plan(text + tail * 3000)
                self.assertLessEqual(len(plan.cuts) if plan else 0, prompt_cache._MAX_BLOCKS)
                self.assertLessEqual(len(plan.marked) if plan else 0, 2)
        with mock.patch.object(prompt_cache, "_MAX_REMEMBERED_STARTS", 50):
            self.plan(text)
            self.assertLessEqual(len(self.planner._seen), 50)


class OpenRouterTests(TestCase):
    def setUp(self) -> None:
        for name, lifetime in (("_five_minute_planner", 300), ("_openai_planner", 1800)):
            patcher = mock.patch.object(prompt_cache, name, PromptCachePlanner(lifetime))
            patcher.start()
            self.addCleanup(patcher.stop)

    def send(self, model, tail="a", *, messages=None, host=None, scope=SCOPE, **extra):
        messages = messages or [{"role": "user", "content": START + tail * 3000}]
        payload = {"model": model, "messages": messages, **extra}
        before = json.dumps(messages)
        apply_openrouter_prompt_cache(payload, cache_scope=scope, pinned_host=host)
        self.assertEqual(json.dumps(messages), before)
        self.assertEqual([text_of(m["content"]) for m in payload["messages"]], [text_of(m["content"]) for m in messages])
        return payload

    def test_automatic_models_get_only_the_routing_key(self) -> None:
        for model in ("deepseek/deepseek-v3.2", "openai/gpt-5.5", "openai/gpt-oss-120b", "x-ai/grok-4.3"):
            for _ in range(3):
                payload = self.send(model)
            self.assertIsInstance(payload["messages"][0]["content"], str)
            self.assertEqual(set(payload), {"model", "messages", "session_id"})
            self.assertNotIn("secret", payload["session_id"])

    def test_pinned_host_and_missing_scope_send_no_key(self) -> None:
        self.assertNotIn("session_id", self.send("x/y", host="Anthropic"))
        self.assertNotIn("session_id", self.send("x/y", scope=None))

    def test_claude_and_qwen_mark_a_repeated_start(self) -> None:
        for model in ("anthropic/claude-opus-5.5", "~anthropic/claude-opus-latest", "qwen/qwen3-max"):
            self.assertIsInstance(self.send(model)["messages"][0]["content"], str)
            blocks = self.send(model, "b")["messages"][0]["content"]
            self.assertEqual(blocks[0]["cache_control"], {"type": "ephemeral"})
            self.assertNotIn("cache_control", blocks[-1])

    def test_new_openai_models_never_store_the_changing_end(self) -> None:
        for model in ("openai/gpt-5.6", "openai/gpt-6", "openai/gpt-6.2-sol-pro", "~openai/gpt-sol-latest"):
            first = self.send(model)
            self.assertEqual(first["prompt_cache_options"], {"mode": "explicit"})
            blocks = self.send(model, "b")["messages"][0]["content"]
            self.assertEqual(blocks[0]["prompt_cache_breakpoint"], {"mode": "explicit"})
            self.assertNotIn("cache_control", blocks[0])

    def test_only_a_running_tool_loop_stores_its_end(self) -> None:
        tools = [{"type": "function"}]
        loop = [
            {"role": "user", "content": START},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
            {"role": "tool", "tool_call_id": "1", "content": "seven"},
        ]
        claude = "anthropic/claude-opus-5.5"
        self.send(claude, tools=tools)
        first = self.send(claude, "b", tools=tools)
        self.assertNotIn("cache_control", first)
        self.assertIsInstance(first["messages"][0]["content"], list)
        self.assertEqual(self.send(claude, messages=loop, tools=tools)["cache_control"], {"type": "ephemeral"})
        self.assertNotIn("cache_control", self.send(claude, messages=loop))
        self.assertNotIn("prompt_cache_options", self.send("openai/gpt-6", messages=loop, tools=tools))

    def test_a_different_system_prompt_or_effort_shares_nothing(self) -> None:
        model = "anthropic/claude-opus-5.5"
        user = {"role": "user", "content": START}
        self.send(model, messages=[{"role": "system", "content": "one"}, user])
        other = self.send(model, messages=[{"role": "system", "content": "two"}, user])
        effort = self.send(model, messages=[{"role": "system", "content": "one"}, user], reasoning={"effort": "low"})
        same = self.send(model, messages=[{"role": "system", "content": "one"}, user])
        self.assertIsInstance(other["messages"][1]["content"], str)
        self.assertIsInstance(effort["messages"][1]["content"], str)
        self.assertIsInstance(same["messages"][1]["content"], list)


class RoutingKeyTests(IsolatedAsyncioTestCase):
    async def test_xai_sends_a_stable_hashed_conversation_header(self) -> None:
        client = XAIGrokClient()
        self.addAsyncCleanup(client.close)
        post = mock.AsyncMock(return_value=httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}))
        with mock.patch.object(client, "get_valid_tokens", mock.AsyncMock(return_value={"access_token": "t"})), \
                mock.patch.object(client, "_post_with_retry", post):
            for scope in (SCOPE, SCOPE, None):
                await client.generate_completion(
                    model="grok-4.3", messages=[{"role": "user", "content": "hi"}], cache_scope=scope,
                )
        first, second, bare = (call.kwargs["headers"] for call in post.await_args_list)
        self.assertRegex(first["x-grok-conv-id"], r"^moto-[0-9a-f]{32}$")
        self.assertEqual(first, second)
        self.assertNotIn("x-grok-conv-id", bare)

    async def test_codex_sends_the_key_in_body_and_header_on_both_transports_and_reports_cached_tokens(self) -> None:
        client = OpenAICodexClient()
        self.addAsyncCleanup(client.close)
        reply = ({"status": "completed", "output_text": "ok", "usage": {
            "input_tokens": 9, "output_tokens": 1, "input_tokens_details": {"cached_tokens": 8},
        }}, 200, "")
        stream = mock.AsyncMock(return_value=reply)
        with mock.patch.object(client, "get_valid_tokens", mock.AsyncMock(return_value={"access_token": "t"})), \
                mock.patch.object(client, "_stream_completion_with_retry", stream), \
                mock.patch.object(client, "_extract_output", return_value=("ok", [])):
            result = await client.generate_completion(
                model="gpt-5.5", messages=[{"role": "user", "content": "hi"}], cache_scope=SCOPE,
            )
            await client.generate_completion(model="gpt-5.5", messages=[{"role": "user", "content": "hi"}])
        sent, bare = (call.kwargs for call in stream.await_args_list)
        self.assertRegex(sent["payload"]["prompt_cache_key"], r"^moto-[0-9a-f]{32}$")
        self.assertEqual(sent["headers"]["session-id"], sent["payload"]["prompt_cache_key"])
        self.assertEqual(client._websocket_headers(sent["headers"])["session-id"], sent["headers"]["session-id"])
        self.assertNotIn("prompt_cache_key", bare["payload"])
        self.assertNotIn("session-id", bare["headers"])
        self.assertEqual(result["usage"]["prompt_tokens_details"], {"cached_tokens": 8})

    async def test_router_passes_the_role_run_scope_to_codex_xai_and_openrouter(self) -> None:
        manager = APIClientManager()
        manager._openrouter_client = SimpleNamespace(generate_completion=None)
        routes = {
            "openai_codex_oauth": "backend.shared.api_client_manager.openai_codex_client",
            "xai_grok_oauth": "backend.shared.api_client_manager.xai_grok_client",
            "openrouter": None,
        }
        for provider, target in routes.items():
            generate = mock.AsyncMock(return_value={"choices": [{"message": {"content": "ok"}}], "usage": {}})
            manager.configure_role("aggregator_submitter_1", ModelConfig(
                provider=provider, model_id="vendor/model", context_window=100_000, max_output_tokens=4_000,
            ))
            owner = manager._openrouter_client if target is None else mock.patch(target).start()
            self.addCleanup(mock.patch.stopall)
            owner.generate_completion = generate
            with self.subTest(provider=provider), mock.patch.object(
                APIClientManager, "_assistant_run_id_for_workflow", mock.AsyncMock(return_value="run-1"),
            ):
                await manager.generate_completion(
                    task_id="agg_sub1_001", role_id="aggregator_submitter_1", model="vendor/model",
                    messages=[{"role": "user", "content": "hello"}],
                )
                self.assertEqual(generate.await_args.kwargs["cache_scope"], "aggregator_submitter_1\nrun-1")

    async def test_vllm_keeps_a_role_on_its_server_unless_another_is_less_busy(self) -> None:
        client = VllmClient(VLLM_PROFILE)
        self.addAsyncCleanup(client.close)
        servers = ("http://a/v1", "http://b/v1")
        kept = client._pick_server("m", servers, "role-1")
        self.assertEqual({client._pick_server("m", servers, "role-1") for _ in range(4)}, {kept})
        self.assertNotEqual(client._pick_server("m", servers, "role-2"), kept)
        client._in_flight[kept] = 1
        self.assertNotEqual(client._pick_server("m", servers, "role-1"), kept)
        client._in_flight.clear()
        self.assertEqual({client._pick_server("m", servers) for _ in range(2)}, set(servers))

    def test_key_is_a_one_way_digest(self) -> None:
        self.assertNotEqual(prompt_cache_key("a", SCOPE), prompt_cache_key("b", SCOPE))
        self.assertNotIn("secret", prompt_cache_key("a", SCOPE))
