"""OpenAI-compatible endpoints: setup validation, request shaping, routing, and routes.

Every case drives the real client, routes, and APIClientManager against a mocked
endpoint; no real network, keyring, or data root is used.
"""
import json
import tempfile
from typing import Callable, Dict, List
from unittest import IsolatedAsyncioTestCase, TestCase, mock

from fastapi import HTTPException
import httpx

from backend.api.routes import cloud_access as cloud_access_route
from backend.api.routes import connectivity as connectivity_route
from backend.api.routes import features as features_route
from backend.shared.api_client_manager import APIClientManager
from backend.shared.config import system_config
from backend.shared.models import ModelConfig
from backend.shared.provider_route_identity import ROUTE_KIND_LABELS
from backend.shared.reasoning_effort_ladder import next_lower_effort, sent_reasoning_effort
from backend.shared.runtime_settings import get_openai_compatible_runtime_settings
from backend.shared.subscription_providers.errors import SubscriptionAuthError
from backend.shared.subscription_providers.metadata import (
    MAX_EFFORT_PROVIDER_IDS,
    split_local_fallback,
    temperature_unsupported_reason,
)
from backend.shared.subscription_providers.openai_compatible import (
    OPENAI_COMPATIBLE_PROFILE,
    OpenAICompatibleClient,
    _secret_name,
    normalize_endpoint_url,
    normalize_endpoints,
    split_route_model,
)
from backend.shared.subscription_providers.registry import get_api_key_subscription_client

_MODULE = "backend.shared.subscription_providers.openai_compatible"
KEY_A = "endpoint-a-secret-0123456789"
KEY_B = "endpoint-b-secret-9876543210"


def sse(text: str = "OK") -> bytes:
    chunks = [
        {"id": "c1", "choices": [{"index": 0, "delta": {"role": "assistant"}}]},
        {"choices": [{"index": 0, "delta": {"content": text}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}},
    ]
    return ("".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n").encode("utf-8")


def model(model_id: str, **overrides) -> dict:
    return {"model_id": model_id, "context_length": 32000, "max_output_tokens": 4000, **overrides}


ENDPOINTS = [
    {
        "label": "Alpha Cloud",
        "base_url": "https://alpha.example.com/v1/",
        "models": [
            model("alpha-think", reasoning_style="reasoning_effort", reasoning_efforts=["low", "medium", "high"]),
            model("alpha-plain", supports_temperature=False, supports_tools=False,
                  input_price_per_million=1.5, output_price_per_million=6),
        ],
    },
    {
        "endpoint_id": "beta",
        "label": "Beta",
        "base_url": "http://beta.lan:9000/v1",
        "output_limit_field": "max_completion_tokens",
        "models": [model("beta-r", reasoning_style="reasoning_object", reasoning_efforts=["low", "xhigh", "max"])],
    },
]


class FakeEndpoints:
    def __init__(self) -> None:
        self.requests: List[httpx.Request] = []
        self.chat_handler: Callable[[httpx.Request], httpx.Response] | None = None
        self.catalog: dict = {"data": [
            {"id": "big-model", "max_model_len": 131072},
            {"id": "plain-model"},
            {"id": "embed-model", "type": "embedding"},
        ]}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith("/models"):
            if request.headers.get("Authorization") == "Bearer wrong":
                return httpx.Response(401, json={"error": {"message": "bad key"}})
            return httpx.Response(200, json=self.catalog)
        if self.chat_handler is not None:
            return self.chat_handler(request)
        return httpx.Response(200, content=sse())

    def chat_bodies(self) -> List[dict]:
        return [json.loads(r.content) for r in self.requests if r.url.path.endswith("/chat/completions")]


class Harness(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._data_dir = tempfile.TemporaryDirectory()
        self.stored: Dict[str, str] = {}
        self._patches = [
            mock.patch.object(system_config, "data_dir", self._data_dir.name),
            mock.patch.object(system_config, "generic_mode", False),
            mock.patch.object(system_config, "backend_port", 8000),
            mock.patch(f"{_MODULE}.load_subscription_api_key", side_effect=self.stored.get),
            mock.patch(f"{_MODULE}.store_subscription_api_key", side_effect=self.stored.__setitem__),
            mock.patch(f"{_MODULE}.clear_subscription_api_key", side_effect=lambda n: self.stored.pop(n, None)),
        ]
        for patcher in self._patches:
            patcher.start()
        self.server = FakeEndpoints()
        self.client = OpenAICompatibleClient(OPENAI_COMPATIBLE_PROFILE)
        self.client.client = httpx.AsyncClient(transport=httpx.MockTransport(self.server))
        registry = mock.patch.dict(
            "backend.shared.subscription_providers.registry._CLIENTS", {"openai_compatible": self.client}
        )
        registry.start()
        self._patches.append(registry)
        # The profile and temperature resolver look the model up on the registered client.
        self._patches.append(mock.patch(
            "backend.shared.subscription_providers.registry.openai_compatible_client", self.client))
        self._patches[-1].start()

    def tearDown(self) -> None:
        OPENAI_COMPATIBLE_PROFILE.client = get_api_key_subscription_client("openai_compatible")
        for patcher in reversed(self._patches):
            patcher.stop()
        OPENAI_COMPATIBLE_PROFILE.client = get_api_key_subscription_client("openai_compatible")
        self._data_dir.cleanup()

    async def configure(self):
        return await self.client.configure(ENDPOINTS, keys={"alpha-cloud": KEY_A, "beta": KEY_B})

    async def complete(self, routed: str, **kwargs):
        return await self.client.generate_completion(
            model=routed, messages=[{"role": "user", "content": "hi"}], **kwargs
        )


class ValidationTests(TestCase):
    def test_urls_are_normalized_and_unsafe_ones_rejected(self) -> None:
        with mock.patch.object(system_config, "backend_port", 8000):
            self.assertEqual(normalize_endpoint_url("api.example.com/v1/"), "https://api.example.com/v1")
            self.assertEqual(normalize_endpoint_url("http://Host:9/v1/chat/completions"), "http://host:9/v1")
            for bad in ("", "ftp://x", "https://u:p@x/v1", "https://x/v1?key=1", "http://127.0.0.1:8000/v1"):
                with self.subTest(url=bad), self.assertRaises(ValueError):
                    normalize_endpoint_url(bad)

    def test_limits_are_required_and_never_guessed(self) -> None:
        for raw in (
            {"model_id": "m", "max_output_tokens": 10},
            {"model_id": "m", "context_length": 100},
            {"model_id": "m", "context_length": 100, "max_output_tokens": 100},
            {"model_id": "m", "context_length": 100, "max_output_tokens": 10, "reasoning_style": "magic"},
            {"model_id": "m", "context_length": 100, "max_output_tokens": 10, "input_price_per_million": -1},
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                normalize_endpoints([{"label": "x", "base_url": "https://x/v1", "models": [raw]}])

    def test_ids_are_slugged_unique_and_route_ids_split(self) -> None:
        endpoints = normalize_endpoints(ENDPOINTS)
        self.assertEqual([e.endpoint_id for e in endpoints], ["alpha-cloud", "beta"])
        with self.assertRaises(ValueError):
            normalize_endpoints([ENDPOINTS[1], ENDPOINTS[1]])
        self.assertEqual(split_route_model("beta::org/model::v2"), ("beta", "org/model::v2"))
        with self.assertRaises(ValueError):
            split_route_model("no-endpoint")
        self.assertEqual(split_local_fallback("openai_compatible::beta::beta-r"), ("openai_compatible", "beta::beta-r"))

    def test_keyring_names_fit_the_secret_store_pattern(self) -> None:
        from backend.shared.secret_store import _subscription_secret_name

        self.assertEqual(_subscription_secret_name(_secret_name("alpha-cloud")), "openai_compatible_alpha_cloud_api_key")
        self.assertEqual(_subscription_secret_name(_secret_name("a" * 40)), f"openai_compatible_{'a' * 40}_api_key")

    def test_metadata_and_route_labels(self) -> None:
        self.assertIn("openai_compatible", MAX_EFFORT_PROVIDER_IDS)
        self.assertEqual(ROUTE_KIND_LABELS["openai_compatible_fallback"], "OpenAI-Compatible fallback")


class ClientTests(Harness):
    async def test_configure_saves_settings_and_keys_but_never_keys_in_settings(self) -> None:
        await self.configure()
        saved = json.dumps(get_openai_compatible_runtime_settings())
        self.assertIn("alpha.example.com", saved)
        self.assertNotIn(KEY_A, saved)
        self.assertEqual(self.stored[_secret_name("alpha-cloud")], KEY_A)
        status = await self.client.status()
        self.assertTrue(status["configured"])
        self.assertTrue(all(e["has_api_key"] for e in status["endpoints"]))
        self.assertNotIn(KEY_A, json.dumps(status))
        # Removing an endpoint removes its key.
        await self.client.configure(ENDPOINTS[1:])
        self.assertNotIn(_secret_name("alpha-cloud"), self.stored)

    async def test_model_records_carry_limits_reasoning_and_prices(self) -> None:
        await self.configure()
        records = {r["id"]: r for r in await self.client.list_models()}
        think = records["alpha-cloud::alpha-think"]
        self.assertEqual((think["context_length"], think["max_output_tokens"]), (32000, 4000))
        self.assertEqual(think["provider_metadata"]["reasoning_efforts"], ["low", "medium", "high"])
        plain = records["alpha-cloud::alpha-plain"]
        self.assertFalse(plain["provider_metadata"]["supports_temperature"])
        self.assertEqual(self.client.price_per_million("alpha-cloud::alpha-plain"), (1.5, 6.0))
        self.assertIsNone(self.client.price_per_million("alpha-cloud::alpha-think"))

    async def test_each_endpoint_gets_its_own_url_key_and_bare_model(self) -> None:
        await self.configure()
        await self.complete("alpha-cloud::alpha-think", max_tokens=100)
        await self.complete("beta::beta-r", max_tokens=100)
        first, second = [r for r in self.server.requests if r.url.path.endswith("/chat/completions")]
        self.assertEqual(str(first.url), "https://alpha.example.com/v1/chat/completions")
        self.assertEqual(first.headers["Authorization"], f"Bearer {KEY_A}")
        self.assertEqual(str(second.url), "http://beta.lan:9000/v1/chat/completions")
        self.assertEqual(second.headers["Authorization"], f"Bearer {KEY_B}")
        alpha, beta = self.server.chat_bodies()
        self.assertEqual(alpha["model"], "alpha-think")
        self.assertEqual(alpha["max_tokens"], 100)
        self.assertEqual(beta["model"], "beta-r")
        self.assertEqual(beta["max_completion_tokens"], 100)
        self.assertNotIn("max_tokens", beta)
        self.assertEqual(alpha["stream_options"], {"include_usage": True})

    async def test_reasoning_styles_auto_is_highest_and_choices_are_never_raised(self) -> None:
        await self.configure()
        await self.complete("alpha-cloud::alpha-think", reasoning_effort="auto")
        await self.complete("beta::beta-r", reasoning_effort="auto")
        await self.complete("beta::beta-r", reasoning_effort="high")
        await self.complete("alpha-cloud::alpha-plain", reasoning_effort="high")
        bodies = self.server.chat_bodies()
        self.assertEqual(bodies[0]["reasoning_effort"], "high")
        self.assertEqual(bodies[1]["reasoning"], {"effort": "max"})
        self.assertEqual(bodies[2]["reasoning"], {"effort": "low"})  # high is not offered: next lower
        self.assertNotIn("reasoning_effort", bodies[3])
        self.assertNotIn("reasoning", bodies[3])
        self.assertIsNone(OPENAI_COMPATIBLE_PROFILE.normalize_reasoning_effort("none", model="beta::beta-r"))

    async def test_auto_effort_step_down_walks_the_models_levels(self) -> None:
        await self.configure()
        self.assertEqual(await sent_reasoning_effort("openai_compatible", "beta::beta-r", "auto"), "max")
        lower = await next_lower_effort("openai_compatible", "beta::beta-r", "auto")
        self.assertEqual(lower, ("max", "xhigh", "xhigh"))
        self.assertIsNone(await next_lower_effort("openai_compatible", "alpha-cloud::alpha-plain", "auto"))

    async def test_temperature_and_tools_follow_the_model_flags(self) -> None:
        await self.configure()
        tools = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}]
        await self.complete("alpha-cloud::alpha-plain", temperature=0.4, tools=tools)
        await self.complete("alpha-cloud::alpha-think", temperature=0.4, tools=tools)
        plain, think = self.server.chat_bodies()
        self.assertNotIn("temperature", plain)
        self.assertNotIn("tools", plain)
        self.assertEqual(think["temperature"], 0.4)
        self.assertIn("tools", think)
        self.assertIsNotNone(temperature_unsupported_reason("openai_compatible", "alpha-cloud::alpha-plain"))
        self.assertIsNone(temperature_unsupported_reason("openai_compatible", "alpha-cloud::alpha-think"))

    async def test_a_refused_stream_usage_option_is_dropped_and_remembered(self) -> None:
        await self.configure()

        def handler(request: httpx.Request) -> httpx.Response:
            if "stream_options" in json.loads(request.content):
                return httpx.Response(400, json={"error": {"message": "Unrecognized field stream_options"}})
            return httpx.Response(200, content=sse("fine"))

        self.server.chat_handler = handler
        result = await self.complete("alpha-cloud::alpha-think")
        self.assertEqual(result["choices"][0]["message"]["content"], "fine")
        await self.complete("alpha-cloud::alpha-think")
        bodies = self.server.chat_bodies()
        self.assertEqual(["stream_options" in body for body in bodies], [True, False, False])

    async def test_an_unknown_model_or_bad_key_fails_clearly(self) -> None:
        await self.configure()
        with self.assertRaises(Exception) as ctx:
            await self.complete("alpha-cloud::missing")
        self.assertIn("Manual OpenAI-Compatible Endpoint Setup", str(ctx.exception))
        self.server.chat_handler = lambda request: httpx.Response(401, json={"error": {"message": "nope"}})
        with self.assertRaises(SubscriptionAuthError):
            await self.complete("alpha-cloud::alpha-think")

    async def test_catalog_reports_published_limits_only(self) -> None:
        catalog = {item["model_id"]: item for item in await self.client.fetch_catalog("https://x.example/v1", "k")}
        self.assertEqual(catalog["big-model"]["context_length"], 131072)
        self.assertNotIn("max_output_tokens", catalog["big-model"])
        self.assertNotIn("context_length", catalog["plain-model"])
        self.assertEqual(catalog["embed-model"]["kind"], "embedding")
        with self.assertRaises(SubscriptionAuthError):
            await self.client.fetch_catalog("https://x.example/v1", "wrong")


class RoutingTests(Harness):
    def manager(self, provider: str, model_id: str, fallback: str | None = None) -> APIClientManager:
        manager = APIClientManager()
        manager.configure_role("agg_sub1", ModelConfig(
            provider=provider,
            model_id=model_id,
            openrouter_model_id=model_id if provider == "openrouter" else None,
            lm_studio_fallback_id=fallback,
            context_window=32000,
            max_output_tokens=4000,
        ))
        return manager

    async def generate(self, manager: APIClientManager, model_id: str):
        return await manager._generate_completion_once(
            task_id="agg_sub1_001", role_id="agg_sub1", model=model_id,
            messages=[{"role": "user", "content": "hello"}],
        )

    async def test_a_role_on_an_endpoint_model_completes_through_the_router(self) -> None:
        await self.configure()
        manager = self.manager("openai_compatible", "beta::beta-r")
        result = await self.generate(manager, "beta::beta-r")
        self.assertEqual(result["choices"][0]["message"]["content"], "OK")
        self.assertEqual(self.server.chat_bodies()[0]["model"], "beta-r")

    async def test_a_tagged_fallback_routes_to_the_endpoint_not_lm_studio(self) -> None:
        await self.configure()
        manager = APIClientManager()
        manager.configure_role("agg_sub1", ModelConfig(
            provider="sakana_fugu",
            model_id="cloud-model",
            lm_studio_fallback_id="openai_compatible::beta::beta-r",
            context_window=32000,
            max_output_tokens=4000,
        ))
        manager._role_fallback_state["agg_sub1"] = "lm_studio"
        with mock.patch(
            "backend.shared.api_client_manager.lm_studio_client.generate_completion",
            new=mock.AsyncMock(side_effect=AssertionError("LM Studio must not serve this fallback")),
        ):
            result = await self.generate(manager, "cloud-model")
        metadata = result[APIClientManager.CALL_METADATA_KEY]
        self.assertEqual(
            (metadata["effective_provider"], metadata["effective_model"]), ("openai_compatible", "beta::beta-r")
        )
        self.assertEqual(self.server.chat_bodies()[0]["model"], "beta-r")

    async def test_hosted_mode_normalizes_the_role_to_openrouter(self) -> None:
        with mock.patch.object(system_config, "generic_mode", True):
            manager = self.manager("openai_compatible", "beta::beta-r")
            self.assertEqual(manager._role_model_configs["agg_sub1"].provider, "openrouter")


class RouteTests(Harness):
    async def test_routes_save_list_and_clear_without_returning_keys(self) -> None:
        request = cloud_access_route.OpenAICompatibleConfigRequest(
            endpoints=ENDPOINTS, keys={"alpha-cloud": KEY_A}
        )
        with mock.patch.object(cloud_access_route, "openai_compatible_client", self.client):
            saved = await cloud_access_route.set_openai_compatible_config(request)
            self.assertNotIn(KEY_A, json.dumps(saved))
            self.assertEqual(len(saved["models"]), 3)
            status = await cloud_access_route.get_openai_compatible_status()
            self.assertTrue(status["status"]["configured"])
            models = await cloud_access_route.get_openai_compatible_models()
            self.assertIn("beta::beta-r", [m["id"] for m in models["models"]])
            catalog = await cloud_access_route.get_openai_compatible_catalog(
                cloud_access_route.OpenAICompatibleCatalogRequest(
                    base_url="https://alpha.example.com/v1", endpoint_id="alpha-cloud"
                )
            )
            self.assertEqual(len(catalog["models"]), 3)
            catalog_request = [r for r in self.server.requests if r.url.path.endswith("/models")][-1]
            self.assertEqual(catalog_request.headers["Authorization"], f"Bearer {KEY_A}")
            with self.assertRaises(HTTPException) as bad:
                await cloud_access_route.set_openai_compatible_config(
                    cloud_access_route.OpenAICompatibleConfigRequest(endpoints=[{"label": "x", "base_url": ""}])
                )
            self.assertEqual(bad.exception.status_code, 400)
            await cloud_access_route.clear_openai_compatible_config()
            self.assertFalse((await cloud_access_route.get_openai_compatible_status())["status"]["configured"])
        self.assertEqual(self.stored, {})

    async def test_connectivity_and_features_report_the_provider(self) -> None:
        await self.configure()
        with mock.patch.object(connectivity_route, "openai_compatible_client", self.client):
            summary = connectivity_route._openai_compatible_status()
        self.assertEqual((summary["endpoint_count"], summary["model_count"]), (2, 3))
        self.assertEqual(summary["status"], "ACTIVE")
        features = await features_route.get_features()
        self.assertTrue(features["openai_compatible_available"])
        entry = next(p for p in features["subscription_providers"] if p["id"] == "openai_compatible")
        self.assertEqual(entry["auth_kind"], "custom_endpoint")

    async def test_hosted_mode_is_unavailable(self) -> None:
        with mock.patch.object(system_config, "generic_mode", True):
            status = await cloud_access_route.get_openai_compatible_status()
            self.assertFalse(status["status"]["configured"])
            for call in (
                cloud_access_route.get_openai_compatible_models(),
                cloud_access_route.get_openai_compatible_catalog(
                    cloud_access_route.OpenAICompatibleCatalogRequest(base_url="https://x/v1")),
                cloud_access_route.set_openai_compatible_config(
                    cloud_access_route.OpenAICompatibleConfigRequest(endpoints=[])),
                cloud_access_route.clear_openai_compatible_config(),
            ):
                with self.assertRaises(HTTPException) as ctx:
                    await call
                self.assertEqual(ctx.exception.status_code, 501)
            self.assertFalse(connectivity_route._openai_compatible_status()["configured"])
            features = await features_route.get_features()
            self.assertFalse(features["openai_compatible_available"])
