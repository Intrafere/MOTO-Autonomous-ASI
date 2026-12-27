"""OpenAI-compatible endpoints: any hosted or self-run Chat Completions API.

Access method: the user adds one or more named endpoints, each a base URL (for
example ``https://api.example.com/v1``) with its own optional API key, and the
chat models to use on it. MOTO never guesses a model's limits: each model's
context window and output cap come from the endpoint's model list when it
publishes them, otherwise the user enters them. Each model also records how the
endpoint takes reasoning effort (not at all, a top-level ``reasoning_effort``,
or a ``reasoning`` object) and which effort levels it accepts, whether it
accepts a temperature and tool calling, and optionally its price for the spend
meter.

A role on this provider names its model as ``<endpoint id>::<model id>``; the
same text after ``openai_compatible::`` names it as a role's fallback. Endpoint
URLs and model settings are non-secret runtime settings; each endpoint's key
lives in the desktop keyring (or ``MOTO_OPENAI_COMPATIBLE_KEY_<ENDPOINT ID>``).

These endpoints supply chat models only. RAG embeddings keep coming from LM
Studio, vLLM, or OpenRouter. Desktop only; generic mode reports it unavailable.
"""
from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import httpx

from backend.shared.secret_store import (
    SecretStoreError,
    clear_subscription_api_key,
    load_subscription_api_key,
    store_subscription_api_key,
)
from backend.shared.subscription_providers.api_key_client import (
    RetryCallback,
    SubscriptionApiKeyClient,
    moto_user_agent,
)
from backend.shared.subscription_providers.errors import (
    SubscriptionAuthError,
    SubscriptionContextLimitError,
    SubscriptionParameterRejectedError,
    SubscriptionProviderError,
    SubscriptionRequestError,
)
from backend.shared.subscription_providers.metadata import (
    get_cloud_provider,
    register_temperature_reason_resolver,
)
from backend.shared.subscription_providers.profile import (
    ApiKeyProviderProfile,
    ApiKeyProviderSettings,
    EndpointRegion,
)
from backend.shared.subscription_providers.reasoning_style import (
    DEFAULT_EFFORT_LEVELS,
    EFFORT_LEVELS,
    choose_effort,
    normalize_efforts,
)

logger = logging.getLogger(__name__)

OPENAI_COMPATIBLE_PROVIDER_ID = "openai_compatible"
SETUP_LOCATION = "OpenRouter & Cloud Subscriptions > Manual OpenAI-Compatible Endpoint Setup"
ROUTE_SEPARATOR = "::"
MAX_ENDPOINTS = 16
MAX_MODELS_PER_ENDPOINT = 64
MAX_ENDPOINT_ID_CHARS = 40
MAX_MODEL_ID_CHARS = 300
KEY_ENV_PREFIX = "MOTO_OPENAI_COMPATIBLE_KEY_"
SECRET_PREFIX = "openai_compatible_"
TOOLS_UNSUPPORTED_CODE = "tools_unsupported"
STREAM_OPTIONS_REJECTED_CODE = "stream_options_unsupported"
MODEL_LIST_TIMEOUT_SECONDS = 15.0

REASONING_STYLES = ("none", "reasoning_effort", "reasoning_object")
OUTPUT_LIMIT_FIELDS = ("max_tokens", "max_completion_tokens")
_ENDPOINT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})

# The endpoint the request on this task is going to (set per completion call).
_CURRENT_ENDPOINT: contextvars.ContextVar[Optional["EndpointConfig"]] = contextvars.ContextVar(
    "openai_compatible_endpoint", default=None
)

OPENAI_COMPATIBLE_SETTINGS = ApiKeyProviderSettings(
    metadata=get_cloud_provider(OPENAI_COMPATIBLE_PROVIDER_ID),
    secret_name="openai_compatible_unused",
    env_var_names=(),
    # Placeholder only: each request's base URL comes from its endpoint.
    regions=(EndpointRegion("endpoint", "OpenAI-compatible endpoint", "http://127.0.0.1/v1"),),
    region_selection="user",
    wire_api="chat_completions_stream",
    known_models=(),
    default_model="",
    console_url="",
    entitlement_with_fallback="fallback",
    generic_error_fallback="non_transient_only",
    repair_hint=f"Check the endpoint's address, key, and model settings in {SETUP_LOCATION}, then retry.",
)


# --------------------------------------------------------------------------- config


def slugify_endpoint_id(name: str) -> str:
    """Return a stable endpoint id (lowercase letters, digits, hyphens) for a display name."""
    slug = re.sub(r"[^a-z0-9]+", "-", str(name or "").strip().lower()).strip("-")
    return slug[:MAX_ENDPOINT_ID_CHARS].rstrip("-") or "endpoint"


def normalize_endpoint_url(raw: str) -> str:
    """Return a canonical base URL (no trailing slash) or raise ``ValueError``."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Enter the endpoint's base URL, for example https://api.example.com/v1.")
    if "://" not in text:
        text = f"https://{text}"
    try:
        parsed = urlsplit(text)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"'{raw}' is not a valid endpoint URL.") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"'{raw}' is not a valid endpoint URL. Use https://host/path.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(
            "An endpoint URL must not contain a user name, password, or query string. "
            "Enter the API key in its own field."
        )
    host = parsed.hostname.lower()
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
    url = f"{parsed.scheme}://{netloc}{path}"
    from backend.shared.config import system_config

    effective_port = port or (443 if parsed.scheme == "https" else 80)
    if host in _LOOPBACK_HOSTS and effective_port == int(system_config.backend_port):
        raise ValueError(f"{url} is MOTO's own backend, not an inference endpoint.")
    return url


def _positive_int(value: Any) -> Optional[int]:
    try:
        number = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number > 0 else None


def _price(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("Prices must be numbers (US dollars per million tokens).")
    if number < 0 or number > 1_000_000:
        raise ValueError("Prices must be between 0 and 1,000,000 US dollars per million tokens.")
    return number


@dataclass(frozen=True)
class ModelSettings:
    model_id: str
    context_length: int
    max_output_tokens: int
    reasoning_style: str = "none"
    reasoning_efforts: Tuple[str, ...] = DEFAULT_EFFORT_LEVELS
    supports_temperature: bool = True
    supports_tools: bool = True
    input_price_per_million: Optional[float] = None
    output_price_per_million: Optional[float] = None

    def to_payload(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "context_length": self.context_length,
            "max_output_tokens": self.max_output_tokens,
            "reasoning_style": self.reasoning_style,
            "reasoning_efforts": list(self.reasoning_efforts),
            "supports_temperature": self.supports_temperature,
            "supports_tools": self.supports_tools,
            "input_price_per_million": self.input_price_per_million,
            "output_price_per_million": self.output_price_per_million,
        }


@dataclass(frozen=True)
class EndpointConfig:
    endpoint_id: str
    label: str
    base_url: str
    models: Tuple[ModelSettings, ...] = ()
    output_limit_field: str = "max_tokens"
    # Ask for the usage chunk in streamed replies (most servers accept it).
    stream_usage: bool = True

    def model(self, model_id: str) -> Optional[ModelSettings]:
        return next((item for item in self.models if item.model_id == model_id), None)

    def to_payload(self) -> Dict[str, Any]:
        return {
            "endpoint_id": self.endpoint_id,
            "label": self.label,
            "base_url": self.base_url,
            "output_limit_field": self.output_limit_field,
            "stream_usage": self.stream_usage,
            "models": [model.to_payload() for model in self.models],
        }


def normalize_model_settings(raw: Any) -> ModelSettings:
    if not isinstance(raw, dict):
        raise ValueError("Each model must be an object.")
    model_id = str(raw.get("model_id") or "").strip()
    if not model_id or len(model_id) > MAX_MODEL_ID_CHARS:
        raise ValueError("Each model needs a model id (as the endpoint names it).")
    context_length = _positive_int(raw.get("context_length"))
    max_output = _positive_int(raw.get("max_output_tokens"))
    if not context_length:
        raise ValueError(
            f"Enter the context window for '{model_id}'. MOTO never guesses a model's limits."
        )
    if not max_output:
        raise ValueError(f"Enter the maximum output tokens for '{model_id}'.")
    if max_output >= context_length:
        raise ValueError(f"The maximum output for '{model_id}' must be smaller than its context window.")
    style = str(raw.get("reasoning_style") or "none").strip().lower()
    if style not in REASONING_STYLES:
        raise ValueError(f"Reasoning style must be one of: {', '.join(REASONING_STYLES)}.")
    return ModelSettings(
        model_id=model_id,
        context_length=context_length,
        max_output_tokens=max_output,
        reasoning_style=style,
        reasoning_efforts=normalize_efforts(raw.get("reasoning_efforts")) if style != "none" else DEFAULT_EFFORT_LEVELS,
        supports_temperature=raw.get("supports_temperature") is not False,
        supports_tools=raw.get("supports_tools") is not False,
        input_price_per_million=_price(raw.get("input_price_per_million")),
        output_price_per_million=_price(raw.get("output_price_per_million")),
    )


def normalize_endpoints(raw_endpoints: Any) -> Tuple[EndpointConfig, ...]:
    """Validate a user-entered endpoint list."""
    endpoints: List[EndpointConfig] = []
    seen_ids: set[str] = set()
    for raw in raw_endpoints or []:
        if not isinstance(raw, dict):
            raise ValueError("Each endpoint must be an object.")
        label = str(raw.get("label") or "").strip()[:80]
        endpoint_id = str(raw.get("endpoint_id") or "").strip().lower() or slugify_endpoint_id(label)
        if not _ENDPOINT_ID_RE.match(endpoint_id):
            raise ValueError(
                f"'{endpoint_id}' is not a valid endpoint id: use up to {MAX_ENDPOINT_ID_CHARS} lowercase "
                "letters, digits, and hyphens."
            )
        if endpoint_id in seen_ids:
            raise ValueError(f"Two endpoints are named '{endpoint_id}'. Give each endpoint its own name.")
        seen_ids.add(endpoint_id)
        output_field = str(raw.get("output_limit_field") or "max_tokens").strip()
        if output_field not in OUTPUT_LIMIT_FIELDS:
            raise ValueError(f"Output limit field must be one of: {', '.join(OUTPUT_LIMIT_FIELDS)}.")
        models: List[ModelSettings] = []
        for model_raw in raw.get("models") or []:
            model = normalize_model_settings(model_raw)
            if any(existing.model_id == model.model_id for existing in models):
                raise ValueError(f"'{model.model_id}' is listed twice on endpoint '{endpoint_id}'.")
            models.append(model)
        if len(models) > MAX_MODELS_PER_ENDPOINT:
            raise ValueError(f"An endpoint can list up to {MAX_MODELS_PER_ENDPOINT} models.")
        endpoints.append(EndpointConfig(
            endpoint_id=endpoint_id,
            label=label or endpoint_id,
            base_url=normalize_endpoint_url(raw.get("base_url") or ""),
            models=tuple(models),
            output_limit_field=output_field,
            stream_usage=raw.get("stream_usage") is not False,
        ))
    if len(endpoints) > MAX_ENDPOINTS:
        raise ValueError(f"MOTO supports up to {MAX_ENDPOINTS} OpenAI-compatible endpoints.")
    return tuple(endpoints)


def split_route_model(routed: str) -> Tuple[str, str]:
    """Return ``(endpoint id, model id)`` for ``<endpoint id>::<model id>``, or raise ``ValueError``."""
    text = str(routed or "").strip()
    endpoint_id, separator, model_id = text.partition(ROUTE_SEPARATOR)
    if not separator or not endpoint_id or not model_id:
        raise ValueError(
            f"'{text}' is not an OpenAI-compatible model. Choose one of the models added in {SETUP_LOCATION}."
        )
    return endpoint_id, model_id


def route_model_id(endpoint_id: str, model_id: str) -> str:
    return f"{endpoint_id}{ROUTE_SEPARATOR}{model_id}"


def _secret_name(endpoint_id: str) -> str:
    # The keyring only takes names shaped '<name>_api_key' (lowercase, digits, '_').
    # Endpoint ids never contain '_', so mapping '-' to '_' cannot collide.
    return f"{SECRET_PREFIX}{endpoint_id.replace('-', '_')}_api_key"


def _env_key_name(endpoint_id: str) -> str:
    return KEY_ENV_PREFIX + endpoint_id.upper().replace("-", "_")


# --------------------------------------------------------------------------- profile


class OpenAICompatibleProfile(ApiKeyProviderProfile):
    """Request shaping driven by each model's saved settings."""

    def __init__(self, settings: ApiKeyProviderSettings) -> None:
        super().__init__(settings)
        self.client: Optional["OpenAICompatibleClient"] = None

    def _model(self, model: str) -> Optional[ModelSettings]:
        if self.client is None:
            return None
        return self.client.model_settings(model)

    def normalize_reasoning_effort(self, reasoning_effort: Optional[str], *, model: str) -> Optional[str]:
        """``auto`` is the model's highest level; a chosen level is never raised."""
        settings = self._model(model)
        if settings is None or settings.reasoning_style == "none":
            return None
        return choose_effort(settings.reasoning_efforts, reasoning_effort)

    def apply_reasoning(self, payload: Dict[str, Any], effort: Optional[str], *, model: str, wire: str) -> None:
        settings = self._model(model)
        if not effort or settings is None:
            return
        if settings.reasoning_style == "reasoning_effort":
            payload["reasoning_effort"] = effort
        elif settings.reasoning_style == "reasoning_object":
            payload["reasoning"] = {"effort": effort}

    def apply_temperature(self, payload: Dict[str, Any], temperature: Optional[float], *, model: str) -> None:
        settings = self._model(model)
        if temperature is not None and (settings is None or settings.supports_temperature):
            payload["temperature"] = temperature

    def apply_output_limit(self, payload: Dict[str, Any], max_tokens: Optional[int], *, model: str) -> None:
        if not max_tokens:
            return
        endpoint = _CURRENT_ENDPOINT.get()
        field_name = endpoint.output_limit_field if endpoint is not None else "max_tokens"
        payload[field_name] = int(max_tokens)

    def apply_stream_options(self, payload: Dict[str, Any]) -> None:
        endpoint = _CURRENT_ENDPOINT.get()
        if endpoint is None or endpoint.stream_usage:
            payload["stream_options"] = {"include_usage": True}

    def _error_message(self, response: httpx.Response) -> str:
        payload = self.response_payload(response)
        for item in self.iter_error_objects(payload):
            message = item.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()
        return (response.text or "").strip()

    @staticmethod
    def context_numbers(message: str) -> Tuple[Optional[int], Optional[int]]:
        lowered = message.lower()
        limit_match = (
            re.search(r"maximum context length is (\d+)", lowered)
            or re.search(r"context (?:window|length) (?:is|of) (\d+)", lowered)
            or re.search(r"max_model_len\D{0,24}(\d+)", lowered)
        )
        prompt_match = (
            re.search(r"\((\d+) in the messages", lowered)
            or re.search(r"prompt contains (?:at least )?(\d+)", lowered)
            or re.search(r"requested (\d+) tokens", lowered)
        )
        return (
            int(limit_match.group(1)) if limit_match else None,
            int(prompt_match.group(1)) if prompt_match else None,
        )

    def classify_error(self, response: httpx.Response) -> Optional[SubscriptionProviderError]:
        from backend.shared.openrouter_client import sanitize_provider_error_text

        status = response.status_code
        path = response.request.url.path.rstrip("/")
        if path.endswith("/models"):
            return self._auth_error(response, status) if status in {401, 403} else None
        message = self._error_message(response)
        lowered = message.lower()
        safe = sanitize_provider_error_text(message)
        label = self._endpoint_label()
        if status in {401, 403}:
            return self._auth_error(response, status)
        if status == 402 or "insufficient credit" in lowered or "insufficient balance" in lowered:
            from backend.shared.subscription_providers.errors import SubscriptionEntitlementError

            return SubscriptionEntitlementError(
                f"{label} refused the request for billing reasons: {safe}",
                provider=self.provider_id,
                provider_label=self.label,
                status_code=status,
                terminal_guidance=(
                    f"Check the account or credits behind '{label}', or choose another model for this role."
                ),
            )
        if status in {400, 413, 422} and (
            "context length" in lowered
            or "context window" in lowered
            or "maximum context" in lowered
            or "max_model_len" in lowered
            or "too many tokens" in lowered
            or "context_length_exceeded" in lowered
        ):
            error = SubscriptionContextLimitError(
                f"{label} rejected the request: context_length_exceeded ({safe})",
                provider=self.provider_id,
                provider_label=self.label,
                status_code=status,
                error_code="context_length_exceeded",
            )
            error.context_limit, error.prompt_tokens = self.context_numbers(message)
            return error
        if status in {400, 422} and "stream_options" in lowered:
            return SubscriptionParameterRejectedError(
                f"{label} rejected a request setting: {safe}",
                provider=self.provider_id,
                provider_label=self.label,
                status_code=status,
                error_code=STREAM_OPTIONS_REJECTED_CODE,
            )
        if status in {400, 422} and (
            ("tool" in lowered and ("not supported" in lowered or "unsupported" in lowered))
            or "tool_choice" in lowered
        ):
            return SubscriptionParameterRejectedError(
                f"{label} rejected a request setting: {safe}",
                provider=self.provider_id,
                provider_label=self.label,
                status_code=status,
                error_code=TOOLS_UNSUPPORTED_CODE,
                terminal_guidance=(
                    f"This model does not take tool calls. Turn off tool calling for it in {SETUP_LOCATION}."
                ),
            )
        if status == 404 and path.endswith("/chat/completions"):
            return SubscriptionRequestError(
                f"{label} completion failed: {safe}",
                provider=self.provider_id,
                provider_label=self.label,
                status_code=status,
                error_code="invalid_model",
                terminal_guidance=(
                    f"'{label}' does not serve the model this role is set to, or its URL is wrong. "
                    f"Check the model id and base URL in {SETUP_LOCATION}."
                ),
            )
        return None

    def _endpoint_label(self) -> str:
        endpoint = _CURRENT_ENDPOINT.get()
        return f"{self.label} ({endpoint.label})" if endpoint is not None else self.label

    def _auth_error(self, response: httpx.Response, status: int) -> SubscriptionAuthError:
        from backend.shared.openrouter_client import sanitize_provider_error_text

        label = self._endpoint_label()
        return SubscriptionAuthError(
            f"{label} rejected MOTO's API key: {sanitize_provider_error_text(self._error_message(response))}",
            provider=self.provider_id,
            provider_label=self.label,
            status_code=status,
            terminal_guidance=f"Enter this endpoint's API key in {SETUP_LOCATION}, then retry.",
        )


# --------------------------------------------------------------------------- client


@dataclass
class _KeyCache:
    keys: Dict[str, Optional[str]] = field(default_factory=dict)


class OpenAICompatibleClient(SubscriptionApiKeyClient):
    """Routes each completion to its endpoint with that endpoint's own key."""

    def __init__(self, profile: OpenAICompatibleProfile) -> None:
        super().__init__(profile)
        profile.client = self
        self._endpoints: Optional[Tuple[EndpointConfig, ...]] = None
        self._config_root = ""
        self._keys = _KeyCache()
        # Routed models whose endpoint refused tool calling or stream usage options.
        self._tools_refused: set[str] = set()
        self._stream_usage_refused: set[str] = set()

    # --- configuration ------------------------------------------------------------
    def endpoints(self) -> Tuple[EndpointConfig, ...]:
        from backend.shared.config import system_config

        root = str(system_config.data_dir)
        if self._endpoints is None or self._config_root != root:
            from backend.shared.runtime_settings import get_openai_compatible_runtime_settings

            if self._endpoints is not None:
                self._keys = _KeyCache()
            self._config_root = root
            stored = get_openai_compatible_runtime_settings()
            try:
                self._endpoints = normalize_endpoints(stored.get("endpoints") or [])
            except ValueError as exc:
                logger.warning("Ignoring the saved OpenAI-compatible endpoints: %s", exc)
                self._endpoints = ()
        return self._endpoints

    def endpoint(self, endpoint_id: str) -> Optional[EndpointConfig]:
        return next((item for item in self.endpoints() if item.endpoint_id == endpoint_id), None)

    def model_settings(self, routed: str) -> Optional[ModelSettings]:
        try:
            endpoint_id, model_id = split_route_model(routed)
        except ValueError:
            return None
        endpoint = self.endpoint(endpoint_id)
        return endpoint.model(model_id) if endpoint is not None else None

    def offers_tools(self, routed: str) -> bool:
        """False when the user turned tool calling off or the endpoint refused it."""
        settings = self.model_settings(routed)
        return (settings is None or settings.supports_tools) and routed not in self._tools_refused

    def _store_endpoints(self, endpoints: Tuple[EndpointConfig, ...]) -> None:
        from backend.shared.config import system_config
        from backend.shared.runtime_settings import save_openai_compatible_runtime_settings

        save_openai_compatible_runtime_settings(
            {"endpoints": [endpoint.to_payload() for endpoint in endpoints]} if endpoints else None
        )
        self._endpoints = endpoints
        self._config_root = str(system_config.data_dir)
        self._tools_refused.clear()
        self._stream_usage_refused.clear()

    # --- keys ----------------------------------------------------------------------
    def endpoint_key(self, endpoint_id: str) -> Optional[str]:
        if not _ENDPOINT_ID_RE.match(str(endpoint_id or "")):
            return None
        env_value = (os.getenv(_env_key_name(endpoint_id)) or "").strip()
        if env_value:
            return env_value
        if endpoint_id in self._keys.keys:
            return self._keys.keys[endpoint_id]
        try:
            key = load_subscription_api_key(_secret_name(endpoint_id))
        except SecretStoreError as exc:
            logger.warning(
                "The system keyring is unavailable (%s); endpoint %s continues without a stored key.",
                type(exc).__name__,
                endpoint_id,
            )
            key = None
        self._keys.keys[endpoint_id] = key or None
        return key or None

    def _set_endpoint_key(self, endpoint_id: str, api_key: str) -> None:
        store_subscription_api_key(_secret_name(endpoint_id), api_key)
        if load_subscription_api_key(_secret_name(endpoint_id)) != api_key:
            raise SecretStoreError("Stored endpoint credential could not be verified")
        self._keys.keys[endpoint_id] = api_key

    def _clear_endpoint_key(self, endpoint_id: str) -> None:
        try:
            clear_subscription_api_key(_secret_name(endpoint_id))
        except SecretStoreError:
            if self._keys.keys.get(endpoint_id):
                raise
        self._keys.keys[endpoint_id] = None

    def _load_api_key(self) -> Optional[str]:
        endpoint = _CURRENT_ENDPOINT.get()
        return self.endpoint_key(endpoint.endpoint_id) if endpoint is not None else None

    def _headers_for_key(self, key: Optional[str]) -> Dict[str, str]:
        headers = {"Content-Type": "application/json", "User-Agent": moto_user_agent()}
        if key:
            self._remember_secret(key)
            headers["Authorization"] = f"Bearer {key}"
        return headers

    @property
    def base_url(self) -> str:
        endpoint = _CURRENT_ENDPOINT.get()
        return endpoint.base_url if endpoint is not None else ""

    async def _ensure_region(self) -> None:
        return None

    # --- status and setup ----------------------------------------------------------
    async def status(self) -> Dict[str, Any]:
        endpoints = self.endpoints()
        return {
            "configured": bool(endpoints),
            "provider": self.provider_id,
            "endpoints": [
                {
                    **endpoint.to_payload(),
                    "has_api_key": bool(self.endpoint_key(endpoint.endpoint_id)),
                    "key_source": "environment" if (os.getenv(_env_key_name(endpoint.endpoint_id)) or "").strip() else "keyring",
                }
                for endpoint in endpoints
            ],
            "max_endpoints": MAX_ENDPOINTS,
            "max_models_per_endpoint": MAX_MODELS_PER_ENDPOINT,
            "reasoning_styles": list(REASONING_STYLES),
            "effort_levels": list(EFFORT_LEVELS),
            "output_limit_fields": list(OUTPUT_LIMIT_FIELDS),
        }

    def model_record(self, endpoint: EndpointConfig, model: ModelSettings) -> Dict[str, Any]:
        reasoning = model.reasoning_style != "none"
        record: Dict[str, Any] = {
            "id": route_model_id(endpoint.endpoint_id, model.model_id),
            "name": f"{endpoint.label} · {model.model_id}",
            "context_length": model.context_length,
            "max_output_tokens": model.max_output_tokens,
            "provider_metadata": {
                "source": self.provider_id,
                "endpoint_id": endpoint.endpoint_id,
                "endpoint_label": endpoint.label,
                "model_id": model.model_id,
                "supports_reasoning_effort": reasoning,
                "supports_tools": model.supports_tools,
                "supports_temperature": model.supports_temperature,
            },
        }
        if reasoning:
            record["provider_metadata"]["reasoning_efforts"] = list(model.reasoning_efforts)
        if not model.supports_temperature:
            record["provider_metadata"]["temperature_unsupported_reason"] = (
                "This model is set up in MOTO as not accepting a temperature."
            )
        if model.input_price_per_million is not None and model.output_price_per_million is not None:
            record["pricing"] = {
                "prompt": str(model.input_price_per_million / 1_000_000),
                "completion": str(model.output_price_per_million / 1_000_000),
            }
        return record

    async def list_models(self, api_key: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return the models the user added, ready for role selectors (no network call)."""
        return [self.model_record(endpoint, model) for endpoint in self.endpoints() for model in endpoint.models]

    def price_per_million(self, routed: str) -> Optional[Tuple[float, float]]:
        model = self.model_settings(routed)
        if model is None or model.input_price_per_million is None or model.output_price_per_million is None:
            return None
        return model.input_price_per_million, model.output_price_per_million

    async def fetch_catalog(self, base_url: str, api_key: Optional[str]) -> List[Dict[str, Any]]:
        """Read an endpoint's ``/models`` list to help the user pick models.

        Limits are filled only when the endpoint publishes them; nothing is guessed.
        """
        url = normalize_endpoint_url(base_url)
        try:
            response = await self.client.get(
                f"{url}/models",
                headers=self._headers_for_key((api_key or "").strip() or None),
                timeout=MODEL_LIST_TIMEOUT_SECONDS,
            )
        except httpx.TimeoutException as exc:
            raise SubscriptionRequestError(
                f"{self.provider_label} connection failed: {url} did not answer (timed out).",
                provider=self.provider_id,
                provider_label=self.provider_label,
            ) from exc
        except httpx.TransportError as exc:
            raise SubscriptionRequestError(
                f"{self.provider_label} connection failed: {url} did not answer "
                f"({self._detail(str(exc) or type(exc).__name__)}).",
                provider=self.provider_id,
                provider_label=self.provider_label,
            ) from exc
        if response.status_code in {401, 403}:
            raise SubscriptionAuthError(
                f"{url} rejected the API key while listing models.",
                provider=self.provider_id,
                provider_label=self.provider_label,
                status_code=response.status_code,
            )
        if response.status_code == 404:
            return []
        if response.status_code >= 400:
            raise self._http_error(response, "model list")
        try:
            payload = response.json()
        except ValueError:
            return []
        records = payload.get("data") if isinstance(payload, dict) else payload
        catalog: List[Dict[str, Any]] = []
        for record in records if isinstance(records, list) else []:
            if not isinstance(record, dict):
                continue
            model_id = str(record.get("id") or "").strip()
            if not model_id:
                continue
            item: Dict[str, Any] = {"model_id": model_id}
            top_provider = record.get("top_provider") if isinstance(record.get("top_provider"), dict) else {}
            context = (
                _positive_int(record.get("max_model_len"))
                or _positive_int(record.get("context_length"))
                or _positive_int(record.get("context_window"))
                or _positive_int(top_provider.get("context_length"))
            )
            if context:
                item["context_length"] = context
            output = (
                _positive_int(record.get("max_output_tokens"))
                or _positive_int(record.get("max_completion_tokens"))
                or _positive_int(top_provider.get("max_completion_tokens"))
            )
            if output:
                item["max_output_tokens"] = output
            kind = str(record.get("type") or record.get("object_type") or "").lower()
            architecture = record.get("architecture") if isinstance(record.get("architecture"), dict) else {}
            modalities = record.get("output_modalities") or architecture.get("output_modalities")
            if kind in {"embedding", "embeddings", "image", "audio", "tts", "stt", "transcription", "moderation", "rerank"}:
                item["kind"] = kind
            elif isinstance(modalities, list) and modalities and "text" not in [str(m).lower() for m in modalities]:
                item["kind"] = "non_text"
            else:
                item["kind"] = "chat"
            catalog.append(item)
        return catalog

    async def configure(
        self,
        raw_endpoints: Any,
        *,
        keys: Optional[Dict[str, str]] = None,
        clear_keys: Optional[List[str]] = None,
    ) -> Tuple[EndpointConfig, ...]:
        """Validate and store the endpoint list, then store or clear endpoint keys."""
        endpoints = normalize_endpoints(raw_endpoints)
        valid_ids = {endpoint.endpoint_id for endpoint in endpoints}
        for endpoint_id, key in (keys or {}).items():
            if endpoint_id not in valid_ids:
                raise ValueError(f"No endpoint named '{endpoint_id}' to store a key for.")
            if not str(key or "").strip():
                raise ValueError("An endpoint key cannot be empty; clear it instead.")
        for endpoint_id in clear_keys or []:
            if not _ENDPOINT_ID_RE.match(str(endpoint_id or "")):
                raise ValueError(f"'{endpoint_id}' is not a valid endpoint id.")
        previous_ids = {endpoint.endpoint_id for endpoint in self.endpoints()}
        # The endpoint list is saved first: if that fails nothing changed, and no
        # key is ever left behind for an endpoint that was never saved.
        self._store_endpoints(endpoints)
        for endpoint_id, key in (keys or {}).items():
            self._set_endpoint_key(endpoint_id, str(key).strip())
        for endpoint_id in clear_keys or []:
            self._clear_endpoint_key(str(endpoint_id))
        # A removed endpoint's key goes with it.
        for endpoint_id in previous_ids - valid_ids:
            self._clear_endpoint_key(endpoint_id)
        return endpoints

    async def clear_configuration(self) -> None:
        for endpoint in self.endpoints():
            self._clear_endpoint_key(endpoint.endpoint_id)
        self._store_endpoints(())

    # --- completions -----------------------------------------------------------------
    def _chat_payload(self, **request: Any) -> Dict[str, Any]:
        payload = super()._chat_payload(**request)
        endpoint = _CURRENT_ENDPOINT.get()
        if endpoint is not None:
            # The router names the model with its endpoint; the endpoint wants its own id.
            _endpoint_id, payload["model"] = split_route_model(request["model"])
        return payload

    def _resolve(self, routed: str) -> Tuple[EndpointConfig, ModelSettings]:
        if not self.endpoints():
            raise SubscriptionRequestError(
                f"{self.provider_label} is not set up.",
                provider=self.provider_id,
                provider_label=self.provider_label,
                terminal_guidance=f"Add an endpoint and its models in {SETUP_LOCATION}, then retry.",
            )
        try:
            endpoint_id, model_id = split_route_model(routed)
        except ValueError as exc:
            raise SubscriptionRequestError(
                f"{self.provider_label} completion failed: {exc}",
                provider=self.provider_id,
                provider_label=self.provider_label,
                error_code="invalid_model",
                terminal_guidance=str(exc),
            ) from exc
        endpoint = self.endpoint(endpoint_id)
        model = endpoint.model(model_id) if endpoint is not None else None
        if endpoint is None or model is None:
            raise SubscriptionRequestError(
                f"{self.provider_label} completion failed: '{routed}' is not one of the models set up in "
                f"{SETUP_LOCATION}.",
                provider=self.provider_id,
                provider_label=self.provider_label,
                error_code="invalid_model",
                terminal_guidance=(
                    f"Add '{model_id}' to an endpoint in {SETUP_LOCATION}, or choose another model for this role."
                ),
            )
        return endpoint, model

    async def generate_completion(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        retry_callback: Optional[RetryCallback] = None,
        cache_scope: Optional[str] = None,
    ) -> Dict[str, Any]:
        endpoint, settings = self._resolve(model)
        offer_tools = settings.supports_tools and model not in self._tools_refused
        if model in self._stream_usage_refused and endpoint.stream_usage:
            endpoint = EndpointConfig(
                endpoint_id=endpoint.endpoint_id,
                label=endpoint.label,
                base_url=endpoint.base_url,
                models=endpoint.models,
                output_limit_field=endpoint.output_limit_field,
                stream_usage=False,
            )
        request: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": response_format,
            "reasoning_effort": reasoning_effort,
            "tools": tools if offer_tools else None,
            "tool_choice": tool_choice if offer_tools else None,
            "retry_callback": retry_callback,
            "cache_scope": cache_scope,
        }
        while True:
            token = _CURRENT_ENDPOINT.set(endpoint)
            try:
                self._chat_base_urls[model] = endpoint.base_url
                return await super().generate_completion(**request)
            except SubscriptionParameterRejectedError as exc:
                if exc.error_code == TOOLS_UNSUPPORTED_CODE and request["tools"]:
                    logger.warning("Endpoint %s refused tool calling; continuing without tools.", endpoint.endpoint_id)
                    self._tools_refused.add(model)
                    request["tools"] = None
                    request["tool_choice"] = None
                    continue
                if exc.error_code == STREAM_OPTIONS_REJECTED_CODE and endpoint.stream_usage:
                    logger.warning(
                        "Endpoint %s refused stream usage options; continuing without them.", endpoint.endpoint_id
                    )
                    self._stream_usage_refused.add(model)
                    endpoint = EndpointConfig(
                        endpoint_id=endpoint.endpoint_id,
                        label=endpoint.label,
                        base_url=endpoint.base_url,
                        models=endpoint.models,
                        output_limit_field=endpoint.output_limit_field,
                        stream_usage=False,
                    )
                    continue
                raise
            finally:
                _CURRENT_ENDPOINT.reset(token)


def _temperature_reason(model_id: str) -> Optional[str]:
    from backend.shared.subscription_providers.registry import openai_compatible_client

    settings = openai_compatible_client.model_settings(model_id)
    if settings is not None and not settings.supports_temperature:
        return "This model is set up in MOTO as not accepting a temperature."
    return None


register_temperature_reason_resolver(OPENAI_COMPATIBLE_PROVIDER_ID, _temperature_reason)

OPENAI_COMPATIBLE_PROFILE = OpenAICompatibleProfile(OPENAI_COMPATIBLE_SETTINGS)
