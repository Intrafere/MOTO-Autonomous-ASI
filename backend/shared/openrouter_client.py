"""
OpenRouter HTTP API client for generating completions.

TEMPERATURE POLICY: A completion sends a temperature only when the role sets one (or a
duplicate submitter copy is spread from it); otherwise the model's
own default applies.
"""
import httpx
import asyncio
import json
import logging
import re
import time
from typing import Awaitable, Callable, List, Dict, Any, Optional, Tuple

from backend.shared.chat_completion_stream import (
    ChatCompletionStreamAccumulator,
    is_event_stream,
    iter_sse_data,
)
from backend.shared.config import system_config
from backend.shared.free_model_manager import FreeModelManager, supports_text_chat_model
from backend.shared.log_redaction import redact_log_text
from backend.shared.prompt_cache import apply_openrouter_prompt_cache
from backend.shared.provider_errors import (
    ProviderContextLengthError,
    ProviderRouteError,
    ProviderRouteIdentity,
)
from backend.shared.provider_http import build_provider_async_client
from backend.shared.provider_recovery.runtime import assured_retry_wait

logger = logging.getLogger(__name__)


_PROVIDER_SECRET_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE),
    re.compile(r'("(?:api[_-]?key|appid|authorization|token|access[_-]?token|refresh[_-]?token|id[_-]?token|secret)"\s*:\s*)"[^"]*"', re.IGNORECASE),
    re.compile(r"((?:api[_-]?key|appid|authorization|token|access[_-]?token|refresh[_-]?token|id[_-]?token|secret)\s*[=:]\s*)[^\s,&}]+", re.IGNORECASE),
)
_PROVIDER_REQUEST_BODY_KEYS = {"input", "messages", "prompt"}


def _redact_provider_json(value: Any, *, key: str = "") -> Any:
    """Remove request content and obvious secrets from a parsed provider error."""
    normalized_key = key.strip().lower().replace("-", "_")
    if normalized_key in _PROVIDER_REQUEST_BODY_KEYS:
        return "[redacted]"
    if any(
        marker in normalized_key
        for marker in (
            "api_key",
            "apikey",
            "authorization",
            "password",
            "secret",
            "token",
        )
    ):
        return "[redacted]"
    if isinstance(value, dict):
        return {
            str(child_key): _redact_provider_json(child_value, key=str(child_key))
            for child_key, child_value in value.items()
        }
    if isinstance(value, list):
        return [_redact_provider_json(item) for item in value]
    return value


def sanitize_provider_error_text(value: Any, max_chars: int = 500) -> str:
    """Return a capped provider error preview with obvious secrets/body fields redacted."""
    text = str(value or "")
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        parsed = None
    if isinstance(parsed, (dict, list)):
        text = json.dumps(
            _redact_provider_json(parsed),
            ensure_ascii=False,
            separators=(",", ":"),
        )
    for pattern in _PROVIDER_SECRET_PATTERNS:
        text = pattern.sub(lambda match: f"{match.group(1) if match.lastindex else 'Bearer '}[redacted]", text)

    # Provider error pages occasionally echo request JSON. Drop large message
    # arrays rather than persisting prompt/user-file content in local logs.
    text = re.sub(r'("input"\s*:\s*)\[[\s\S]*?\]', r'\1[redacted]', text, flags=re.IGNORECASE)
    text = re.sub(r'("input"\s*:\s*)"[\s\S]*?"', r'\1"[redacted]"', text, flags=re.IGNORECASE)
    text = re.sub(r'("messages"\s*:\s*)\[[\s\S]*?\]', r'\1[redacted]', text, flags=re.IGNORECASE)
    text = re.sub(r'("prompt"\s*:\s*)"[\s\S]*?"', r'\1"[redacted]"', text, flags=re.IGNORECASE)

    return redact_log_text(text, max_chars)


def _empty_upstream() -> Dict[str, str]:
    return {
        "upstream_host": "",
        "upstream_error_code": "",
        "upstream_error_message": "",
        "request_id": "",
    }


def _reported_upstream(data: Any) -> Dict[str, str]:
    """Return the upstream host, error and request id OpenRouter reported, if any.

    The host comes from ``error.metadata.provider_name``, else a top-level
    ``provider`` string. Values are redacted and bounded; any unexpected shape
    yields empty strings rather than an exception.
    """
    reported = _empty_upstream()
    try:
        if not isinstance(data, dict):
            return reported
        error = data.get("error")
        if isinstance(error, dict):
            metadata = error.get("metadata")
            if isinstance(metadata, dict):
                host = metadata.get("provider_name")
                if isinstance(host, str):
                    reported["upstream_host"] = redact_log_text(host, 80).strip()
            code = error.get("code")
            if isinstance(code, (int, str)) and not isinstance(code, bool):
                reported["upstream_error_code"] = redact_log_text(str(code), 40).strip()
            message = error.get("message")
            if isinstance(message, str):
                reported["upstream_error_message"] = sanitize_provider_error_text(
                    message,
                    max_chars=240,
                ).strip()
        if not reported["upstream_host"]:
            host = data.get("provider")
            if isinstance(host, str):
                reported["upstream_host"] = redact_log_text(host, 80).strip()
        request_id = data.get("id")
        if isinstance(request_id, str):
            reported["request_id"] = redact_log_text(request_id, 80).strip()
    except Exception:
        return _empty_upstream()
    return reported


def _upstream_error_detail(upstream: Dict[str, str]) -> str:
    """Render the reported upstream error as ``upstream <code>: <message>``."""
    code = upstream.get("upstream_error_code", "")
    message = upstream.get("upstream_error_message", "")
    if code and message:
        return f"upstream {code}: {message}"
    if code:
        return f"upstream {code}"
    if message:
        return f"upstream: {message}"
    return ""


def _safe_error_json(response: Any) -> Dict[str, Any]:
    """Parse a provider response body as a JSON object, or return ``{}``."""
    try:
        parsed = response.json()
    except (AttributeError, TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


# OpenRouter's free tier: ``:free`` model ids plus the ``openrouter/free``
# auto-selector, which routes to free models and shares their limits.
OPENROUTER_FREE_TIER_LABEL = "OpenRouter free models"
_FREE_TIER_DAILY_LIMIT_SOURCE = "openrouter_free_tier_daily"
_FREE_TIER_DAILY_MARKER = "free-models-per-day"
# A daily window resets within a day; anything further out is not credible.
_MAX_CREDIBLE_FREE_TIER_RESET_SECONDS = 48 * 3600


# Per-model sampling metadata from OpenRouter's model list, shared by every
# client in this process: whether the model accepts a temperature, and the
# temperature its publisher recommends. Unknown models are absent.
_SAMPLING_METADATA: Dict[str, Tuple[Optional[bool], Optional[float]]] = {}
# Whether each listed model has any endpoint with tool calling, from the same list.
_TOOL_SUPPORT_METADATA: Dict[str, bool] = {}
# (model, pinned host) routes that answered "no endpoints support tool use", and when.
_TOOLS_REFUSED_AT: Dict[Tuple[str, str], float] = {}
_TOOLS_RECHECK_SECONDS = 60 * 60
_SAMPLING_METADATA_LOADED_AT = 0.0
SAMPLING_METADATA_MAX_AGE_SECONDS = 6 * 60 * 60
# The metadata only picks a temperature, so it never holds up a call for long:
# callers wait for a load at most this long after it starts, then go ahead with
# what is known while the load finishes in the background. Stale cached entries
# are refreshed in the background without waiting at all.
SAMPLING_METADATA_TIMEOUT_SECONDS = 15.0
# A load still running after this is abandoned as failed.
SAMPLING_METADATA_LOAD_LIMIT_SECONDS = 120.0
# A failed or abandoned load is not retried before this.
_SAMPLING_METADATA_FAILED_AT = 0.0
SAMPLING_METADATA_RETRY_SECONDS = 5 * 60
# The one load in flight, shared by concurrent callers on the same event loop.
_SAMPLING_METADATA_FETCH: Optional["asyncio.Task[None]"] = None
_SAMPLING_METADATA_FETCH_STARTED_AT = 0.0


def _record_sampling_metadata(models: List[Dict[str, Any]]) -> bool:
    """Record each well-formed catalog entry; return whether any was recorded."""
    global _SAMPLING_METADATA_LOADED_AT
    if not isinstance(models, list):
        return False
    recorded = False
    for model in models:
        if not isinstance(model, dict) or not model.get("id"):
            continue
        parameters = model.get("supported_parameters")
        supports = "temperature" in parameters if isinstance(parameters, list) else None
        if isinstance(parameters, list):
            _TOOL_SUPPORT_METADATA[str(model["id"])] = "tools" in parameters
        defaults = model.get("default_parameters")
        default = defaults.get("temperature") if isinstance(defaults, dict) else None
        published = (
            float(default)
            if isinstance(default, (int, float)) and not isinstance(default, bool)
            else None
        )
        _SAMPLING_METADATA[str(model["id"])] = (supports, published)
        recorded = True
    if recorded:
        _SAMPLING_METADATA_LOADED_AT = time.time()
    return recorded


def sampling_metadata_load_in_flight() -> bool:
    """Return true while the shared sampling-metadata load is still running."""
    fetch = _SAMPLING_METADATA_FETCH
    return fetch is not None and not fetch.done()


def openrouter_sampling_metadata(model: str) -> Tuple[Optional[bool], Optional[float]]:
    """Return ``(accepts_temperature, published_default)`` for a model; None when unknown."""
    return _SAMPLING_METADATA.get(str(model or ""), (None, None))


def openrouter_offers_tools(model: str, provider: Optional[str] = None) -> bool:
    """False when this model or its pinned host is known not to take tool calls."""
    if _TOOL_SUPPORT_METADATA.get(str(model or "")) is False:
        return False
    route = (str(model or ""), str(provider or ""))
    refused_at = _TOOLS_REFUSED_AT.get(route)
    if refused_at is None:
        return True
    if time.monotonic() - refused_at >= _TOOLS_RECHECK_SECONDS:
        del _TOOLS_REFUSED_AT[route]
        return True
    return False


def is_openrouter_free_model(model: Any) -> bool:
    """Return true for OpenRouter free-tier routes (``:free`` ids and the auto-selector)."""
    text = str(model or "").strip().lower()
    return ":free" in text or text == FreeModelManager.AUTO_SELECTOR_MODEL


def _header_value(headers: Any, name: str) -> str:
    if not headers:
        return ""
    try:
        value = headers.get(name)
    except AttributeError:
        return ""
    if value is None and isinstance(headers, dict):
        lowered = name.lower()
        value = next(
            (item for key, item in headers.items() if str(key).lower() == lowered),
            None,
        )
    return str(value or "").strip()


def _free_tier_daily_reset_at(
    response: Any,
    error_json: Dict[str, Any],
    error_detail: str,
    *,
    now: Optional[float] = None,
) -> Optional[int]:
    """Return the credible reset epoch (seconds) of OpenRouter's daily free-model limit.

    The 429 names the daily window by ``error.metadata.limit_source`` or by its
    ``free-models-per-day`` message, and carries ``X-RateLimit-Reset`` (epoch
    milliseconds) as a response header or in ``error.metadata.headers``. Any
    other 429, or a missing/past/far-future reset, returns ``None``.
    """
    error_payload = error_json.get("error") if isinstance(error_json, dict) else None
    metadata = error_payload.get("metadata") if isinstance(error_payload, dict) else None
    metadata = metadata if isinstance(metadata, dict) else {}
    limit_source = str(metadata.get("limit_source") or "").strip().lower()
    if (
        limit_source != _FREE_TIER_DAILY_LIMIT_SOURCE
        and _FREE_TIER_DAILY_MARKER not in str(error_detail or "").lower()
    ):
        return None
    raw_reset = _header_value(getattr(response, "headers", None), "X-RateLimit-Reset")
    if not raw_reset:
        raw_reset = _header_value(metadata.get("headers"), "X-RateLimit-Reset")
    try:
        reset_value = float(raw_reset)
    except (TypeError, ValueError):
        return None
    reset_at = reset_value / 1000.0 if reset_value > 1e11 else reset_value
    current = time.time() if now is None else now
    if not current < reset_at <= current + _MAX_CREDIBLE_FREE_TIER_RESET_SECONDS:
        return None
    return int(reset_at)


async def _read_completion_stream(
    response: httpx.Response,
    stream: ChatCompletionStreamAccumulator,
) -> None:
    """Feed a streamed completion into ``stream``.

    A transport drop re-raises unless the stream already settled: a finished
    answer is kept, and a reported upstream error keeps its own classification.
    The body is read to its end after ``[DONE]`` so the connection can be reused.
    """
    events = iter_sse_data(response)
    try:
        async for event_data in events:
            if not stream.done_seen:
                stream.feed(event_data)
    except httpx.TransportError:
        if not (stream.terminal or stream.failed):
            raise
        logger.warning(
            "OpenRouter stream dropped after %s; keeping it.",
            "the completion finished" if stream.terminal else "an upstream error was reported",
        )
    finally:
        await events.aclose()


def _stream_upstream(stream: ChatCompletionStreamAccumulator) -> Dict[str, str]:
    """The upstream host, request id and any reported error a stream carried so far."""
    return _reported_upstream(
        stream.error_body()
        if stream.failed
        else {"id": stream.response_id, "provider": stream.provider}
    )


class OpenRouterClient:
    """Client for OpenRouter API."""
    
    BASE_URL = "https://openrouter.ai/api/v1"
    DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"
    MAX_RETRIES = 3
    RETRY_DELAY = 2.0  # seconds
    RATE_LIMIT_COOLDOWN = 3600.0  # 1 hour in seconds
    AUTO_IGNORED_PROVIDERS = ("Venice",)
    HIGHEST_REASONING_EFFORT = "xhigh"
    REASONING_EFFORT_LEVELS = {"xhigh", "high", "medium", "low", "minimal", "none"}
    
    # Track rate-limited free models
    # Maps model_id -> timestamp when rate limit was hit
    _rate_limited_models: Dict[str, float] = {}
    _rate_limit_lock = asyncio.Lock()
    # Account-wide daily free-model window: reset epoch seconds while active.
    # Free-tier calls short-circuit until then instead of probing each model.
    _free_tier_resets_at: Optional[int] = None

    # App attribution for OpenRouter leaderboards
    # See: https://openrouter.ai/docs/app-attribution
    APP_URL = "https://intrafere.com/moto-autonomous-home-ai/"
    APP_TITLE = "MOTO Autonomous ASI"
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.client = build_provider_async_client(
            limits=httpx.Limits(
                max_keepalive_connections=20,
                max_connections=50,
                keepalive_expiry=30.0
            )
        )
    
    def _is_free_model(self, model: str) -> bool:
        """
        Check if a model is a free model (subject to rate limits).
        
        Free models are ':free' model IDs and the ``openrouter/free`` auto-selector.

        Args:
            model: Model identifier

        Returns:
            True if model is a free model, False otherwise
        """
        return is_openrouter_free_model(model)

    @classmethod
    def free_tier_resets_at(cls, *, now: Optional[float] = None) -> Optional[int]:
        """Return the active daily free-tier reset epoch, clearing an elapsed window."""
        resets_at = cls._free_tier_resets_at
        if resets_at is None:
            return None
        if resets_at <= int(time.time() if now is None else now):
            cls._free_tier_resets_at = None
            return None
        return resets_at

    @classmethod
    def clear_rate_limit_state(cls) -> None:
        """Forget per-model free cooldowns and the daily free-tier window."""
        cls._rate_limited_models.clear()
        cls._free_tier_resets_at = None

    async def _is_model_rate_limited(self, model: str) -> tuple[bool, Optional[float]]:
        """
        Check if a model is currently rate-limited.
        
        Args:
            model: Model identifier
            
        Returns:
            Tuple of (is_rate_limited, retry_after_timestamp)
            - is_rate_limited: True if model is rate-limited and cooldown hasn't elapsed
            - retry_after_timestamp: Timestamp when model can be retried (None if not rate-limited)
        """
        async with self._rate_limit_lock:
            if model not in self._rate_limited_models:
                return False, None
            
            rate_limit_time = self._rate_limited_models[model]
            current_time = time.time()
            elapsed = current_time - rate_limit_time
            
            # If 1 hour has passed, remove from rate limit tracking
            if elapsed >= self.RATE_LIMIT_COOLDOWN:
                del self._rate_limited_models[model]
                logger.info(f"OpenRouter rate limit cooldown elapsed for model: {model}")
                return False, None
            
            # Still rate-limited
            retry_after = rate_limit_time + self.RATE_LIMIT_COOLDOWN
            return True, retry_after
    
    async def _record_rate_limit(self, model: str) -> float:
        """
        Record that a model hit rate limit.
        
        Args:
            model: Model identifier
            
        Returns:
            Timestamp when model can be retried (current_time + 1 hour)
        """
        current_time = time.time()
        async with self._rate_limit_lock:
            self._rate_limited_models[model] = current_time
        
        retry_after = current_time + self.RATE_LIMIT_COOLDOWN
        logger.warning(
            f"OpenRouter free model rate limit hit: {model}. "
            f"Pausing requests for 1 hour (until {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(retry_after))})."
        )
        return retry_after
    
    def _get_headers(self) -> Dict[str, str]:
        """
        Get standard headers including app attribution for OpenRouter leaderboards.
        
        Returns:
            Dict with Authorization, Content-Type, HTTP-Referer, and X-Title headers
        """
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.APP_URL,
            "X-Title": self.APP_TITLE
        }

    async def get_current_api_key(self) -> Dict[str, Any]:
        """Validate this credential through OpenRouter's authenticated key endpoint."""
        response = await self.client.get(
            f"{self.BASE_URL}/key",
            headers=self._get_headers(),
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
            raise ValueError("OpenRouter returned an invalid API key response")
        return payload["data"]
    
    async def list_models(self, free_only: bool = False, raise_on_error: bool = False) -> List[Dict[str, Any]]:
        """
        List available models from OpenRouter.
        
        Args:
            free_only: If True, only return models with $0 pricing (both prompt and completion)
            raise_on_error: If True, re-raise exceptions instead of swallowing them and
                returning ``[]``. Callers that need to distinguish an invalid API key from
                a transient network/OpenRouter hiccup (e.g. the set-api-key validation
                endpoint) should pass ``True`` so they can surface an accurate error.
        
        Returns:
            List of model objects, each containing:
            - id: Model identifier
            - name: Display name
            - providers: List of available providers for the model (if available)
            - pricing: Pricing information
            - context_length: Max context window
            - etc.
        """
        try:
            response = await self.client.get(
                f"{self.BASE_URL}/models",
                headers=self._get_headers()
            )
            response.raise_for_status()
            data = response.json()
            models = data.get("data", [])
            _record_sampling_metadata(models)
            
            # Filter for free models if requested
            if free_only:
                filtered_models = []
                free_model_count = 0
                skipped_non_text = 0
                for model in models:
                    pricing = model.get("pricing", {})
                    prompt_price = pricing.get("prompt", "0")
                    completion_price = pricing.get("completion", "0")
                    
                    # Convert to float for comparison (handle string values)
                    try:
                        is_free = float(prompt_price) == 0.0 and float(completion_price) == 0.0
                        if is_free:
                            free_model_count += 1
                            if supports_text_chat_model(model):
                                filtered_models.append(model)
                            else:
                                skipped_non_text += 1
                    except (ValueError, TypeError):
                        # Skip models with invalid pricing data
                        continue
                
                logger.info(
                    "Filtered %s free text models out of %s free models (%s total%s)",
                    len(filtered_models),
                    free_model_count,
                    len(models),
                    f", skipped {skipped_non_text} non-text free models" if skipped_non_text else "",
                )
                return sorted(filtered_models, key=lambda m: m.get("name", m.get("id", "")))
            
            # Return all models sorted by name
            return sorted(models, key=lambda m: m.get("name", m.get("id", "")))
        except Exception as e:
            logger.error(f"Failed to list OpenRouter models: {e}")
            if raise_on_error:
                raise
            return []
    
    async def get_model_endpoints(self, model_id: str) -> List[Dict[str, Any]]:
        """
        Get available endpoint metadata for a specific OpenRouter model.

        Args:
            model_id: The OpenRouter model identifier (e.g., "anthropic/claude-3.5-sonnet")

        Returns:
            List of available endpoint dicts for the model. Each endpoint includes
            provider_name, context_length, max_completion_tokens, and
            max_prompt_tokens when available.
        """
        try:
            # Model ID format is "author/slug" (e.g., "anthropic/claude-3.5-sonnet")
            if "/" not in model_id:
                logger.warning(
                    "Invalid model ID format (expected 'author/slug'): %s",
                    redact_log_text(model_id, 160),
                )
                return []

            parts = model_id.split("/", 1)
            if len(parts) != 2:
                logger.warning("Could not parse model ID: %s", redact_log_text(model_id, 160))
                return []

            author, slug = parts

            url = f"{self.BASE_URL}/models/{author}/{slug}/endpoints"
            logger.debug("Fetching endpoints from: %s", redact_log_text(url, 240))

            response = await self.client.get(
                url,
                headers=self._get_headers()
            )

            if response.status_code == 404:
                logger.warning("Model %s not found in OpenRouter", redact_log_text(model_id, 160))
                return []

            response.raise_for_status()
            data = response.json()

            logger.debug(
                "OpenRouter endpoints API response for %s (cached)",
                redact_log_text(model_id, 160),
            )

            cleaned_endpoints: List[Dict[str, Any]] = []

            if isinstance(data, dict):
                endpoints_data = data.get("data", data)

                raw_endpoints = None
                if isinstance(endpoints_data, dict):
                    raw_endpoints = endpoints_data.get("endpoints")
                    if raw_endpoints is None and any(
                        key in endpoints_data for key in ("provider_name", "provider", "name", "id")
                    ):
                        raw_endpoints = [endpoints_data]
                elif isinstance(endpoints_data, list):
                    raw_endpoints = endpoints_data

                if isinstance(raw_endpoints, list):
                    for endpoint in raw_endpoints:
                        if not isinstance(endpoint, dict):
                            continue

                        status = endpoint.get("status", -1)
                        if status is None or status < 0:
                            provider_name = endpoint.get("provider_name", "unknown")
                            logger.debug(
                                "Filtering out unavailable provider %s (status=%s)",
                                redact_log_text(provider_name, 120),
                                status,
                            )
                            continue

                        provider_name = (
                            endpoint.get("provider_name") or
                            endpoint.get("provider") or
                            endpoint.get("name") or
                            endpoint.get("id")
                        )

                        cleaned_endpoints.append({
                            "provider_name": provider_name,
                            "context_length": endpoint.get("context_length"),
                            "max_completion_tokens": endpoint.get("max_completion_tokens"),
                            "max_prompt_tokens": endpoint.get("max_prompt_tokens"),
                            "supported_parameters": endpoint.get("supported_parameters", []),
                            "status": status,
                            "tag": endpoint.get("tag"),
                            "name": endpoint.get("name"),
                            "quantization": endpoint.get("quantization"),
                        })

            logger.debug(
                "Available endpoints for %s: %s",
                redact_log_text(model_id, 160),
                len(cleaned_endpoints),
            )
            return cleaned_endpoints

        except httpx.HTTPStatusError as e:
            logger.error(
                "HTTP error fetching endpoints for %s: %s",
                redact_log_text(model_id, 160),
                e.response.status_code,
            )
            return []
        except Exception as e:
            logger.error(
                "Failed to get endpoints for model %s: %s",
                redact_log_text(model_id, 160),
                redact_log_text(e, 240),
            )
            return []

    async def get_model_providers(self, model_id: str) -> List[str]:
        """
        Get available providers/endpoints for a specific model using OpenRouter's
        dedicated endpoints API.

        Args:
            model_id: The OpenRouter model identifier (e.g., "anthropic/claude-3.5-sonnet")

        Returns:
            List of provider names that offer this model.
            Returns empty list if model not found or no providers available.
        """
        endpoints = await self.get_model_endpoints(model_id)
        providers = {
            endpoint.get("provider_name")
            for endpoint in endpoints
            if isinstance(endpoint.get("provider_name"), str) and endpoint.get("provider_name")
        }
        unique_providers = sorted(providers)
        logger.debug(f"Available providers for {model_id}: {unique_providers}")
        return unique_providers
    
    async def generate_completion(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
        provider: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        allow_provider_auto_fallback: bool = False,
        retry_callback: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
        cache_scope: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate a completion using OpenRouter API with validation and retry.
        
        Args:
            model: OpenRouter model identifier
            messages: Chat messages
            temperature: Sampling temperature; None leaves the model's own default
            max_tokens: Maximum tokens to generate
            response_format: Optional response format constraints
            provider: Optional specific provider to use (None lets OpenRouter choose)
            reasoning_effort: Optional OpenRouter reasoning effort (auto/xhigh/high/medium/low/minimal/none).
            tools: Optional OpenAI-compatible tool schemas the model may call.
            tool_choice: Optional tool-choice directive (e.g. "auto", "none",
                or ``{"type": "function", "function": {"name": "..."}}``).
            cache_scope: Stable role/run identity for prompt-cache routing; only a
                one-way digest of it is sent.
            
        Returns:
            API response dict
            
        Raises:
            CreditExhaustionError: When credits are exhausted (402 error)
            ValueError: For other API errors
        """
        # No client-side cap on same-model calls: OpenRouter serves them in parallel, and
        # its own 429 throttling uses the shared retry and cooldown paths.
        return await self._execute_completion_request(
            model,
            messages,
            temperature,
            max_tokens,
            response_format,
            provider,
            reasoning_effort,
            tools=tools,
            tool_choice=tool_choice,
            allow_provider_auto_fallback=allow_provider_auto_fallback,
            retry_callback=retry_callback,
            cache_scope=cache_scope,
        )
    
    async def ensure_sampling_metadata(self) -> None:
        """Load per-model sampling metadata unless a recent model list already did.

        Concurrent callers share one load and wait for it at most
        ``SAMPLING_METADATA_TIMEOUT_SECONDS`` after it starts; past that they go
        ahead with whatever is known while it finishes in the background. Stale
        cached entries are refreshed in the background without waiting. A failed
        load is not retried for a few minutes. Run the load only on a client that
        outlives it: it is shared and keeps running after a caller is cancelled.
        """
        global _SAMPLING_METADATA_FETCH, _SAMPLING_METADATA_FETCH_STARTED_AT
        now = time.time()
        if now - _SAMPLING_METADATA_LOADED_AT < SAMPLING_METADATA_MAX_AGE_SECONDS:
            return
        if now - _SAMPLING_METADATA_FAILED_AT < SAMPLING_METADATA_RETRY_SECONDS:
            return
        loop = asyncio.get_running_loop()
        fetch = _SAMPLING_METADATA_FETCH
        if fetch is None or fetch.done() or fetch.get_loop() is not loop:
            fetch = loop.create_task(self._load_sampling_metadata())
            _SAMPLING_METADATA_FETCH = fetch
            _SAMPLING_METADATA_FETCH_STARTED_AT = now
        if _SAMPLING_METADATA and _SAMPLING_METADATA_LOADED_AT > 0:
            return  # only stale: keep using the cached entries meanwhile
        remaining = SAMPLING_METADATA_TIMEOUT_SECONDS - (now - _SAMPLING_METADATA_FETCH_STARTED_AT)
        if remaining <= 0:
            return
        try:
            await asyncio.wait_for(asyncio.shield(fetch), remaining)
        except asyncio.TimeoutError:
            logger.debug("OpenRouter sampling metadata still loading; continuing without it")

    async def _load_sampling_metadata(self) -> None:
        """Fetch the model list once, within a bounded time, for sampling metadata."""
        global _SAMPLING_METADATA_FAILED_AT
        try:
            response = await asyncio.wait_for(
                self.client.get(
                    f"{self.BASE_URL}/models",
                    headers=self._get_headers(),
                    timeout=httpx.Timeout(SAMPLING_METADATA_TIMEOUT_SECONDS),
                ),
                SAMPLING_METADATA_LOAD_LIMIT_SECONDS,
            )
            response.raise_for_status()
            data = await asyncio.to_thread(response.json)
            models = data.get("data", []) if isinstance(data, dict) else []
            if not _record_sampling_metadata(models):
                _SAMPLING_METADATA_FAILED_AT = time.time()
        except Exception as error:  # metadata only picks a temperature
            _SAMPLING_METADATA_FAILED_AT = time.time()
            logger.debug("OpenRouter sampling metadata unavailable: %s", type(error).__name__)

    @classmethod
    def reasoning_config(cls, reasoning_effort: Optional[str]) -> Optional[Dict[str, str]]:
        """
        Build OpenRouter's normalized reasoning config.

        ``auto`` intentionally means maximum reasoning for this app: OpenRouter
        maps the normalized effort field onto provider-specific reasoning knobs
        where supported and ignores unsupported parameters by default.
        """
        if reasoning_effort is None:
            return None

        effort = str(reasoning_effort).strip().lower()
        if not effort:
            return None
        if effort in {"auto", "max", "maximum", "highest"}:
            effort = cls.HIGHEST_REASONING_EFFORT
        elif effort in {"off", "disabled", "disable"}:
            effort = "none"

        if effort not in cls.REASONING_EFFORT_LEVELS:
            logger.warning("Unknown OpenRouter reasoning effort '%s'; defaulting to max", reasoning_effort)
            effort = cls.HIGHEST_REASONING_EFFORT

        return {"effort": effort}
    
    async def _execute_completion_request(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: Optional[float],
        max_tokens: Optional[int],
        response_format: Optional[Dict[str, str]],
        provider: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        allow_provider_auto_fallback: bool = False,
        retry_callback: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
        cache_scope: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute the actual completion request."""
        # Check if this model is currently rate-limited (for free models)
        if self._is_free_model(model):
            free_tier_resets_at = self.free_tier_resets_at()
            if free_tier_resets_at is not None:
                raise OpenRouterUsageLimitError(model=model, resets_at=free_tier_resets_at)
            is_limited, retry_after = await self._is_model_rate_limited(model)
            if is_limited:
                retry_after_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(retry_after))
                raise RateLimitError(
                    f"OpenRouter free model '{model}' is rate-limited. "
                    f"Retry after {retry_after_str} (1-hour cooldown).",
                    model=model,
                    retry_after=retry_after
                )
        
        # Calculate approximate token count for logging
        total_chars = sum(len(msg.get("content", "")) for msg in messages)
        approx_tokens = total_chars // 4
        
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
        }

        # No temperature leaves the model's own default in place. A set value is
        # left out for models whose published parameters exclude temperature.
        if temperature is not None and openrouter_sampling_metadata(model)[0] is not False:
            payload["temperature"] = temperature
        
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        else:
            logger.debug("No max_tokens supplied; letting OpenRouter/model defaults apply")
        
        if response_format:
            payload["response_format"] = response_format

        reasoning_config = self.reasoning_config(reasoning_effort)
        if reasoning_config:
            payload["reasoning"] = reasoning_config
        
        # OpenAI-compatible tool calling: pass tools + tool_choice straight
        # through to OpenRouter. A route known not to take tools is asked without
        # them, so the caller sees a response with no `tool_calls`.
        if tools and openrouter_offers_tools(model, provider):
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        
        # Add provider routing if specified
        provider_auto_fallback_from: Optional[str] = None
        if provider:
            payload["provider"] = {
                "order": [provider],
                "allow_fallbacks": False,
            }
            logger.debug(f"Using specific provider: {provider}")
        elif self.AUTO_IGNORED_PROVIDERS:
            payload["provider"] = {
                "ignore": list(self.AUTO_IGNORED_PROVIDERS),
            }
            logger.debug(f"Ignoring weak OpenRouter auto-routing providers: {self.AUTO_IGNORED_PROVIDERS}")
        
        apply_openrouter_prompt_cache(payload, cache_scope=cache_scope, pinned_host=provider)

        # NOTE: Stop sequences were removed because they caused premature truncation
        # with certain models (e.g., Grok 4.1). Models will now generate until max_tokens
        # or natural completion. The json_parser handles any trailing garbage/padding.
        
        # Retry logic for transient errors (but NOT credit exhaustion)
        async def wait_before_retry(
            attempt: int,
            reason: str,
            error_summary: str = "",
            upstream: Optional[Dict[str, str]] = None,
        ) -> None:
            delay = self.RETRY_DELAY * (attempt + 1)
            reported = upstream or {}
            # Host fields are structured route identity only; the pinned host
            # is "" under auto routing and survives an auto-fallback as its origin.
            retry_payload = {
                "provider": "openrouter",
                "provider_label": "OpenRouter",
                "model": model,
                "configured_host_provider": provider_auto_fallback_from or provider or "",
                "upstream_host_provider": reported.get("upstream_host", ""),
                "auto_fallback_from_host": provider_auto_fallback_from or "",
                "provider_request_id": reported.get("request_id", ""),
                "retry_attempt": attempt + 1,
                "max_attempts": self.MAX_RETRIES,
                "retry_after_seconds": delay,
                "reason": reason,
                "error_summary": sanitize_provider_error_text(
                    error_summary,
                    max_chars=1000,
                ),
            }
            if retry_callback is not None:
                await retry_callback(retry_payload)
            else:
                await assured_retry_wait(retry_payload, role_id="openrouter_direct")

        def current_route(upstream: Optional[Dict[str, str]] = None) -> ProviderRouteIdentity:
            reported = upstream or {}
            return ProviderRouteIdentity(
                provider="openrouter",
                model=model,
                host_provider=provider or "",
                upstream_host_provider=reported.get("upstream_host", ""),
                auto_fallback_from_host=provider_auto_fallback_from or "",
                provider_request_id=reported.get("request_id", ""),
            )

        def completed(data: Dict[str, Any]) -> Dict[str, Any]:
            if provider_auto_fallback_from:
                data["_moto_openrouter_provider_auto_fallback"] = {
                    "from_provider": provider_auto_fallback_from,
                }
            return data

        attempt_limit = self.MAX_RETRIES
        attempt = -1
        while attempt + 1 < attempt_limit:
            attempt += 1
            stream = ChatCompletionStreamAccumulator()
            try:
                # Streamed tokens and OpenRouter's keepalive comments keep a long
                # call alive. A non-streaming call has its 200 committed as soon as
                # the provider accepts it, so a later upstream timeout can only
                # arrive as an error-only body with no choices.
                async with self.client.stream(
                    "POST",
                    f"{self.BASE_URL}/chat/completions",
                    json=payload,
                    headers=self._get_headers(),
                ) as response:
                    streamed = response.status_code < 400 and is_event_stream(response)
                    if streamed:
                        await _read_completion_stream(response, stream)
                    else:
                        await response.aread()

                # Check for credit exhaustion (402 Payment Required)
                if response.status_code == 402:
                    error_text = sanitize_provider_error_text(response.text)
                    logger.error(
                        f"OpenRouter credit exhaustion detected (402): {error_text}"
                    )
                    if self._is_free_model(model):
                        from backend.shared.free_model_manager import free_model_manager
                        free_model_manager.mark_account_exhausted()
                    raise CreditExhaustionError(
                        f"OpenRouter credits exhausted for model '{model}'. "
                        f"Falling back to LM Studio."
                    )
                
                response.raise_for_status()
                if streamed:
                    if stream.terminal:
                        return completed(stream.result(model))
                    upstream = _stream_upstream(stream)
                    if stream.failed:
                        upstream_detail = _upstream_error_detail(upstream)
                        retry_reason = "invalid_response"
                        summary = (
                            "OpenRouter stream returned an error before the completion finished"
                            + (f" ({upstream_detail})." if upstream_detail else ".")
                        )
                        outcome = "returned an error before the completion finished"
                        cause: httpx.TransportError = httpx.ReadError(
                            "OpenRouter stream reported an upstream error",
                            request=response.request,
                        )
                    elif stream.malformed_chunks:
                        retry_reason = "invalid_response"
                        summary = "OpenRouter stream contained unreadable data, so part of the answer may be missing."
                        outcome = "contained unreadable data"
                        cause = httpx.ReadError(
                            "OpenRouter stream contained unreadable data",
                            request=response.request,
                        )
                    else:
                        retry_reason = "connection_error"
                        summary = "OpenRouter stream ended before the completion finished."
                        outcome = "ended before the completion finished"
                        cause = httpx.RemoteProtocolError(
                            "OpenRouter stream ended before the completion finished",
                            request=response.request,
                        )
                    logger.warning(
                        "OpenRouter stream did not complete for model %s (attempt %s/%s, "
                        "failed=%s, done=%s, chunks=%s, malformed=%s, upstream_host=%s, "
                        "upstream_code=%s).",
                        redact_log_text(model, 160),
                        attempt + 1,
                        self.MAX_RETRIES,
                        stream.failed,
                        stream.done_seen,
                        stream.valid_chunks,
                        stream.malformed_chunks,
                        upstream["upstream_host"] or "unreported",
                        upstream["upstream_error_code"] or "none",
                    )
                    if attempt < self.MAX_RETRIES - 1:
                        await wait_before_retry(attempt, retry_reason, summary, upstream)
                        continue
                    raise ProviderRouteError(
                        f"OpenRouter stream {outcome} after {self.MAX_RETRIES} attempts.",
                        route=current_route(upstream),
                        cause=cause,
                    )
                try:
                    data = response.json()
                    choices = data.get("choices") if isinstance(data, dict) else None
                    if not isinstance(choices, list) or not choices:
                        response_keys = (
                            sorted(str(key) for key in data.keys())[:12]
                            if isinstance(data, dict)
                            else []
                        )
                        upstream = _reported_upstream(data)
                        logger.warning(
                            "OpenRouter returned a successful JSON response without choices "
                            "for model %s (attempt %s/%s, response_type=%s, keys=%s, "
                            "upstream_host=%s, upstream_code=%s).",
                            redact_log_text(model, 160),
                            attempt + 1,
                            self.MAX_RETRIES,
                            type(data).__name__,
                            response_keys,
                            upstream["upstream_host"] or "unreported",
                            upstream["upstream_error_code"] or "none",
                        )
                        if attempt < self.MAX_RETRIES - 1:
                            upstream_detail = _upstream_error_detail(upstream)
                            await wait_before_retry(
                                attempt,
                                "invalid_response",
                                (
                                    "OpenRouter returned a successful response without "
                                    f"completion choices ({upstream_detail})."
                                    if upstream_detail
                                    else "OpenRouter returned a successful response "
                                    "without completion choices."
                                ),
                                upstream,
                            )
                            continue
                        raise ProviderRouteError(
                            "OpenRouter returned no completion choices after "
                            f"{self.MAX_RETRIES} attempts.",
                            route=current_route(upstream),
                            cause=httpx.ReadError(
                                "OpenRouter upstream response omitted completion choices",
                                request=response.request,
                            ),
                        )
                    return completed(data)
                except (json.JSONDecodeError, ValueError) as json_err:
                    # OpenRouter returned 2xx but body is not valid JSON.
                    # This is typically a gateway/CDN error page, truncated stream,
                    # or other transport-level failure — NOT a context-size problem.
                    body_text = ""
                    try:
                        body_text = response.text or ""
                    except Exception:
                        body_text = ""
                    body_preview = sanitize_provider_error_text(body_text)
                    content_type = response.headers.get("content-type", "") if hasattr(response, "headers") else ""
                    logger.error(
                        f"OpenRouter returned non-JSON body (status={response.status_code}, "
                        f"content_type={content_type!r}, body_len={len(body_text)}, "
                        f"parse_error={json_err}). Body preview: {body_preview!r}"
                    )
                    # Retry on transient malformed responses
                    if attempt < self.MAX_RETRIES - 1:
                        await wait_before_retry(
                            attempt,
                            "invalid_response",
                            body_preview or (
                                f"OpenRouter returned a non-JSON response "
                                f"(HTTP {response.status_code}, content type {content_type or 'unknown'})."
                            ),
                        )
                        continue
                    raise OpenRouterInvalidResponseError(
                        f"OpenRouter returned non-JSON body after {self.MAX_RETRIES} attempts "
                        f"(status={response.status_code}, content_type={content_type!r}): {json_err}",
                        status_code=response.status_code,
                        content_type=content_type,
                        body_preview=body_preview,
                    )
                
            except CreditExhaustionError:
                # Don't retry credit exhaustion - propagate immediately
                raise
            
            except OpenRouterPrivacyPolicyError:
                # Don't retry privacy policy errors - propagate immediately
                raise

            except OpenRouterInvalidResponseError:
                # Already handled/retried above; propagate cleanly so callers can
                # distinguish transport failures from real context overflows.
                raise
                
            except httpx.HTTPStatusError as e:
                error_detail = sanitize_provider_error_text(e.response.text if hasattr(e.response, 'text') else str(e))
                error_detail_lower = error_detail.lower()
                error_json = _safe_error_json(e.response)
                upstream = _reported_upstream(error_json)

                # Check for rate limit (429 Too Many Requests)
                if e.response.status_code == 429:
                    if self._is_free_model(model):
                        daily_reset_at = _free_tier_daily_reset_at(
                            e.response, error_json, error_detail
                        )
                        if daily_reset_at is not None:
                            # Account-wide: one provider cooldown until the
                            # reported reset, not a per-model hour.
                            type(self)._free_tier_resets_at = daily_reset_at
                            logger.error(
                                "OpenRouter daily free-model limit reached (429) on '%s'; "
                                "free-tier calls pause until %s.",
                                redact_log_text(model, 160),
                                time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(daily_reset_at)),
                            )
                            raise OpenRouterUsageLimitError(
                                model=model,
                                resets_at=daily_reset_at,
                            )
                        retry_after = await self._record_rate_limit(model)
                        retry_after_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(retry_after))
                        logger.error(
                            f"OpenRouter rate limit detected (429) for free model '{model}': {error_detail}"
                        )
                        raise RateLimitError(
                            f"OpenRouter free model '{model}' hit rate limit. "
                            f"Pausing for 1 hour. Retry after {retry_after_str}.",
                            model=model,
                            retry_after=retry_after
                        )
                    else:
                        # Paid model hit rate limit - treat as transient error
                        logger.warning(f"OpenRouter rate limit (429) for paid model '{model}': {error_detail}")
                        if attempt < self.MAX_RETRIES - 1:
                            await wait_before_retry(
                                attempt,
                                "rate_limited",
                                error_detail,
                                upstream,
                            )
                            continue
                        raise OpenRouterRateLimitedError(
                            model=model,
                            detail=error_detail,
                        ) from e
                
                # Check for rate limit keywords in error message
                if any(keyword in error_detail.lower() for keyword in ["rate limit", "too many requests", "rate_limit"]):
                    if self._is_free_model(model):
                        retry_after = await self._record_rate_limit(model)
                        retry_after_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(retry_after))
                        logger.error(
                            f"OpenRouter rate limit detected in error message for free model '{model}': {error_detail}"
                        )
                        raise RateLimitError(
                            f"OpenRouter free model '{model}' hit rate limit. "
                            f"Pausing for 1 hour. Retry after {retry_after_str}.",
                            model=model,
                            retry_after=retry_after
                        )
                
                # Check for privacy policy error (404 with specific message)
                # This occurs when user's OpenRouter privacy settings block free models
                if e.response.status_code == 404 and "data policy" in error_detail_lower:
                    logger.error(
                        f"OpenRouter privacy policy error detected (404): {error_detail}"
                    )
                    raise OpenRouterPrivacyPolicyError(
                        f"OpenRouter privacy settings are blocking access to free models. "
                        f"Please visit https://openrouter.ai/settings/privacy and enable "
                        f"the option to allow your data to be used for model training. "
                        f"Free models on OpenRouter require this setting to be enabled."
                    )

                if (
                    e.response.status_code == 404
                    and payload.get("tools")
                    and "no endpoints found" in error_detail_lower
                    and "tool" in error_detail_lower
                ):
                    # Only tool calling is missing: keep the user's model and host and
                    # answer without tools instead of rerouting to another host.
                    _TOOLS_REFUSED_AT[(model, provider or "")] = time.monotonic()
                    payload.pop("tools", None)
                    payload.pop("tool_choice", None)
                    logger.warning(
                        "OpenRouter has no tool-calling endpoint for model %s; continuing without tools.",
                        redact_log_text(model, 160),
                    )
                    # The retry without tools never spends the last attempt.
                    if attempt == attempt_limit - 1:
                        attempt_limit += 1
                    continue

                if e.response.status_code == 404 and "no endpoints found" in error_detail_lower:
                    if provider and allow_provider_auto_fallback and provider_auto_fallback_from is None:
                        provider_auto_fallback_from = provider
                        provider = None
                        if self.AUTO_IGNORED_PROVIDERS:
                            payload["provider"] = {
                                "ignore": list(self.AUTO_IGNORED_PROVIDERS),
                            }
                        else:
                            payload.pop("provider", None)
                        logger.warning(
                            "OpenRouter provider %s has no endpoint for model %s; retrying once with auto-routing.",
                            redact_log_text(provider_auto_fallback_from, 120),
                            redact_log_text(model, 160),
                        )
                        # The one-time auto-routing retry never spends the last attempt.
                        if attempt == attempt_limit - 1:
                            attempt_limit += 1
                        continue
                    raise OpenRouterNoEndpointsError(
                        model=model,
                        provider=provider,
                        detail=error_detail,
                    )

                # OpenRouter may surface an intermittent upstream host failure as a
                # generic 404 even though the model and route remain valid. Treat only
                # that opaque provider-generated shape as transient; explicit
                # privacy/no-endpoint/model errors retain their dedicated hard paths.
                opaque_upstream_404 = False
                if e.response.status_code == 404:
                    error_payload = error_json.get("error", {})
                    metadata = (
                        error_payload.get("metadata", {})
                        if isinstance(error_payload, dict)
                        else {}
                    )
                    opaque_upstream_404 = (
                        isinstance(error_payload, dict)
                        and str(error_payload.get("message", "")).strip().lower()
                        == "provider returned error"
                        and isinstance(metadata, dict)
                        and not str(metadata.get("raw", "") or "").strip()
                        and bool(str(metadata.get("provider_name", "") or "").strip())
                    )
                if opaque_upstream_404:
                    logger.warning(
                        "OpenRouter upstream provider returned an opaque 404 for model %s "
                        "(attempt %s/%s).",
                        redact_log_text(model, 160),
                        attempt + 1,
                        self.MAX_RETRIES,
                    )
                    if attempt < self.MAX_RETRIES - 1:
                        await wait_before_retry(
                            attempt,
                            "upstream_provider_error",
                            (
                                "OpenRouter upstream provider returned an opaque HTTP 404"
                                + (
                                    f" ({metadata.get('provider_name')})"
                                    if metadata.get("provider_name")
                                    else ""
                                )
                            ),
                            upstream,
                        )
                        continue
                    raise ProviderRouteError(
                        "OpenRouter upstream provider temporarily could not serve the request.",
                        route=current_route(upstream),
                        cause=httpx.ReadError(
                            "OpenRouter upstream provider returned an opaque 404",
                            request=e.request,
                        ),
                    ) from e
                
                # Check for credit/key-limit-related errors in message
                if any(keyword in error_detail_lower for keyword in ["credit", "insufficient", "balance", "quota", "key limit", "limit exceeded"]):
                    logger.error(f"OpenRouter credit/key exhaustion detected in error message: {error_detail}")
                    raise CreditExhaustionError(
                        f"OpenRouter credits exhausted for model '{model}'. "
                        f"Falling back to LM Studio."
                    )

                route = current_route(upstream)
                if any(
                    marker in error_detail_lower
                    for marker in (
                        "context_length_exceeded",
                        "context length exceeded",
                        "exceeds the context window",
                        "maximum context size",
                        "input exceeds",
                        "request too large",
                        "prompt is too long",
                    )
                ):
                    raise ProviderContextLengthError(
                        "OpenRouter rejected the request because its input exceeded the provider context limit.",
                        route=route,
                        cause=e,
                        required_tokens=approx_tokens,
                    ) from e
                
                logger.error(
                    f"OpenRouter HTTP {e.response.status_code} error (attempt {attempt + 1}/{self.MAX_RETRIES}): "
                    f"model={model}, approx_tokens={approx_tokens}, error={error_detail}"
                )
                
                # Retry on transient errors
                if attempt < self.MAX_RETRIES - 1:
                    await wait_before_retry(attempt, "http_error", error_detail, upstream)
                    continue
                
                raise ProviderRouteError(
                    f"OpenRouter API error: {error_detail}",
                    route=route,
                    cause=e,
                ) from e
                
            except (
                httpx.ConnectError,
                httpx.RemoteProtocolError,
                httpx.ReadError,
                httpx.TimeoutException,
            ) as e:
                # Use repr(e) to get detailed exception info even if str(e) is empty
                error_type = type(e).__name__
                error_detail = repr(e) if not str(e) else str(e)
                # A mid-stream drop still names the host and request id already streamed.
                upstream = _stream_upstream(stream)
                logger.warning(
                    f"OpenRouter connection error for model '{model}' (attempt {attempt + 1}/{self.MAX_RETRIES}): "
                    f"[{error_type}] {error_detail}"
                )
                if attempt < self.MAX_RETRIES - 1:
                    await wait_before_retry(
                        attempt,
                        "connection_error",
                        f"[{error_type}] {error_detail}",
                        upstream,
                    )
                    continue
                raise ProviderRouteError(
                    f"OpenRouter connection failed after {self.MAX_RETRIES} attempts: [{error_type}] {error_detail}",
                    route=current_route(upstream),
                    cause=e,
                ) from e
                
            except Exception as e:
                logger.error(f"OpenRouter unexpected error: {e}")
                raise
        
        raise RuntimeError("OpenRouter completion generation failed after all retries")
    
    async def get_embeddings(self, texts: List[str], model: str = None) -> List[List[float]]:
        """
        Get embeddings using OpenRouter API.
        
        Args:
            texts: List of texts to embed
            model: Embedding model (default: DEFAULT_EMBEDDING_MODEL)
        
        Returns:
            List of embedding vectors
            
        Raises:
            CreditExhaustionError: When credits are exhausted (402 error)
            RateLimitError: When free model hits rate limit
            ValueError: For other API errors
        """
        if not texts:
            return []
        
        embedding_model = model or self.DEFAULT_EMBEDDING_MODEL
        
        # Check if embedding model is rate-limited (for free models)
        if self._is_free_model(embedding_model):
            is_limited, retry_after = await self._is_model_rate_limited(embedding_model)
            if is_limited:
                retry_after_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(retry_after))
                raise RateLimitError(
                    f"OpenRouter free embedding model '{embedding_model}' is rate-limited. "
                    f"Retry after {retry_after_str} (1-hour cooldown).",
                    model=embedding_model,
                    retry_after=retry_after
                )
        
        payload = {
            "model": embedding_model,
            "input": texts
        }
        
        try:
            response = await self.client.post(
                f"{self.BASE_URL}/embeddings",
                json=payload,
                headers=self._get_headers()
            )
            
            # Check for credit exhaustion (402 Payment Required)
            if response.status_code == 402:
                error_text = sanitize_provider_error_text(response.text)
                logger.error(f"OpenRouter credit exhaustion for embeddings (402): {error_text}")
                raise CreditExhaustionError("OpenRouter credits exhausted for embeddings")
            
            response.raise_for_status()
            try:
                data = response.json()
            except (json.JSONDecodeError, ValueError) as json_err:
                body_text = ""
                try:
                    body_text = response.text or ""
                except Exception:
                    body_text = ""
                body_preview = sanitize_provider_error_text(body_text)
                content_type = response.headers.get("content-type", "") if hasattr(response, "headers") else ""
                logger.error(
                    f"OpenRouter embeddings returned non-JSON body (status={response.status_code}, "
                    f"content_type={content_type!r}, body_len={len(body_text)}, "
                    f"parse_error={json_err}). Body preview: {body_preview!r}"
                )
                raise OpenRouterInvalidResponseError(
                    f"OpenRouter embeddings returned non-JSON body "
                    f"(status={response.status_code}, content_type={content_type!r}): {json_err}",
                    status_code=response.status_code,
                    content_type=content_type,
                    body_preview=body_preview,
                )
            
            # Extract embeddings in order
            embeddings = [
                item["embedding"]
                for item in sorted(data["data"], key=lambda x: x["index"])
            ]
            
            logger.debug(f"OpenRouter embeddings: {len(texts)} texts embedded with {embedding_model}")
            return embeddings
            
        except CreditExhaustionError:
            raise
        
        except OpenRouterPrivacyPolicyError:
            # Don't retry privacy policy errors - propagate immediately
            raise
        
        except httpx.HTTPStatusError as e:
            error_detail = sanitize_provider_error_text(e.response.text if hasattr(e.response, 'text') else str(e))
            
            # Check for rate limit (429 Too Many Requests)
            if e.response.status_code == 429:
                if self._is_free_model(embedding_model):
                    retry_after = await self._record_rate_limit(embedding_model)
                    retry_after_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(retry_after))
                    logger.error(
                        f"OpenRouter rate limit detected (429) for free embedding model '{embedding_model}': {error_detail}"
                    )
                    raise RateLimitError(
                        f"OpenRouter free embedding model '{embedding_model}' hit rate limit. "
                        f"Pausing for 1 hour. Retry after {retry_after_str}.",
                        model=embedding_model,
                        retry_after=retry_after
                    )
            
            # Check for rate limit keywords in error message
            if any(keyword in error_detail.lower() for keyword in ["rate limit", "too many requests", "rate_limit"]):
                if self._is_free_model(embedding_model):
                    retry_after = await self._record_rate_limit(embedding_model)
                    retry_after_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(retry_after))
                    logger.error(
                        f"OpenRouter rate limit detected in error message for free embedding model '{embedding_model}': {error_detail}"
                    )
                    raise RateLimitError(
                        f"OpenRouter free embedding model '{embedding_model}' hit rate limit. "
                        f"Pausing for 1 hour. Retry after {retry_after_str}.",
                        model=embedding_model,
                        retry_after=retry_after
                    )
            
            # Check for privacy policy error (404 with specific message)
            if e.response.status_code == 404 and "data policy" in error_detail.lower():
                logger.error(f"OpenRouter privacy policy error for embeddings (404): {error_detail}")
                raise OpenRouterPrivacyPolicyError(
                    f"OpenRouter privacy settings are blocking access to free embedding models. "
                    f"Please visit https://openrouter.ai/settings/privacy and enable "
                    f"the option to allow your data to be used for model training."
                )
            
            # Check for credit/key-limit-related errors in message
            if any(keyword in error_detail.lower() for keyword in ["credit", "insufficient", "balance", "quota", "key limit", "limit exceeded"]):
                logger.error(f"OpenRouter credit/key exhaustion in embedding error: {error_detail}")
                raise CreditExhaustionError("OpenRouter credits exhausted for embeddings")
            
            logger.error(f"OpenRouter embedding HTTP error: {error_detail}")
            raise ValueError(f"OpenRouter embedding API error: {error_detail}")
        except Exception as e:
            logger.error(f"OpenRouter embedding error: {e}")
            raise
    
    def get_rate_limited_models(self) -> Dict[str, float]:
        """
        Get a snapshot of currently rate-limited models.
        
        Returns:
            Dict mapping model_id to timestamp when rate limit was recorded.
            Expired entries (past cooldown) are NOT filtered here for thread safety;
            callers should check against RATE_LIMIT_COOLDOWN.
        """
        return dict(self._rate_limited_models)
    
    async def close(self):
        """Close the HTTP client and cleanup resources."""
        try:
            await self.client.aclose()
            logger.info("OpenRouter client closed successfully")
        except Exception as e:
            logger.error(f"Error closing OpenRouter client: {e}")


def openrouter_free_tier_resets_at() -> Optional[int]:
    """Return the active daily free-tier reset epoch shared by every OpenRouter client."""
    return OpenRouterClient.free_tier_resets_at()


class OpenRouterInvalidResponseError(ValueError):
    """
    Raised when OpenRouter returns a non-JSON (or otherwise malformed) response body
    on a 2xx status. This typically indicates an upstream proxy/CDN error page,
    a truncated stream, or a transient gateway failure rather than a real
    context-window / prompt-size problem.

    Inherits from ValueError so that existing ``except ValueError`` handlers in
    the submitter chain continue to propagate transport failures correctly
    (rather than accidentally swallowing them via a broad ``except Exception:
    return None`` further up the call stack).

    Attributes:
        status_code: HTTP status code returned by OpenRouter
        content_type: Content-Type header (if any)
        body_preview: First ~500 chars of the response body, for diagnostics
    """
    def __init__(self, message: str, status_code: int, content_type: str, body_preview: str):
        super().__init__(message)
        self.status_code = status_code
        self.content_type = content_type
        self.body_preview = body_preview


class CreditExhaustionError(Exception):
    """Raised when OpenRouter credits are exhausted."""
    pass


class OpenRouterPrivacyPolicyError(Exception):
    """
    Raised when OpenRouter returns 404 due to privacy policy restrictions.
    
    This occurs when the user's OpenRouter account has privacy settings that
    block access to free models that require data sharing for training.
    
    Solution: User must go to https://openrouter.ai/settings/privacy and
    enable the option to allow data to be used for model training.
    """
    pass


class OpenRouterNoEndpointsError(ValueError):
    """Raised when OpenRouter has no callable endpoint for a model/provider pair."""

    def __init__(self, *, model: str, provider: Optional[str], detail: str):
        provider_text = f" via provider '{provider}'" if provider else ""
        super().__init__(
            f"OpenRouter has no available endpoint for model '{model}'{provider_text}. "
            "Set Host Provider to Auto or choose a currently available host provider."
        )
        self.model = model
        self.provider = provider
        self.detail = detail


class RateLimitError(Exception):
    """
    Raised when OpenRouter free model hits rate limit (429 or rate limit message).
    
    Free models have usage limits and require a cooldown period (typically 1 hour)
    before requests can resume. This error indicates the model should not be
    called again until the cooldown period elapses.
    
    Attributes:
        model: Model identifier that hit rate limit
        retry_after: Timestamp (Unix epoch) when model can be retried
    """
    def __init__(self, message: str, model: str, retry_after: float):
        super().__init__(message)
        self.model = model
        self.retry_after = retry_after


class OpenRouterUsageLimitError(RateLimitError):
    """OpenRouter's account-wide daily free-model limit, with a credible reset.

    A ``RateLimitError`` so existing rate-limit handlers stay safe, but it names
    the whole free tier (every ``:free`` model and ``openrouter/free``), so the
    manager routes it into the provider-wide stop-aware cooldown instead of
    per-model rotation. Attributes match the shared timed-cooldown contract.
    """

    # The cooldown is keyed on OpenRouter; only free-tier routes consult it.
    provider = "openrouter"
    provider_label = OPENROUTER_FREE_TIER_LABEL
    plan_type = ""

    def __init__(self, *, model: str, resets_at: int):
        self.resets_at = int(resets_at)
        super().__init__(
            "OpenRouter daily free-model limit reached; "
            f"resets in {self.resets_in_seconds} seconds.",
            model=model,
            retry_after=float(self.resets_at),
        )

    @property
    def resets_in_seconds(self) -> int:
        return max(1, self.resets_at - int(time.time()))


class OpenRouterRateLimitedError(Exception):
    """A paid OpenRouter route stayed throttled (HTTP 429) after adapter retries.

    Typed so the workflow retries it as a transient provider failure; it is
    never a ``ValueError`` that role code could record as a semantic rejection.
    """

    def __init__(self, *, model: str, detail: str):
        self.model = model
        self.detail = sanitize_provider_error_text(detail)
        self.safe_message = (
            "OpenRouter rate limit (HTTP 429) persisted after retries"
            + (f": {self.detail}" if self.detail else ".")
        )
        super().__init__(
            f"OpenRouter rate limit (HTTP 429) persisted after retries for model '{model}'."
        )


class FreeModelExhaustedError(Exception):
    """
    Raised when all free model options are exhausted (looping + auto-selector + fallback).

    The keyword arguments are structured route identity for Live Activity only;
    they never become part of the exception text.
    """
    def __init__(
        self,
        message: str,
        *,
        role_id: str = "",
        model: str = "",
        provider: str = "",
        route_kind: str = "",
        task_id: str = "",
        configured_host_provider: Optional[str] = None,
    ):
        self.role_id = role_id
        self.model = model
        self.provider = provider
        self.route_kind = route_kind
        self.task_id = task_id
        self.configured_host_provider = configured_host_provider
        super().__init__(message)

