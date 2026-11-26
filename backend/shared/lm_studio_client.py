"""
LM Studio HTTP API client for generating completions and embeddings.

TEMPERATURE POLICY: All completions use temperature=0.0 (deterministic generation) by default.
The system's evolving context provides sufficient diversity through:
- Growing aggregator/compiler databases
- Rejection feedback loops
- Cyclic RAG chunk sizes (256→512→768→1024 for submitters)
- Completion reviews and cleanup cycles

Deterministic generation ensures reproducible results, consistent JSON formatting,
and stable validation decisions across long research sessions.
"""
import httpx
import asyncio
import time
import re
from pathlib import Path
from datetime import datetime
from typing import Awaitable, Callable, List, Dict, Any, Optional, Tuple
from backend.shared.config import rag_config, system_config
from backend.shared.log_redaction import redact_log_text
from backend.shared.provider_errors import (
    ProviderContextLengthError,
    ProviderRouteError,
    ProviderRouteIdentity,
)
from backend.shared.provider_http import build_provider_async_client
from backend.shared.provider_recovery.runtime import assured_retry_wait
import logging

logger = logging.getLogger(__name__)

# Ensure instance-scoped logs directory exists
Path(system_config.logs_dir).mkdir(parents=True, exist_ok=True)


def _sanitize_lm_studio_error_text(value: Any, max_chars: int = 500) -> str:
    """Return a bounded LM Studio diagnostic without echoed prompts or secrets."""
    text = str(value or "")
    text = re.sub(r"(Bearer\s+)[A-Za-z0-9._~+\-/=]+", r"\1[redacted]", text, flags=re.IGNORECASE)
    text = re.sub(r'("api[_-]?key"\s*:\s*)"[^"]*"', r'\1"[redacted]"', text, flags=re.IGNORECASE)
    text = re.sub(r'("messages"\s*:\s*)\[[\s\S]*?\]', r'\1[redacted]', text, flags=re.IGNORECASE)
    text = re.sub(r'("prompt"\s*:\s*)"[\s\S]*?"', r'\1"[redacted]"', text, flags=re.IGNORECASE)
    return redact_log_text(text, max_chars)


class LMStudioClient:
    """Client for LM Studio API."""
    ROUTING_METADATA_KEY = "_moto_lm_studio_routing"
    INSTANCE_REGISTRY_TTL_SECONDS = 5.0
    _NUMERIC_INSTANCE_SUFFIX_RE = re.compile(r"^(?P<base>.+):(?P<instance>\d+)$")
    
    # Embedding performance settings
    EMBEDDING_BATCH_SIZE = 100  # Process embeddings in batches of 100
    EMBEDDING_TIMEOUT = None  # No timeout - continuous runtime
    MAX_RETRIES = 1  # Fail fast when LM Studio unavailable (OpenRouter fallback)
    RETRY_DELAY = 0.5  # seconds; doubles per retry when a caller asks for more attempts
    MAX_EMBEDDING_RETRY_DELAY = 15.0  # seconds
    
    # Rate limiting semaphores
    _embedding_semaphore = asyncio.Semaphore(2)  # Max 2 concurrent embedding requests
    _model_semaphores: Dict[str, asyncio.Semaphore] = {}  # Per-model semaphores for chat completions
    _semaphore_lock = asyncio.Lock()  # Thread-safe dictionary access
    
    # Model configuration cache
    _model_configs: Dict[str, Dict[str, Any]] = {}
    _config_lock = asyncio.Lock()
    
    def __init__(self, base_url: str = None):
        self.base_url = base_url or rag_config.lm_studio_base_url
        # Optimized HTTP client with connection pooling
        self.client = build_provider_async_client(
            limits=httpx.Limits(
                max_keepalive_connections=20,  # Connection pool
                max_connections=50,
                keepalive_expiry=30.0
            )
        )
        self._loaded_instance_groups: Dict[str, List[str]] = {}
        self._loaded_instance_cache_at = 0.0
        self._instance_registry_lock = asyncio.Lock()
        self._inflight_by_model: Dict[str, int] = {}
        self._inflight_lock = asyncio.Lock()

    @classmethod
    def split_numeric_instance_suffix(cls, model: str) -> Tuple[str, Optional[int]]:
        """Split LM Studio's final numeric `:#` instance suffix, if present."""
        model_id = (model or "").strip()
        match = cls._NUMERIC_INSTANCE_SUFFIX_RE.match(model_id)
        if not match:
            return model_id, None
        return match.group("base"), int(match.group("instance"))

    @classmethod
    def normalize_instance_base(cls, model: str) -> str:
        """Return the same-base model key used to group LM Studio sibling instances."""
        base, _ = cls.split_numeric_instance_suffix(model)
        return base

    @classmethod
    def has_numeric_instance_suffix(cls, model: str) -> bool:
        """Return True only for LM Studio-style numeric instance IDs like `model:2`."""
        _, instance = cls.split_numeric_instance_suffix(model)
        return instance is not None

    @classmethod
    def build_instance_groups(cls, loaded_models: List[str]) -> Dict[str, List[str]]:
        """Group loaded LM Studio model IDs by same-base instance family."""
        groups: Dict[str, List[str]] = {}
        for model in loaded_models or []:
            model_id = (model or "").strip()
            if not model_id:
                continue
            base = cls.normalize_instance_base(model_id)
            groups.setdefault(base, []).append(model_id)

        for base, models in groups.items():
            groups[base] = sorted(
                dict.fromkeys(models),
                key=lambda item: (
                    cls.split_numeric_instance_suffix(item)[1]
                    if cls.split_numeric_instance_suffix(item)[1] is not None
                    else 0,
                    item,
                ),
            )
        return groups

    @classmethod
    def get_sibling_instances_from_loaded(cls, model: str, loaded_models: List[str]) -> List[str]:
        """Return same-base loaded instances for a requested model."""
        base = cls.normalize_instance_base(model)
        siblings = cls.build_instance_groups(loaded_models).get(base, [])
        if len(siblings) < 2:
            return []
        if not any(cls.has_numeric_instance_suffix(candidate) for candidate in siblings):
            return []
        return siblings

    @classmethod
    def count_sibling_instances_from_loaded(cls, model: str, loaded_models: List[str]) -> int:
        """Count same-base loaded LM Studio instances for scheduler decisions."""
        return len(cls.get_sibling_instances_from_loaded(model, loaded_models))
    
    async def _get_model_semaphore(self, model: str) -> asyncio.Semaphore:
        """
        Get or create semaphore for a specific model.
        Each model gets its own semaphore to bound concurrent requests.
        Different models can run in parallel.
        
        Args:
            model: Model name/identifier
            
        Returns:
            Semaphore for this specific model
        """
        async with self._semaphore_lock:
            if model not in self._model_semaphores:
                limit = max(1, int(system_config.max_model_concurrency_per_model or 1))
                self._model_semaphores[model] = asyncio.Semaphore(limit)
                logger.debug(
                    "Created semaphore for model: %s (limit=%s)",
                    redact_log_text(model, 160),
                    limit,
                )
            return self._model_semaphores[model]
    
    async def list_models(self) -> List[Dict[str, Any]]:
        """List available models from LM Studio."""
        try:
            response = await self.client.get(f"{self.base_url}/v1/models")
            response.raise_for_status()
            data = response.json()
            return data.get("data", [])
        except Exception as e:
            logger.debug("Failed to list LM Studio models: %s", redact_log_text(e, 240))
            return []
    
    async def get_loaded_models(self) -> List[str]:
        """
        Get list of currently LOADED models with their instance IDs.
        
        Returns model IDs as they appear at runtime (e.g., 'openai/gpt-oss-20b:2').
        This is different from list_models() which returns downloaded model names.
        
        Uses 'lms ps' command to get accurate loaded model list with instance IDs.
        
        Returns:
            List of loaded model IDs with instance suffixes
        """
        try:
            # Use 'lms ps' to get loaded models with instance IDs (NON-BLOCKING)
            process = await asyncio.create_subprocess_exec(
                "lms", "ps",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=10
                )
            except asyncio.TimeoutError:
                logger.warning("'lms ps' timed out after 10s")
                process.kill()
                await process.wait()
                return []
            
            result_stdout = stdout.decode() if stdout else ""
            result_stderr = stderr.decode(errors="replace").strip() if stderr else ""
            result_returncode = process.returncode

            if result_returncode == 0:
                # Exit code 0 means success. Empty stdout simply means no models
                # are loaded — that is a normal state, not an error.
                models: List[str] = []
                if result_stdout:
                    for line in result_stdout.strip().split('\n'):
                        # Skip headers, separators, and empty lines
                        if not line or line.startswith('-') or line.startswith('ID') or line.startswith('Model'):
                            continue
                        # Extract model ID (first column)
                        parts = line.strip().split()
                        if parts:
                            models.append(parts[0])
                logger.debug(f"Loaded models from 'lms ps': {models}")
                return models
            else:
                if result_stderr:
                    logger.warning(
                        f"'lms ps' returned non-zero code {result_returncode}: {result_stderr}"
                    )
                else:
                    logger.warning(f"'lms ps' returned non-zero code {result_returncode}")
                return []
                
        except FileNotFoundError:
            logger.error("'lms' command not found in PATH")
            return []
        except Exception as e:
            logger.error(f"Failed to get loaded models: {e}")
            return []

    async def get_loaded_instance_groups(self, force_refresh: bool = False) -> Dict[str, List[str]]:
        """Return cached same-base groups for loaded LM Studio instances."""
        now = time.monotonic()
        async with self._instance_registry_lock:
            cache_is_fresh = (
                not force_refresh
                and self._loaded_instance_cache_at > 0
                and now - self._loaded_instance_cache_at < self.INSTANCE_REGISTRY_TTL_SECONDS
            )
            if cache_is_fresh:
                return {base: list(models) for base, models in self._loaded_instance_groups.items()}

            try:
                loaded_models = await self.get_loaded_models()
            except Exception as exc:
                logger.debug(f"LM Studio instance registry refresh failed: {exc}")
                loaded_models = []

            self._loaded_instance_groups = self.build_instance_groups(loaded_models)
            self._loaded_instance_cache_at = time.monotonic()
            return {base: list(models) for base, models in self._loaded_instance_groups.items()}

    async def count_loaded_sibling_instances(self, model: str, loaded_models: Optional[List[str]] = None) -> int:
        """Count loaded same-base instances for a requested model."""
        if loaded_models is not None:
            return self.count_sibling_instances_from_loaded(model, loaded_models)
        groups = await self.get_loaded_instance_groups()
        siblings = groups.get(self.normalize_instance_base(model), [])
        if len(siblings) < 2:
            return 0
        if not any(self.has_numeric_instance_suffix(candidate) for candidate in siblings):
            return 0
        return len(siblings)

    @classmethod
    def extract_routing_metadata(cls, response: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Return LM Studio instance-routing metadata attached to a response."""
        if not isinstance(response, dict):
            return {}
        metadata = response.get(cls.ROUTING_METADATA_KEY)
        if isinstance(metadata, dict):
            return metadata.copy()
        return {}

    def _attach_routing_metadata(
        self,
        response: Dict[str, Any],
        *,
        requested_model: str,
        actual_model: str,
        sibling_instances: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Attach requested/actual LM Studio instance details to a response."""
        if not isinstance(response, dict):
            return response
        base_model = self.normalize_instance_base(requested_model)
        response[self.ROUTING_METADATA_KEY] = {
            "requested_model": requested_model,
            "actual_model": actual_model,
            "base_model": base_model,
            "shared_instance": actual_model != requested_model,
            "sibling_instances": list(sibling_instances or []),
        }
        return response

    async def _select_completion_model(self, requested_model: str) -> Tuple[str, List[str]]:
        """
        Choose an idle same-base LM Studio instance for a completion.

        Discovery failures are fail-closed: return the requested model.
        """
        groups = await self.get_loaded_instance_groups()
        base_model = self.normalize_instance_base(requested_model)
        siblings = groups.get(base_model, [])
        if len(siblings) < 2 or not any(self.has_numeric_instance_suffix(candidate) for candidate in siblings):
            siblings = []

        # If discovery found loaded siblings for this base, only dispatch to
        # those concrete loaded IDs. This also supports callers configured with
        # the unsuffixed base model while LM Studio exposes `base:1`, `base:2`.
        candidates = siblings or [requested_model]

        requested_base = self.normalize_instance_base(requested_model)
        candidates = [
            candidate
            for candidate in dict.fromkeys(candidates)
            if self.normalize_instance_base(candidate) == requested_base
        ]
        if not candidates:
            candidates = [requested_model]

        async with self._inflight_lock:
            idle_candidates = [
                candidate
                for candidate in candidates
                if self._inflight_by_model.get(candidate, 0) <= 0
            ]
            if idle_candidates:
                selected_model = min(
                    idle_candidates,
                    key=lambda candidate: (
                        candidate != requested_model,
                        self.split_numeric_instance_suffix(candidate)[1]
                        if self.split_numeric_instance_suffix(candidate)[1] is not None
                        else 0,
                        candidate,
                    ),
                )
            elif requested_model in candidates:
                selected_model = requested_model
            else:
                # Unsuffixed configs may only have concrete loaded `base:#`
                # instances. If they are all busy, queue on the least-loaded
                # concrete instance rather than sending an unloaded base ID.
                selected_model = min(
                    candidates,
                    key=lambda candidate: (
                        self._inflight_by_model.get(candidate, 0),
                        self.split_numeric_instance_suffix(candidate)[1]
                        if self.split_numeric_instance_suffix(candidate)[1] is not None
                        else 0,
                        candidate,
                    ),
                )
            self._inflight_by_model[selected_model] = self._inflight_by_model.get(selected_model, 0) + 1
            return selected_model, siblings

    async def _release_completion_model(self, actual_model: str) -> None:
        """Release in-flight accounting for a selected LM Studio instance."""
        async with self._inflight_lock:
            current = self._inflight_by_model.get(actual_model, 0)
            if current <= 1:
                self._inflight_by_model.pop(actual_model, None)
            else:
                self._inflight_by_model[actual_model] = current - 1
    
    async def generate_completion(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,  # Default to deterministic generation - evolving context provides diversity
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
        skip_semaphore: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        retry_callback: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
    ) -> Dict[str, Any]:
        """
        Generate a completion using LM Studio API with validation and retry.
        
        Args:
            skip_semaphore: If True, skips model semaphore acquisition (for non-blocking operations)
            tools: Optional OpenAI-compatible tool schemas (LM Studio 0.3+).
            tool_choice: Optional tool-choice directive.
        """
        requested_model = model
        # Get model-specific semaphore (allows different models to run in parallel)
        if skip_semaphore:
            # Direct execution without semaphore
            response = await self._execute_completion_request(
                model, messages, temperature, max_tokens, response_format,
                tools=tools, tool_choice=tool_choice, retry_callback=retry_callback,
            )
            return self._attach_routing_metadata(
                response,
                requested_model=requested_model,
                actual_model=model,
                sibling_instances=[],
            )
        
        actual_model, sibling_instances = await self._select_completion_model(requested_model)
        model_semaphore = await self._get_model_semaphore(actual_model)
        
        # Bound same-model parallelism so multi-submitter phases can overlap without unbounded fanout.
        try:
            async with model_semaphore:
                response = await self._execute_completion_request(
                    actual_model, messages, temperature, max_tokens, response_format,
                    tools=tools, tool_choice=tool_choice, retry_callback=retry_callback,
                )
                return self._attach_routing_metadata(
                    response,
                    requested_model=requested_model,
                    actual_model=actual_model,
                    sibling_instances=sibling_instances,
                )
        finally:
            await self._release_completion_model(actual_model)
    
    async def _execute_completion_request(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: Optional[int],
        response_format: Optional[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        retry_callback: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
    ) -> Dict[str, Any]:
        """Execute the actual completion request (extracted for semaphore bypass)."""
        # Calculate approximate token count for logging
        total_chars = sum(len(msg.get("content", "")) for msg in messages)
        approx_tokens = total_chars // 4  # Rough approximation
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        
        if max_tokens is None:
            raise ValueError("LM Studio calls require an explicit max_tokens value from user settings.")
        
        payload["max_tokens"] = max_tokens
        
        if response_format:
            payload["response_format"] = response_format
        
        # OpenAI-compatible tool calling (LM Studio 0.3+). We pass the tool
        # list straight through; LM Studio's OpenAI-compatible server either
        # surfaces tool_calls on the message or simply returns a normal
        # completion if the loaded model ignores tool schemas. Callers
        # detect the latter and fall back to single-shot.
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        
        # NOTE: Stop sequences were removed because they caused premature truncation
        # with certain models (e.g., Grok 4.1). Models will now generate until max_tokens
        # or natural completion. The json_parser handles any trailing garbage/padding.
        
        # Retry logic for transient errors
        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                response = await self.client.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload
                )
                response.raise_for_status()
                return response.json()
                
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 400:
                    raw_error_detail = e.response.text if hasattr(e.response, 'text') else str(e)
                    error_detail = _sanitize_lm_studio_error_text(raw_error_detail)
                    logger.error(
                        "LM Studio 400 Bad Request (attempt %s/%s): model=%s, "
                        "approx_tokens=%s, messages_count=%s, error=%s",
                        attempt + 1,
                        max_retries + 1,
                        redact_log_text(model, 160),
                        approx_tokens,
                        len(messages),
                        error_detail,
                    )
                    
                    # Check error type
                    is_model_crash = "has crashed" in error_detail.lower() or "exit code:" in error_detail.lower()
                    is_regex_error = "failed to process regex" in error_detail.lower()
                    error_detail_lower = error_detail.lower()
                    is_input_overflow = (
                        ("prompt" in error_detail_lower and "too" in error_detail_lower)
                        or ("input" in error_detail_lower and "exceeds" in error_detail_lower)
                        or ("prompt exceeds" in error_detail_lower)
                        or (
                            "n_keep" in error_detail_lower
                            and "n_ctx" in error_detail_lower
                            and (
                                ">=" in error_detail_lower
                                or "greater than the context length" in error_detail_lower
                            )
                        )
                    )
                    is_mid_generation_overflow = "mid-generation" in error_detail.lower() or \
                                                 ("context length" in error_detail.lower() and "does not support" in error_detail.lower())
                    
                    if is_model_crash:
                        # Model crashed - LM Studio has unloaded it
                        logger.critical(
                            "Model '%s' CRASHED! Error: %s. Please reload the model in LM Studio.",
                            redact_log_text(model, 160),
                            error_detail,
                        )
                        raise ValueError(f"Model '{model}' crashed. Please reload it in LM Studio.")
                    
                    elif is_regex_error:
                        # LM Studio's internal regex engine failed
                        logger.error(
                            f"LM Studio regex processing failed! This is an LM Studio internal error. "
                            f"Prompt: ~{approx_tokens} tokens."
                        )
                        raise ValueError(
                            f"LM Studio regex engine failed. This may be transient. "
                            f"Submitter will retry on next iteration."
                        )
                    
                    elif is_mid_generation_overflow:
                        logger.error(
                            f"Mid-generation context overflow! This indicates max_tokens was not set correctly. "
                            f"Prompt: ~{approx_tokens} tokens, model context limit unknown."
                        )
                        raise ValueError(
                            f"Model ran out of context space during generation. "
                            f"This is a bug - max_tokens should prevent this."
                        )
                    
                    elif is_input_overflow:
                        n_ctx_match = re.search(r"\bn_ctx\s*[:=]\s*(\d+)", error_detail_lower)
                        generic_limit_match = re.search(
                            r"context(?:\s+window|\s+length)?\D{0,40}(\d+)",
                            error_detail_lower,
                        )
                        context_limit_match = n_ctx_match or generic_limit_match
                        context_limit = (
                            int(context_limit_match.group(1))
                            if context_limit_match
                            else "unknown"
                        )
                        
                        logger.error(
                            f"Input prompt too large! Prompt: ~{approx_tokens} tokens, "
                            f"Model context limit: {context_limit} tokens."
                        )
                        raise ProviderContextLengthError(
                            f"Prompt ({approx_tokens} tokens) exceeds model's context window ({context_limit} tokens). "
                            f"In LM Studio: Increase 'Context Length (n_ctx)' to at least {approx_tokens + 5000} tokens.",
                            route=ProviderRouteIdentity(provider="lm_studio", model=model),
                            cause=e,
                            required_tokens=approx_tokens,
                            context_window=(
                                context_limit if isinstance(context_limit, int) else None
                            ),
                        ) from e
                    
                    # Retry on transient 400 errors
                    if attempt < max_retries:
                        delay = 1.0 * (attempt + 1)
                        if retry_callback is not None:
                            await retry_callback({
                                "provider": "lm_studio",
                                "provider_label": "LM Studio",
                                "model": model,
                                "retry_attempt": attempt + 1,
                                "max_attempts": max_retries + 1,
                                "retry_after_seconds": delay,
                                "reason": "transient_http_error",
                                "error_summary": redact_log_text(error_detail, 1000),
                            })
                        else:
                            await assured_retry_wait(
                                {
                                    "provider": "lm_studio",
                                    "provider_label": "LM Studio",
                                    "model": model,
                                    "retry_attempt": attempt + 1,
                                    "max_attempts": max_retries + 1,
                                    "retry_after_seconds": delay,
                                    "reason": "transient_http_error",
                                    "error_summary": redact_log_text(error_detail, 1000),
                                },
                                role_id="lm_studio_direct",
                            )
                        logger.info(f"Retrying after 400 error...")
                        continue
                    
                    raise ProviderRouteError(
                        f"LM Studio rejected the completion request: {error_detail}",
                        route=ProviderRouteIdentity(provider="lm_studio", model=model),
                        cause=e,
                    ) from e
                    
                elif e.response.status_code == 404:
                    logger.error(
                        "Model '%s' not found (404). Please ensure it is loaded in LM Studio.",
                        redact_log_text(model, 160),
                    )
                    raise
                else:
                    logger.error(
                        "HTTP %s error: %s",
                        e.response.status_code,
                        redact_log_text(e, 240),
                    )
                    raise
                    
            except (
                httpx.ConnectError,
                httpx.RemoteProtocolError,
                httpx.ReadError,
                httpx.TimeoutException,
            ) as e:
                logger.error(
                    "Connection error for model '%s': %s",
                    redact_log_text(model, 160),
                    redact_log_text(e, 240),
                )
                if attempt < max_retries:
                    delay = 1.0 * (attempt + 1)
                    if retry_callback is not None:
                        await retry_callback({
                            "provider": "lm_studio",
                            "provider_label": "LM Studio",
                            "model": model,
                            "retry_attempt": attempt + 1,
                            "max_attempts": max_retries + 1,
                            "retry_after_seconds": delay,
                            "reason": "connection_error",
                            "error_summary": redact_log_text(
                                f"[{type(e).__name__}] {e}",
                                1000,
                            ),
                        })
                    else:
                        await assured_retry_wait(
                            {
                                "provider": "lm_studio",
                                "provider_label": "LM Studio",
                                "model": model,
                                "retry_attempt": attempt + 1,
                                "max_attempts": max_retries + 1,
                                "retry_after_seconds": delay,
                                "reason": "connection_error",
                                "error_summary": redact_log_text(
                                    f"[{type(e).__name__}] {e}",
                                    1000,
                                ),
                            },
                            role_id="lm_studio_direct",
                        )
                    continue
                raise ProviderRouteError(
                    "LM Studio connection failed after internal retries.",
                    route=ProviderRouteIdentity(provider="lm_studio", model=model),
                    cause=e,
                ) from e
                    
            except Exception as e:
                logger.error("Failed to generate completion: %s", redact_log_text(e, 240))
                raise
        
        raise RuntimeError("Completion generation failed after all retries")
    
    async def get_embeddings(
        self,
        texts: List[str],
        model: str = None,
        quiet: bool = False,
        retry_callback: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
        max_attempts: Optional[int] = None,
    ) -> List[List[float]]:
        """
        Get embeddings using LM Studio API with rate limiting.
        Optimized with batching, retry logic, and performance metrics.

        ``max_attempts`` defaults to failing fast (``MAX_RETRIES``) so an absent
        LM Studio does not delay the first embedding; callers that must stay on
        LM Studio pass more attempts and get exponential backoff between them.
        """
        if not texts:
            return []
        
        # ACQUIRE SEMAPHORE for rate limiting
        async with self._embedding_semaphore:
            embedding_model = model or rag_config.embedding_model
            start_time = time.time()
            
            try:
                # Process in batches to avoid timeouts and improve throughput
                all_embeddings = []
                total_batches = (len(texts) + self.EMBEDDING_BATCH_SIZE - 1) // self.EMBEDDING_BATCH_SIZE
                
                for batch_idx in range(0, len(texts), self.EMBEDDING_BATCH_SIZE):
                    batch_texts = texts[batch_idx:batch_idx + self.EMBEDDING_BATCH_SIZE]
                    batch_num = batch_idx // self.EMBEDDING_BATCH_SIZE + 1
                    
                    logger.debug(
                        f"Embedding batch {batch_num}/{total_batches} "
                        f"({len(batch_texts)} texts)"
                    )
                    
                    # Retry logic for transient failures
                    batch_embeddings = await self._get_embeddings_with_retry(
                        batch_texts,
                        embedding_model,
                        quiet=quiet,
                        retry_callback=retry_callback,
                        max_attempts=max_attempts,
                    )
                    all_embeddings.extend(batch_embeddings)
                
                elapsed = time.time() - start_time
                texts_per_sec = len(texts) / elapsed if elapsed > 0 else 0
                
                logger.debug(
                    f"Embeddings complete: {len(texts)} texts in {elapsed:.2f}s "
                    f"({texts_per_sec:.1f} texts/sec, {total_batches} batches)"
                )
                
                return all_embeddings
                
            except Exception as e:
                elapsed = time.time() - start_time
                log_method = logger.debug if quiet else logger.error
                log_method(
                    f"Failed to get embeddings after {elapsed:.2f}s "
                    f"({len(texts)} texts): [{type(e).__name__}] {e}"
                )
                raise
    
    async def _get_embeddings_with_retry(
        self, 
        texts: List[str], 
        model: str,
        quiet: bool = False,
        retry_callback: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
        max_attempts: Optional[int] = None,
    ) -> List[List[float]]:
        """Get embeddings with retry logic for transient failures."""
        attempts = max(1, int(max_attempts or self.MAX_RETRIES))
        for attempt in range(1, attempts + 1):
            try:
                payload = {
                    "model": model,
                    "input": texts
                }
                
                response = await self.client.post(
                    f"{self.base_url}/v1/embeddings",
                    json=payload
                )
                response.raise_for_status()
                data = response.json()
                
                # Extract embeddings in order
                embeddings = [
                    item["embedding"] 
                    for item in sorted(data["data"], key=lambda x: x["index"])
                ]
                return embeddings
                
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                if attempt < attempts:
                    retry_after = min(
                        self.RETRY_DELAY * (2 ** (attempt - 1)),
                        self.MAX_EMBEDDING_RETRY_DELAY,
                    )
                    log_method = logger.debug if quiet else logger.warning
                    log_method(
                        f"Embedding attempt {attempt}/{attempts} failed: "
                        f"[{type(e).__name__}] {e}. Retrying in {retry_after}s..."
                    )
                    if retry_callback is not None:
                        await retry_callback({
                            "provider": "lm_studio",
                            "provider_label": "LM Studio",
                            "model": model,
                            "retry_attempt": attempt,
                            "max_attempts": attempts,
                            "retry_after_seconds": retry_after,
                            "reason": "embedding_retry",
                            "error_summary": redact_log_text(
                                f"[{type(e).__name__}] {e}",
                                1000,
                            ),
                        })
                    else:
                        await assured_retry_wait(
                            {
                                "provider": "lm_studio",
                                "provider_label": "LM Studio",
                                "model": model,
                                "retry_attempt": attempt,
                                "max_attempts": attempts,
                                "retry_after_seconds": retry_after,
                                "reason": "embedding_retry",
                                "error_summary": redact_log_text(
                                    f"[{type(e).__name__}] {e}",
                                    1000,
                                ),
                            },
                            role_id="embeddings",
                        )
                else:
                    log_method = logger.debug if quiet else logger.error
                    log_method(
                        f"Embedding failed after {attempts} attempts: [{type(e).__name__}] {e}"
                    )
                    raise
            except Exception as e:
                log_method = logger.debug if quiet else logger.error
                log_method(f"Embedding failed with unexpected error: [{type(e).__name__}] {e}")
                raise
        raise RuntimeError("Embedding retry loop exhausted without returning or raising")
    
    async def test_connection(self) -> bool:
        """Test connection to LM Studio (bounded, never blocks startup)."""
        try:
            # Hard cap the startup probe so a LM Studio process that bound the
            # port but never responds cannot stall the FastAPI lifespan.
            result = await asyncio.wait_for(self.check_availability(), timeout=5.0)
            if result.get("available"):
                logger.info(
                    "Successfully connected to LM Studio. Found %s models.",
                    result.get("model_count", 0),
                )
                return True
            logger.info("LM Studio is unavailable: %s", result.get("error") or "unknown error")
            return False
        except asyncio.TimeoutError:
            logger.warning("LM Studio startup probe timed out after 5s; treating as unavailable.")
            return False
        except Exception as e:
            logger.error(f"Failed to connect to LM Studio: {e}")
            return False
    
    async def check_availability(self, include_cli_models: bool = False) -> Dict[str, Any]:
        """
        Check if LM Studio server is reachable and has models loaded.
        
        Returns:
            Dict with:
            - available: bool - True if LM Studio is running and has models
            - has_models: bool - True if at least one model is loaded
            - model_count: int - Number of loaded models
            - models: List[str] - List of loaded model IDs
            - error: Optional[str] - Error message if unavailable
        """
        result = {
            "available": False,
            "has_models": False,
            "model_count": 0,
            "models": [],
            "error": None
        }
        
        try:
            # First check if server is reachable
            response = await self.client.get(f"{self.base_url}/v1/models", timeout=5.0)
            response.raise_for_status()

            # Server is reachable
            result["available"] = True

            # Extract models from the /v1/models response. Routine availability
            # checks use HTTP only; the `lms ps` CLI can hang or crash under load
            # on Windows, so reserve it for explicit diagnostics.
            http_models: List[str] = []
            try:
                data = response.json()
                for entry in data.get("data", []) or []:
                    if isinstance(entry, dict):
                        model_id = entry.get("id")
                        if isinstance(model_id, str) and model_id:
                            http_models.append(model_id)
            except Exception as parse_err:
                logger.debug(f"Could not parse /v1/models response body: {parse_err}")

            cli_models = await self.get_loaded_models() if include_cli_models else []

            if cli_models:
                models = cli_models
                source = "lms ps"
            else:
                models = http_models
                source = "/v1/models"

            result["models"] = models
            result["model_count"] = len(models)
            result["has_models"] = len(models) > 0

            logger.debug(
                f"LM Studio availability check: {len(models)} models loaded (source: {source})"
            )
            return result
            
        except httpx.ConnectError:
            result["error"] = "Cannot connect to LM Studio server. Please ensure LM Studio is running."
            logger.debug(f"LM Studio availability check failed: {result['error']}")
            return result
        except httpx.TimeoutException:
            result["error"] = "Connection to LM Studio timed out."
            logger.info(f"LM Studio availability check failed: {result['error']}")
            return result
        except Exception as e:
            result["error"] = f"Error checking LM Studio availability: {str(e)}"
            logger.warning(f"LM Studio availability check failed: {result['error']}")
            return result
    
    async def test_model_compatibility(self, model_name: str, max_tokens: int) -> tuple[bool, str, dict]:
        """
        Test if a model is compatible with the ASI system.
        
        Tests that the model can:
        - Generate non-empty responses
        - Produce valid JSON (REQUIRED for ASI system)
        - Return more than minimal tokens
        
        Args:
            model_name: Name of model to test
            max_tokens: Explicit test output budget from the user's role settings
            
        Returns:
            Tuple of (is_compatible, error_message, details)
        """
        try:
            if int(max_tokens or 0) <= 0:
                return False, "Model compatibility test requires explicit positive max output tokens.", {
                    "model_name": model_name,
                    "max_tokens": max_tokens,
                }
            test_prompt = 'Output JSON: {"status": "ok", "test": "Model is compatible"}'
            
            response = await self.generate_completion(
                model=model_name,
                messages=[{"role": "user", "content": test_prompt}],
                temperature=0.0,  # Deterministic generation for model health checks
                max_tokens=max_tokens
            )
            
            # Extract response details
            content = response.get("choices", [{}])[0].get("message", {}).get("content", "")
            usage = response.get("usage", {})
            completion_tokens = usage.get("completion_tokens", 0)
            prompt_tokens = usage.get("prompt_tokens", 0)
            
            details = {
                "model_name": model_name,
                "completion_tokens": completion_tokens,
                "prompt_tokens": prompt_tokens,
                "content_length": len(content),
            }
            
            # Check 1: Empty or whitespace-only response
            if not content or not content.strip():
                error = f"Model '{model_name}' returned empty response (completion_tokens={completion_tokens})"
                logger.error("Compatibility test failed: %s", redact_log_text(error, 240))
                logger.error("Details: %s", redact_log_text(details, 400))
                return (False, error, details)
            
            # Check 2: Anomalously short response (< 5 tokens)
            if completion_tokens < 5:
                error = f"Model '{model_name}' returned too few tokens (completion_tokens={completion_tokens})"
                logger.warning("Compatibility test failed: %s", redact_log_text(error, 240))
                logger.warning("Details: %s", redact_log_text(details, 400))
                return (False, error, details)
            
            # Check 3: MUST parse as JSON (CRITICAL for ASI system)
            try:
                import json
                from backend.shared.json_parser import sanitize_json_response
                
                # The compatibility test qualifies a model, so it accepts only
                # JSON the model wrote correctly: no visible normalizations.
                sanitized_content = sanitize_json_response(content, allow_repairs=False)
                parsed_json = json.loads(sanitized_content)
                logger.info(
                    "Model '%s' produced valid JSON with keys: %s",
                    redact_log_text(model_name, 160),
                    sorted(parsed_json.keys()) if isinstance(parsed_json, dict) else type(parsed_json).__name__,
                )
            except json.JSONDecodeError as json_err:
                error = f"Model '{model_name}' FAILED to produce valid JSON: {json_err}"
                logger.error("Compatibility test FAILED: %s", redact_log_text(error, 240))
                logger.error("Response content redacted (length=%d)", len(content or ""))
                logger.error("Details: %s", redact_log_text(details, 400))
                return (False, error, details)
            
            # SUCCESS - Cache model config
            estimated_context = max(prompt_tokens * 4, 32768)
            
            model_config = {
                "model_path": model_name,
                "context_length": estimated_context,
                "compatibility_test_passed": True,
                "tested_at": datetime.now().isoformat()
            }
            
            await self.cache_model_load_config(model_name, model_config)
            
            logger.info(
                "Model '%s' passed compatibility test (tokens=%s)",
                redact_log_text(model_name, 160),
                completion_tokens,
            )
            return (True, "", details)
            
        except Exception as e:
            error = f"Model '{model_name}' compatibility test failed with exception: {str(e)}"
            logger.error("%s", redact_log_text(error, 240))
            details = {
                "model_name": model_name,
                "exception": str(e),
                "exception_type": type(e).__name__
            }
            return (False, error, details)
    
    async def cache_model_load_config(self, model_id: str, config: Dict[str, Any]):
        """
        Cache model load configuration.
        
        Args:
            model_id: Model identifier
            config: Configuration dict (context_length, etc.)
        """
        async with self._config_lock:
            self._model_configs[model_id] = {
                "model_id": model_id,
                "cached_at": datetime.now().isoformat(),
                **config
            }
            logger.debug("Cached config for model '%s'", redact_log_text(model_id, 160))
    
    async def get_cached_config(self, model_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve cached configuration for a model.
        
        Args:
            model_id: Model identifier
            
        Returns:
            Cached config dict or None
        """
        async with self._config_lock:
            return self._model_configs.get(model_id)
    
    async def close(self):
        """Close the HTTP client and cleanup resources."""
        try:
            await self.client.aclose()
            logger.info("LM Studio client closed successfully")
        except Exception as e:
            logger.error(f"Error closing LM Studio client: {e}")


# Global client instance
lm_studio_client = LMStudioClient()
