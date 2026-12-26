"""Provider prompt caching shared by every model route.

Providers reuse only an identical start of a prompt. Two things help them do it:

- A routing key. Providers that cache automatically keep the cache on the machine
  that served the last call, so ``prompt_cache_key`` gives one role in one run a
  stable, non-secret key that sends its calls back to the same place.
- Breakpoints. Claude, Qwen and the newest OpenAI models store only what a request
  marks, and charge extra to store it. MOTO sends most prompts as one block whose
  end changes on every call, so marking the end would pay that charge and never be
  read back. ``PromptCachePlanner`` marks only a start that an earlier recent call
  already repeated.

The prompt text itself never changes: a marked prompt is the same text cut into
consecutive blocks. Only hashes of prompt text are kept, in memory.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

EPHEMERAL: Dict[str, str] = {"type": "ephemeral"}

_SEGMENT_CHARS = 2048
# No provider stores a start shorter than about 1,000 tokens.
_MIN_MARKED_CHARS = 4096
_MAX_REMEMBERED_STARTS = 50_000
# A stored start is readable only once the storing call's response has begun. Calls
# sent before then go unmarked instead of each paying to store the same text.
_STORE_SETTLE_SECONDS = 10.0
# A growing start adds one block each time it is extended; past this it is stored
# again as one block so requests stay small.
_MAX_BLOCKS = 32


def prompt_cache_key(domain: str, cache_scope: str) -> str:
    """Return the key sent to a provider for one role in one run.

    The scope can embed a session name derived from the user's prompt, so only a
    one-way digest leaves this process. It is deterministic: a resumed run keeps
    its key.
    """
    digest = hashlib.sha256(f"{domain}\0{cache_scope}".encode("utf-8")).hexdigest()
    return f"moto-{digest[:32]}"


@dataclass(frozen=True)
class CachePlan:
    """Where to cut a prompt, and which of the resulting blocks to mark."""

    cuts: Tuple[int, ...]
    marked: Tuple[int, ...]

    def blocks(self, text: str, marker: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Return the prompt as text blocks with ``marker`` on the marked ones."""
        blocks: List[Dict[str, Any]] = []
        start = 0
        for cut in self.cuts:
            block: Dict[str, Any] = {"type": "text", "text": text[start:cut]}
            if cut in self.marked:
                block.update(marker)
            blocks.append(block)
            start = cut
        if start < len(text):
            blocks.append({"type": "text", "text": text[start:]})
        return blocks


class PromptCachePlanner:
    """Finds the start of a prompt worth storing, from the calls made just before it.

    A start is marked once a second call within the cache lifetime repeats it, and
    a start already stored is marked again so it is read and kept alive.
    """

    def __init__(self, lifetime_seconds: float, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._lifetime = lifetime_seconds
        self._clock = clock
        # Hash of a prompt start -> when a call last sent it.
        self._seen: "OrderedDict[bytes, float]" = OrderedDict()
        # Hash of a stored start -> (when last used, when stored, the cuts it was
        # stored with). Later requests repeat those cuts so the blocks match exactly.
        self._stored: "OrderedDict[bytes, Tuple[float, float, Tuple[int, ...]]]" = OrderedDict()

    @staticmethod
    def _starts(namespace: str, text: str) -> List[Tuple[int, bytes]]:
        """Return (end, hash) of successively longer starts, cut after line breaks."""
        running = hashlib.blake2b(namespace.encode("utf-8", "replace"), digest_size=16)
        starts: List[Tuple[int, bytes]] = []
        start = 0
        # Claude rejects a blank block, so visible text always follows the last cut.
        visible = len(text.rstrip())
        while visible - start > _SEGMENT_CHARS:
            line_break = text.rfind("\n", start + _SEGMENT_CHARS // 2, start + _SEGMENT_CHARS)
            end = line_break + 1 if line_break >= 0 else start + _SEGMENT_CHARS
            running.update(text[start:end].encode("utf-8", "replace"))
            starts.append((end, running.digest()))
            start = end
        return starts

    def _remember(self, table: "OrderedDict[bytes, Any]", key: bytes, value: Any) -> None:
        table[key] = value
        table.move_to_end(key)
        while len(table) > _MAX_REMEMBERED_STARTS:
            table.popitem(last=False)

    def plan(self, namespace: str, text: str, *, store: bool = True) -> Optional[CachePlan]:
        """Return how to mark ``text``, or None when marking it would not pay.

        ``namespace`` holds everything else that must match for a cache hit (model,
        effort, system prompt). ``store=False`` only reads what is already stored.
        """
        if len(text) <= _MIN_MARKED_CHARS:
            return None
        now = self._clock()
        starts = self._starts(namespace, text)
        repeated = stored = -1
        settling = False
        for index in range(len(starts) - 1, -1, -1):
            key = starts[index][1]
            if repeated < 0:
                sent_at = self._seen.get(key)
                if sent_at is None or now - sent_at >= self._lifetime:
                    continue
                repeated = index
            entry = self._stored.get(key)
            if entry is not None and now - entry[0] < self._lifetime:
                if now - entry[1] < _STORE_SETTLE_SECONDS:
                    settling = True
                    continue
                stored = index
                break
        if store:
            for _, key in starts:
                self._remember(self._seen, key, now)

        cuts: Tuple[int, ...] = ()
        marked: Tuple[int, ...] = ()
        if stored >= 0:
            end, key = starts[stored]
            cuts = self._stored[key][2]
            marked = (end,)
        if store and not settling and repeated > stored and starts[repeated][0] >= _MIN_MARKED_CHARS:
            end, key = starts[repeated]
            if len(cuts) >= _MAX_BLOCKS:
                cuts, marked = (), ()
            cuts = (*cuts, end)
            marked = (*marked, end)
            self._remember(self._stored, key, (now, now, cuts))
        if stored >= 0 and starts[stored][0] in marked:
            key = starts[stored][1]
            self._remember(self._stored, key, (now, *self._stored[key][1:]))
        return CachePlan(cuts, marked) if marked else None


# --- OpenRouter ---------------------------------------------------------------------
_OPENROUTER_KEY_DOMAIN = "moto-openrouter-prompt-cache-v1"
_OPENAI_VERSION = re.compile(r"^~?openai/gpt-(\d+)(?:\.(\d+))?(?![\d.])")
# Qwen models OpenRouter documents as storing only marked blocks.
_QWEN_MARKED_MODELS = frozenset({
    "qwen/qwen3-max",
    "qwen/qwen-plus",
    "qwen/qwen3.6-plus",
    "qwen/qwen3-coder-plus",
    "qwen/qwen3-coder-flash",
})
_five_minute_planner = PromptCachePlanner(300)
_openai_planner = PromptCachePlanner(1800)


def _is_marked_openai_model(model: str) -> bool:
    """GPT-5.6 and later store by breakpoint and charge for it; earlier ones do neither."""
    if model.startswith("~openai/gpt-") and model.endswith("-latest"):
        return True
    match = _OPENAI_VERSION.match(model)
    return bool(match) and (int(match.group(1)), int(match.group(2) or 0)) >= (5, 6)


def apply_openrouter_prompt_cache(
    payload: Dict[str, Any],
    *,
    cache_scope: Optional[str],
    pinned_host: Optional[str],
) -> None:
    """Add prompt caching to an OpenRouter request, replacing messages it marks.

    Models that cache automatically need only the routing key. A pinned host
    already sends every call to one place, and OpenRouter ignores the key there.
    """
    session = prompt_cache_key(_OPENROUTER_KEY_DOMAIN, cache_scope) if cache_scope else ""
    if session and not pinned_host:
        payload["session_id"] = session

    model = str(payload["model"]).lower()
    is_claude = model.startswith(("anthropic/", "~anthropic/"))
    is_openai = _is_marked_openai_model(model)
    if not (is_claude or is_openai or model.split(":", 1)[0] in _QWEN_MARKED_MODELS):
        return

    messages = payload["messages"]
    offers_tools = bool(payload.get("tools"))
    in_tool_loop = any(message.get("role") == "tool" for message in messages)
    if is_openai:
        if offers_tools or in_tool_loop:
            return  # Stores its growing end by default, which suits a tool loop.
        # Otherwise OpenAI also stores, and charges for, the changing end of each prompt.
        payload["prompt_cache_options"] = {"mode": "explicit"}
    elif is_claude and offers_tools and in_tool_loop:
        # A running tool loop resends everything it already sent, so its end is worth
        # storing. The first request often needs no tool, and the last offers none.
        payload["cache_control"] = dict(EPHEMERAL)
    position = next((i for i, message in enumerate(messages) if message.get("role") == "user"), None)
    if position is None or not isinstance(messages[position].get("content"), str):
        return
    planner = _openai_planner if is_openai else _five_minute_planner
    text = messages[position]["content"]
    namespace = repr((
        model, pinned_host or session, payload.get("reasoning"), payload.get("response_format"),
        payload.get("tools"), messages[:position],
    ))
    # A follow-up turn repeats its first prompt once, which is not worth storing.
    plan = planner.plan(namespace, text, store=position == len(messages) - 1)
    if plan is None:
        return
    marker = {"prompt_cache_breakpoint": {"mode": "explicit"}} if is_openai else {"cache_control": dict(EPHEMERAL)}
    payload["messages"] = [
        *messages[:position],
        {**messages[position], "content": plan.blocks(text, marker)},
        *messages[position + 1:],
    ]
