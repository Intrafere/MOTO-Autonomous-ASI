"""
JSON parsing utilities with sanitization for LLM responses.

Handles common LLM output quirks:
- Reasoning tokens (<think>...</think>)
- Markdown code blocks
- Control tokens
- LaTeX escape sequences
"""
import json
import logging
import re
import hashlib
from typing import Any, Optional

from backend.shared.model_output_contract import OutputRepair
from backend.shared.response_extraction import ReasoningFieldText

logger = logging.getLogger(__name__)


# A non-empty string closed with two quotes before a comma, brace, or bracket
# (``"text."",``). The second quote opens a string that never closes, so the
# quote count makes a finished reply look cut off. Empty strings (``"key": ""``,
# ``[""``) and escaped quotes (``\\""``) are excluded.
_DOUBLED_CLOSING_QUOTE = re.compile(r'(?<![:\[,\s\\])""(?=\s*[,}\]])')

INCOMPLETE_JSON_QUOTE_ERROR = (
    "JSON response is malformed: the reply ends with a closing brace or bracket, "
    "but a string value is closed with two quotes (\"\") instead of one, so the "
    "rest of the reply is read as an unclosed string. Close every string with exactly "
    "one quote and escape any quote inside a string as \\\"."
)


def _looks_like_doubled_closing_quote(content: str) -> bool:
    """True when an incomplete-looking reply finished writing but doubled a closing quote.

    Output cut off at its token limit stops mid-text; a reply that ends with a
    closing brace or bracket and contains a doubled closing quote was written to
    the end, and only its quoting is wrong.
    """
    stripped = content.rstrip()
    if not stripped.endswith(("}", "]")):
        return False
    return _DOUBLED_CLOSING_QUOTE.search(content) is not None


def _raise_incomplete_json(
    content: str,
    *,
    open_braces: int,
    open_brackets: int,
    in_string: bool,
    detail: str = "",
) -> None:
    """Log and raise the error for JSON whose structure did not close.

    A finished reply with a doubled closing quote gets its own message, so the
    retry asks for correct quoting rather than shorter output.
    """
    counts = (
        f"open_braces={open_braces}, open_brackets={open_brackets}, in_string={in_string}. "
        f"Response length: {len(content)} chars."
    )
    if _looks_like_doubled_closing_quote(content):
        logger.error(f"JSON QUOTE ERROR DETECTED: doubled closing quote. {counts} {detail}".rstrip())
        raise ValueError(
            f"{INCOMPLETE_JSON_QUOTE_ERROR} Response length: {len(content)} chars. "
            "Raw content preview is withheld from retry prompts; use logs for diagnostics."
        )
    logger.error(
        f"JSON TRUNCATION DETECTED: Incomplete JSON structure. {counts} "
        f"Model hit max_tokens during generation. {detail}".rstrip()
    )
    raise ValueError(
        f"JSON response truncated at max_tokens: incomplete structure with "
        f"{open_braces} unclosed braces, {open_brackets} unclosed brackets, "
        f"in_string={in_string}. Response length: {len(content)} chars. "
        f"Model needs to generate more concise output that fits within token limits."
    )


RETRY_CONTEXT_EMPTY_PLACEHOLDER = "[previous output contained no reusable visible answer text]"


def _content_diagnostics(value: str) -> str:
    """Return parse diagnostics without logging raw model output."""
    text = value or ""
    return f"length={len(text)}, sha256={hashlib.sha256(text.encode('utf-8', errors='replace')).hexdigest() if text else ''}"

# Private reasoning block delimiters used by reasoning models: (opener, closer).
# Some chat templates emit the opener themselves, so the reply may hold only
# the reasoning and the closer before the answer.
_REASONING_BLOCK_DELIMITERS = tuple(
    (re.compile(opener, re.IGNORECASE), re.compile(closer, re.IGNORECASE))
    for opener, closer in (
        (r"<think\b[^>]*>", r"</think\s*>"),
        (r"<thought\b[^>]*>", r"</thought\s*>"),
        (r"<thinking\b[^>]*>", r"</thinking\s*>"),
        (r"<reasoning\b[^>]*>", r"</reasoning\s*>"),
        (r"<seed:think\b[^>]*>", r"</seed:think\s*>"),
        (r"◁think▷", r"◁/think▷"),
        (r"\[THINK\]", r"\[/THINK\]"),
    )
)
_VISIBLE_ANSWER_START_PATTERN = re.compile(r"\s*(?:\{|\[(?!/?THINK\])|```)", re.IGNORECASE)
_FINAL_CHANNEL_PATTERN = re.compile(r"<\|channel\|?>\s*final\b", re.IGNORECASE)
_PRIVATE_CHANNEL_PATTERN = re.compile(r"<\|channel\|?>\s*(?:analysis|thought|commentary)\b", re.IGNORECASE)
_LEGACY_CHANNEL_BOUNDARY_PATTERN = re.compile(r"<channel\|>", re.IGNORECASE)
_KNOWN_CONTROL_TOKEN_NAMES = (
    "channel",
    "message",
    "end",
    "constrain",
    "start",
    "return",
    "call",
    "recipient",
)
_KNOWN_CONTROL_TOKEN_ALTERNATION = "|".join(_KNOWN_CONTROL_TOKEN_NAMES)
_BROAD_CONTROL_TOKEN_PATTERN = re.compile(r"<\|[A-Za-z0-9_:-]+(?:\|>|>)", re.IGNORECASE)
_LEGACY_CONTROL_TOKEN_PATTERN = re.compile(r"<(?:channel|message|end|constrain)\|>", re.IGNORECASE)
_PARTIAL_CONTROL_TOKEN_PATTERN = re.compile(
    rf"<\|(?:{_KNOWN_CONTROL_TOKEN_ALTERNATION})[A-Za-z_:-]*$|"
    r"<(?:channel|message|end|constrain)\|?$",
    re.IGNORECASE,
)


def _first_likely_visible_boundary(content: str) -> int:
    """Return the first likely user-visible answer boundary, or -1 if absent."""
    candidates = []
    for marker in ("```", "{"):
        idx = content.find(marker)
        if idx >= 0:
            candidates.append(idx)
    if candidates:
        return min(candidates)

    for match in re.finditer(r"\[", content):
        after_bracket = content[match.end():].lstrip()
        if after_bracket and after_bracket[0] in '{["]-0123456789tfn':
            return match.start()

    return -1


def _find_matches_outside_json_strings(pattern: re.Pattern, content: str) -> list[re.Match]:
    """Find regex matches that start outside JSON-style quoted strings."""
    matches = []
    i = 0
    in_string = False
    escape_next = False

    while i < len(content):
        char = content[i]

        if escape_next:
            escape_next = False
            i += 1
            continue

        if char == "\\" and in_string:
            escape_next = True
            i += 1
            continue

        if char == '"':
            in_string = not in_string
            i += 1
            continue

        if not in_string:
            match = pattern.match(content, i)
            if match:
                matches.append(match)
                i = max(match.end(), i + 1)
                continue

        i += 1

    return matches


def _has_match_outside_json_strings(pattern: re.Pattern, content: str) -> bool:
    """Return True when pattern matches outside JSON-style quoted strings."""
    return bool(_find_matches_outside_json_strings(pattern, content))


def _strip_control_tokens_outside_json_strings(content: str) -> str:
    """Strip provider control tokens without touching visible JSON string values."""
    result = []
    i = 0
    in_string = False
    escape_next = False

    while i < len(content):
        char = content[i]

        if escape_next:
            result.append(char)
            escape_next = False
            i += 1
            continue

        if char == "\\" and in_string:
            result.append(char)
            escape_next = True
            i += 1
            continue

        if char == '"':
            in_string = not in_string
            result.append(char)
            i += 1
            continue

        if not in_string:
            if content.startswith("<|", i):
                pipe_close = content.find("|>", i + 2)
                angle_close = content.find(">", i + 2)
                token_end = -1

                if pipe_close >= 0 and (angle_close < 0 or pipe_close + 1 <= angle_close):
                    token_end = pipe_close + 2
                    token_body = content[i + 2:pipe_close]
                elif angle_close >= 0:
                    token_end = angle_close + 1
                    token_body = content[i + 2:angle_close]
                else:
                    token_body = content[i + 2:]
                    if re.fullmatch(r"[A-Za-z0-9_:-]+", token_body):
                        i = len(content)
                        continue

                if token_end > 0 and re.fullmatch(r"[A-Za-z0-9_:-]+", token_body.strip()):
                    i = token_end
                    continue

            for legacy_token in ("<channel|>", "<message|>", "<end|>", "<constrain|>"):
                if content[i:i + len(legacy_token)].lower() == legacy_token:
                    i += len(legacy_token)
                    break
            else:
                result.append(char)
                i += 1
            continue

        result.append(char)
        i += 1

    return "".join(result)


def _strip_leading_private_channel_for_json(content: str) -> str:
    """Keep the answer payload after private channel transcripts."""
    final_matches = _find_matches_outside_json_strings(_FINAL_CHANNEL_PATTERN, content)
    if final_matches:
        return content[final_matches[-1].end():].strip()

    if not _has_match_outside_json_strings(_PRIVATE_CHANNEL_PATTERN, content):
        return content

    legacy_boundaries = _find_matches_outside_json_strings(_LEGACY_CHANNEL_BOUNDARY_PATTERN, content)
    if legacy_boundaries:
        return content[legacy_boundaries[-1].end():].strip()

    return content


def _lone_reasoning_close_end(content: str) -> int:
    """Return the end of a reasoning closer that has no opener before it, or -1.

    Chat templates for Qwen3, DeepSeek-R1, QwQ and similar models emit the
    opening ``<think>`` themselves, so the reply is ``reasoning...</think>answer``.
    A closer counts when it sits outside JSON strings, or when the answer
    visibly starts right after it (reasoning prose can hold stray quotes that
    confuse the string scan). A closer inside a visible JSON string is kept.
    """
    best_end = -1
    best_start = len(content) + 1
    # Reasoning prose does not open like an answer; a reply that already starts
    # with JSON or a fence relies on the string scan alone.
    answer_first = content.lstrip().startswith(("{", "[", "```"))
    for opener, closer in _REASONING_BLOCK_DELIMITERS:
        for close_match in closer.finditer(content):
            if close_match.start() >= best_start:
                break
            if opener.search(content, 0, close_match.start()):
                break
            outside = any(
                match.start() == close_match.start()
                for match in _find_matches_outside_json_strings(closer, content[:close_match.end()])
            )
            if outside or (
                not answer_first and _VISIBLE_ANSWER_START_PATTERN.match(content, close_match.end())
            ):
                best_start = close_match.start()
                best_end = close_match.end()
                break
    return best_end


def strip_private_reasoning_prefix(content: str, *, unclosed_placeholder: bool = True) -> str:
    """
    Remove private reasoning that precedes the visible answer.

    Handles leading reasoning blocks in the common open-weight formats
    (``<think>``, ``<thought>``, ``<thinking>``, ``<reasoning>``,
    ``<seed:think>``, Kimi ``◁think▷``, Mistral ``[THINK]``) and a lone closer
    whose opener the chat template already sent. Literal tags inside visible
    JSON, code, or prose after the answer starts are kept.

    For an unclosed leading opener the later likely answer text is kept; with
    no such text the result is ``RETRY_CONTEXT_EMPTY_PLACEHOLDER`` when
    ``unclosed_placeholder`` is True, otherwise the content after the opener.
    """
    content = (content or "").strip()
    while True:
        for opener, closer in _REASONING_BLOCK_DELIMITERS:
            open_match = opener.match(content)
            if open_match:
                break
        else:
            close_end = _lone_reasoning_close_end(content)
            if close_end < 0:
                return content
            rest = content[close_end:].strip()
            if not rest:
                # A trailing stray closer after a JSON answer is not reasoning;
                # prose that only ends in a closer is reasoning with no answer.
                if content.startswith(("{", "[", "```")):
                    return content
                return RETRY_CONTEXT_EMPTY_PLACEHOLDER if unclosed_placeholder else rest
            content = rest
            continue

        close_match = closer.search(content, open_match.end())
        if close_match:
            content = content[close_match.end():].strip()
            continue

        # Unclosed private block: keep later likely answer text if it exists.
        after_open_tag = content[open_match.end():]
        boundary = _first_likely_visible_boundary(after_open_tag)
        if boundary >= 0:
            content = after_open_tag[boundary:].strip()
            continue

        return RETRY_CONTEXT_EMPTY_PLACEHOLDER if unclosed_placeholder else after_open_tag.strip()


def sanitize_model_output_for_retry_context(raw: str, max_chars: int = 2000) -> str:
    """
    Sanitize raw model output before replaying it as retry context.

    This preserves useful visible failed-output excerpts for conversational retries
    while stripping private reasoning/channel/control tokens that provider chat
    templates may reject or that should not enter MOTO memory/context surfaces.
    """
    if raw is None or isinstance(raw, ReasoningFieldText):
        # Text from a provider reasoning field is private reasoning even when it
        # served as the current reply's answer; it has no tags to strip.
        return RETRY_CONTEXT_EMPTY_PLACEHOLDER

    content = str(raw).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not content:
        return RETRY_CONTEXT_EMPTY_PLACEHOLDER

    original_content = content
    private_marker_seen = bool(
        _has_match_outside_json_strings(_PRIVATE_CHANNEL_PATTERN, content)
        or _has_match_outside_json_strings(_FINAL_CHANNEL_PATTERN, content)
        or _has_match_outside_json_strings(_LEGACY_CHANNEL_BOUNDARY_PATTERN, content)
        or _has_match_outside_json_strings(_BROAD_CONTROL_TOKEN_PATTERN, content)
        or _has_match_outside_json_strings(_LEGACY_CONTROL_TOKEN_PATTERN, content)
        or _has_match_outside_json_strings(_PARTIAL_CONTROL_TOKEN_PATTERN, content)
    )

    # If a Harmony-style final channel is present, only the final-channel payload
    # is reusable answer text. Earlier analysis/thought channels are private.
    final_matches = _find_matches_outside_json_strings(_FINAL_CHANNEL_PATTERN, content)
    if final_matches:
        content = content[final_matches[-1].end():]
    elif _has_match_outside_json_strings(_PRIVATE_CHANNEL_PATTERN, content):
        legacy_boundaries = _find_matches_outside_json_strings(_LEGACY_CHANNEL_BOUNDARY_PATTERN, content)
        if legacy_boundaries:
            content = content[legacy_boundaries[-1].end():]
        else:
            boundary = _first_likely_visible_boundary(content)
            if boundary >= 0:
                content = content[boundary:]
            else:
                return RETRY_CONTEXT_EMPTY_PLACEHOLDER

    content = strip_private_reasoning_prefix(content)
    if content == RETRY_CONTEXT_EMPTY_PLACEHOLDER:
        return content

    # Remove complete and partial provider/private control tokens. Channel labels
    # directly following token shapes are not user-visible answer content.
    content = _strip_control_tokens_outside_json_strings(content)
    content = re.sub(r"(?im)^\s*(analysis|thought|commentary|final)\s*$", "", content)
    content = content.strip()

    if private_marker_seen:
        boundary = _first_likely_visible_boundary(content)
        if boundary > 0:
            content = content[boundary:].strip()

    content = re.sub(r"\n{3,}", "\n\n", content).strip()
    if not content:
        logger.debug("Retry-context sanitizer removed private-only model output")
        return RETRY_CONTEXT_EMPTY_PLACEHOLDER

    if max_chars and max_chars > 0 and len(content) > max_chars:
        content = content[:max_chars].rstrip() + "\n[...sanitized output truncated for retry...]"

    if content != original_content:
        logger.debug(
            "Sanitized retry context output (%d -> %d chars)",
            len(original_content),
            len(content),
        )

    return content or RETRY_CONTEXT_EMPTY_PLACEHOLDER


class JsonObject(dict):
    """A parsed JSON object that remembers keys the model wrote more than once.

    It behaves exactly like ``dict`` (the last duplicate's value wins and keeps
    the first position, as ``json.loads`` does); ``duplicate_keys`` only lets key
    recovery refuse objects whose key order cannot be trusted.
    """

    duplicate_keys: tuple[str, ...] = ()


def _json_object_pairs_hook(pairs: list[tuple[str, Any]]) -> JsonObject:
    result = JsonObject(pairs)
    if len(result) != len(pairs):
        seen: set[str] = set()
        duplicates: list[str] = []
        for key, _value in pairs:
            if key in seen and key not in duplicates:
                duplicates.append(key)
            seen.add(key)
        result.duplicate_keys = tuple(duplicates)
    return result


# Reply fields that hold Lean source rather than prose, in any JSON object. Tactic
# steps come as strings in a list or as objects with a `tactic`/`command` string.
LEAN_SOURCE_FIELDS: frozenset[str] = frozenset(
    {"lean_code", "theorem_header", "tactics", "tactic_steps", "tactic", "command"}
)
# LaTeX commands that start like a JSON "\\n" escape. In Lean source only the
# whole command counts, so "\\nuniverse u" is a line break and then "universe u",
# and only inside a comment: in code "\\nu + 1" is a line break and then "u + 1".
_NEWLINE_LATEX_WORD = r"(?:u|eq|eg|ot|otin|abla|ewline|mid|leq|geq)(?![A-Za-z])"
_DOUBLED_LEAN_ESCAPE_RE = re.compile(rf'\\(?:(n)(?!{_NEWLINE_LATEX_WORD})|(r)(?![A-Za-z])|(t)(?![A-Za-z])|(["\\]))')
_DOUBLED_LEAN_BREAK_RE = re.compile(rf"\\n(?!{_NEWLINE_LATEX_WORD})")
# Character literals such as '\n' (not the prime of a name like h'), escapes, strings.
_LEAN_STRING_RE = re.compile(r"""(?<![\w'])'(?:\\.|[^'\\])'|\\.|"(?:\\.|[^"\\])*\"""", re.DOTALL)


def _lean_field_value_spans(content: str, lean_fields: frozenset[str]) -> list[tuple[int, int]]:
    """Locate the JSON string (or string-only array) values of Lean source fields."""
    if not lean_fields:
        return []
    keys = "|".join(re.escape(name) for name in sorted(lean_fields))
    string = r'"(?:[^"\\]|\\.)*"'
    pattern = rf'"(?:{keys})"\s*:\s*({string}|\[(?:[\s,]|{string})*\])'
    return [match.span(1) for match in re.finditer(pattern, content, re.DOTALL)]


_JSON_STRING_RE = re.compile(r'"(?:[^"\\]|\\.)*"', re.DOTALL)


def _escape_lean_comment_latex(span: str, newline_words: str) -> str:
    r"""Keep ``\n`` LaTeX commands literal in the comments of Lean source strings.

    ``span`` is the raw JSON value of a Lean source field. A ``\n`` that starts a
    whole LaTeX word is that command only inside a ``--`` or ``/- -/`` comment;
    anywhere else it is a line break followed by code, and is left as it is.
    """
    token = re.compile(rf"(?<!\\)\\n(?P<latex>(?:{newline_words})(?![A-Za-z]))?|/-|-/|--")

    def escape_string(string_match: re.Match[str]) -> str:
        block_depth = 0
        line_comment = False

        def visit(match: re.Match[str]) -> str:
            nonlocal block_depth, line_comment
            text = match.group(0)
            if text == "/-":
                if not line_comment:
                    block_depth += 1
            elif text == "-/":
                if block_depth:
                    block_depth -= 1
            elif text == "--":
                if not block_depth:
                    line_comment = True
            elif match.group("latex") and (block_depth or line_comment):
                return "\\" + text
            else:
                line_comment = False
            return text

        return token.sub(visit, string_match.group(0))

    return _JSON_STRING_RE.sub(escape_string, span)


def restore_doubled_lean_line_breaks(code: str) -> str:
    """Undo one extra level of escaping in Lean source that lost its line breaks.

    A model that escapes its code twice sends one long line with the characters
    ``\\n`` where line breaks belong, so the first ``--`` comments out the rest
    of the file. Code that has any real line break, or whose only ``\\n`` is
    inside a string or character literal or a LaTeX command such as ``\\nu``, is
    unchanged.
    """
    if "\n" in code.strip() or "\\n" not in code:
        return code
    outside_strings = _LEAN_STRING_RE.sub(
        lambda match: match.group(0) if match.group(0).startswith("\\") else '""', code
    )
    if not _DOUBLED_LEAN_BREAK_RE.search(outside_strings):
        return code

    def decode(match: re.Match[str]) -> str:
        if match.group(1):
            return "\n"
        if match.group(2):
            return ""
        return "  " if match.group(3) else match.group(4)

    logger.info("Restored doubled-escaped line breaks in a Lean source field (%d chars)", len(code))
    return _DOUBLED_LEAN_ESCAPE_RE.sub(decode, code)


def _restore_lean_fields(value: Any, lean_fields: frozenset[str]) -> None:
    """Restore doubled line breaks in every Lean source field of a parsed reply."""
    if isinstance(value, list):
        for item in value:
            _restore_lean_fields(item, lean_fields)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in lean_fields and isinstance(item, str):
                value[key] = restore_doubled_lean_line_breaks(item)
            elif key in lean_fields and isinstance(item, list):
                value[key] = [
                    restore_doubled_lean_line_breaks(entry) if isinstance(entry, str) else entry
                    for entry in item
                ]
                _restore_lean_fields(value[key], lean_fields)
            else:
                _restore_lean_fields(item, lean_fields)


_JSON_WHITESPACE = " \t\r\n"
_JSON_STRUCTURAL = "{}[],:"
# A stray run may never contain characters that could belong to JSON structure,
# a string, an escape, or a number, nor comment markers: a member the model
# commented out (``// "key": ...``, ``# "key": ...``, ``/* ... */``) must stay
# a syntax failure instead of becoming a real member again.
_STRAY_FORBIDDEN_CHARS = frozenset('"{}[],:\\-.0123456789/#*')
_STRAY_MAX_CHARS = 3
_MAX_SYNTAX_REPAIRS = 5


def _lex_json_tokens(text: str) -> Optional[list[tuple[str, int, int]]]:
    """Split text into ``(kind, start, end)`` tokens; None on an unclosed string.

    Kinds are ``str``, one structural character, or ``bare`` (any other run of
    non-whitespace characters: literals, numbers, or stray characters).
    """
    tokens: list[tuple[str, int, int]] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char in _JSON_WHITESPACE:
            index += 1
            continue
        if char == '"':
            end = index + 1
            while end < length:
                if text[end] == "\\":
                    end += 2
                    continue
                if text[end] == '"':
                    break
                end += 1
            if end >= length:
                return None
            tokens.append(("str", index, end + 1))
            index = end + 1
            continue
        if char in _JSON_STRUCTURAL:
            tokens.append((char, index, index + 1))
            index += 1
            continue
        end = index
        while (
            end < length
            and text[end] not in _JSON_WHITESPACE
            and text[end] != '"'
            and text[end] not in _JSON_STRUCTURAL
        ):
            end += 1
        tokens.append(("bare", index, end))
        index = end
    return tokens


def _decoded_key(text: str) -> str:
    try:
        value = json.loads(text)
    except ValueError:
        return text[1:-1]
    return value if isinstance(value, str) else ""


def _child_path(parent: str, segment: str) -> str:
    if segment.startswith("["):
        return f"{parent}{segment}"
    return f"{parent}.{segment}" if parent else segment


def _plan_syntax_repairs(text: str) -> Optional[tuple[str, list[OutputRepair]]]:
    """Return text with stray key-position characters and trailing commas removed.

    Walks the token stream with a JSON state machine. Only two token kinds may be
    removed: a 1-3 character bare run in object-key position (after ``{`` or
    ``,``) that is followed by whitespace and then a string, and a comma that is
    followed only by whitespace and then ``}`` or ``]``. Any other structural
    surprise refuses the whole repair, and the result must strictly parse with
    every remaining token unchanged.
    """
    tokens = _lex_json_tokens(text)
    if not tokens:
        return None

    removed: set[int] = set()
    repairs: list[OutputRepair] = []
    stack: list[dict[str, Any]] = [{"type": "root", "state": "value", "path": ""}]

    def open_value(frame: dict[str, Any], kind: str) -> Optional[dict[str, Any]]:
        if frame["type"] == "obj":
            path = _child_path(frame["path"], frame["key"])
        elif frame["type"] == "arr":
            path = _child_path(frame["path"], f"[{frame['index']}]")
            frame["index"] += 1
        else:
            path = ""
        frame["state"] = "done" if frame["type"] == "root" else "comma_or_end"
        if kind == "{":
            return {"type": "obj", "state": "key_or_end", "key": "", "path": path}
        if kind == "[":
            return {"type": "arr", "state": "value_or_end", "index": 0, "path": path}
        return None

    for position, (kind, start, end) in enumerate(tokens):
        frame = stack[-1]
        state = frame["state"]
        following = tokens[position + 1] if position + 1 < len(tokens) else None

        if kind == "," and state == "comma_or_end":
            if following is not None and following[0] in ("}", "]"):
                removed.add(position)
                repairs.append(OutputRepair(kind="trailing_comma", item_path=frame["path"]))
            else:
                frame["state"] = "key" if frame["type"] == "obj" else "value"
            continue

        if frame["type"] == "obj" and state in ("key_or_end", "key"):
            if kind == "bare":
                run = text[start:end]
                if (
                    len(run) <= _STRAY_MAX_CHARS
                    and not (set(run) & _STRAY_FORBIDDEN_CHARS)
                    and following is not None
                    and following[0] == "str"
                    and following[1] > end
                    and not text[end:following[1]].strip(_JSON_WHITESPACE)
                ):
                    removed.add(position)
                    repairs.append(OutputRepair(
                        kind="stray_characters",
                        item_path=frame["path"],
                        removed_chars=len(run),
                    ))
                    continue
                return None
            if kind == "str":
                frame["key"] = _decoded_key(text[start:end])
                frame["state"] = "colon"
                continue
            if kind == "}" and state == "key_or_end":
                stack.pop()
                continue
            return None

        if frame["type"] == "obj" and state == "colon":
            if kind != ":":
                return None
            frame["state"] = "value"
            continue

        if state in ("value", "value_or_end"):
            if kind == "]" and state == "value_or_end":
                stack.pop()
                continue
            if kind in ("str", "bare", "{", "["):
                child = open_value(frame, kind)
                if child is not None:
                    stack.append(child)
                continue
            return None

        if state == "comma_or_end":
            if kind == ("}" if frame["type"] == "obj" else "]"):
                stack.pop()
                continue
            return None

        return None

    if len(stack) != 1 or stack[0]["state"] != "done":
        return None
    if not removed or len(removed) > _MAX_SYNTAX_REPAIRS:
        return None

    pieces: list[str] = []
    cursor = 0
    for position in sorted(removed):
        _kind, start, end = tokens[position]
        pieces.append(text[cursor:start])
        cursor = end
    pieces.append(text[cursor:])
    repaired = "".join(pieces)

    try:
        json.loads(repaired)
    except ValueError:
        return None
    repaired_tokens = _lex_json_tokens(repaired) or []
    kept = [text[start:end] for index, (_kind, start, end) in enumerate(tokens) if index not in removed]
    if kept != [repaired[start:end] for _kind, start, end in repaired_tokens]:
        return None
    return repaired, repairs


def _apply_syntax_repairs(content: str, repairs: Optional[list]) -> str:
    """Last-resort visible syntax repairs for otherwise complete JSON."""
    try:
        json.loads(content)
        return content
    except ValueError:
        pass
    planned = _plan_syntax_repairs(content)
    if planned is None:
        return content
    repaired, applied = planned
    logger.info(
        "Normalized model JSON syntax: %s (%s)",
        [repair.as_payload() for repair in applied],
        _content_diagnostics(content),
    )
    if repairs is not None:
        repairs.extend(applied)
    return repaired


def sanitize_json_response(
    raw_content: str,
    *,
    escape_newline_latex_commands: bool = True,
    allow_repairs: bool = True,
    repairs: Optional[list] = None,
    lean_fields: frozenset[str] = LEAN_SOURCE_FIELDS,
) -> str:
    """
    Sanitize JSON response to handle LaTeX expressions and invalid escape sequences.
    
    Models often generate LaTeX math notation (\\(, \\), \\[, \\], \\tau, etc.) which
    creates invalid JSON escape sequences. Additionally, some models prepend control
    tokens (e.g., <|channel|>, <|constrain|>, <|message|>) or reasoning tokens
    (e.g., <think>...</think>) before JSON output. Some models also wrap JSON in
    markdown code blocks (```json\n...\n```).
    
    This function preprocesses the content to handle all these issues.
    
    Strategy:
    1. Strip markdown code blocks (```json ... ```)
    2. Strip reasoning tokens (<think>...</think>)
    3. Strip control tokens and any prefix before first { or [
    4. Detect and REJECT truncated JSON (raise ValueError if incomplete)
    5. Pre-escape dangerous LaTeX commands (\\to, \\text, \\tau, etc.)
    6. Handle control characters in strings only
    
    IMPORTANT: This function NO LONGER repairs truncated JSON. If the response
    is incomplete (unclosed braces/brackets/strings or trailing newline spam),
    it raises ValueError. Agents handle this by retrying with feedback asking
    for more concise output, or, when a finished reply only doubled a closing
    quote, for correct quoting.
    
    Args:
        raw_content: Raw string from LLM
        escape_newline_latex_commands: When False, skip only the pre-escapes of
            LaTeX commands that start with ``\\n`` (\\nabla, \\newline, \\notin,
            \\neq, \\neg, \\not, \\nu), so a JSON ``\\n`` line break before a word
            such as "using" stays a line break. For callers whose model text
            carries no raw LaTeX math (it is masked as placeholders).
        allow_repairs: When True (default), ``repairs`` is a list, and the text
            still fails strict parsing after every step above, drop 1-3 stray
            characters that sit outside strings in object-key position and
            remove trailing commas, but only when the result parses strictly
            with every other token unchanged. Never runs on truncated output
            (step 4.8 raises first).
        repairs: Optional list that receives one ``OutputRepair`` per applied
            normalization. Repairs run only when it is supplied, so a caller
            that cannot publish them (``model_output_normalized``) never gets
            them silently.
        lean_fields: Names of reply fields holding Lean source. There a
            ``\\n`` escape is a LaTeX command only when the whole word is one
            (\\nu, not \\nuniverse) and it sits inside a Lean comment.

    Returns:
        Sanitized JSON string ready for parsing
    """
    if not raw_content or not raw_content.strip():
        return raw_content
    
    # STEP 0: Drop private reasoning before the answer (leading blocks in the
    # common open-weight formats, or a lone closer whose opener the chat
    # template sent), so a JSON draft written while thinking is never taken as
    # the answer.
    content = strip_private_reasoning_prefix(raw_content, unclosed_placeholder=False)

    # STEP 1: Strip reasoning/thinking tokens (<think>...</think>)
    # Used by DeepSeek R1 and similar reasoning models
    # Do this FIRST since thinking tokens often appear before markdown blocks
    # Use case-insensitive matching and multiple passes to ensure complete removal
    think_pattern = r'<think>.*?</think>'
    original_len = len(content)
    
    # Multiple passes to handle nested or malformed thinking blocks
    max_iterations = 3
    for _ in range(max_iterations):
        if re.search(think_pattern, content, re.DOTALL | re.IGNORECASE):
            content = re.sub(think_pattern, '', content, flags=re.DOTALL | re.IGNORECASE).strip()
        else:
            break
    
    if len(content) < original_len:
        logger.debug(f"Stripped <think>...</think> reasoning tokens ({original_len} -> {len(content)} chars)")
        logger.debug("Content after think removal redacted (%s)", _content_diagnostics(content))
    
    # Extra safety: Remove any remaining thinking-related tags
    content = re.sub(r'</think\s*>', '', content, flags=re.IGNORECASE).strip()
    content = re.sub(r'<think\s*>', '', content, flags=re.IGNORECASE).strip()
    
    # STEP 2: Strip markdown code blocks (```json\n...\n``` or ```\n...\n```)
    # Pattern: ```json (or just ```) followed by content followed by ```
    if content.startswith('```'):
        # Find the closing ```
        lines = content.split('\n')
        if len(lines) > 2:
            # First line is ```json or ```
            # Find the line with closing ```
            closing_index = -1
            for i in range(1, len(lines)):  # Start from line 1 (after opening ```)
                if lines[i].strip() == '```':
                    closing_index = i
                    break
            
            if closing_index > 0:
                # Extract content between the code block markers
                # Skip first line (```json or ```)
                # Extract up to (but not including) closing ```
                # Then append any remaining lines after closing ```
                start_line = 1
                end_line = closing_index
                content_lines = lines[start_line:end_line]
                
                # If there's content after the closing ```, append it
                if closing_index + 1 < len(lines):
                    # Join remaining lines (skip empty lines immediately after ```)
                    remaining = '\n'.join(lines[closing_index + 1:]).strip()
                    if remaining:
                        # Add newlines to separate from extracted content
                        content_lines.append('')
                        content_lines.append('')
                        content_lines.append(remaining)
                
                content = '\n'.join(content_lines).strip()
                logger.debug(f"Stripped markdown code block wrapper")
    
    # STEP 3: Strip private channel transcripts and control tokens that some models emit
    # Common patterns: <|channel|>...<|message|>, <|constrain|>JSON, etc.
    # Some models emit these BEFORE the JSON, some WITHIN the content
    # Strategy: Remove ALL control token patterns using regex
    
    original_content = content
    content = _strip_leading_private_channel_for_json(content).strip()
    content = _strip_control_tokens_outside_json_strings(content).strip()
    if content != original_content:
        logger.debug(
            "Stripped control tokens: before=(%s), after=(%s)",
            _content_diagnostics(original_content),
            _content_diagnostics(content),
        )
    
    # STEP 4: Extract only the first complete JSON object if multiple exist
    # Some models (especially reasoning models) may output multiple JSON objects
    # We only want the first valid one
    # Find JSON start position
    json_start = -1
    for i, char in enumerate(content):
        if char in ['{', '[']:
            json_start = i
            break
    
    # If no JSON start found, raise explicit error
    if json_start < 0:
        logger.warning(f"No JSON start character found in content (length={len(content)})")
        logger.warning("Content preview redacted (%s)", _content_diagnostics(content))
        
        # NEW: Don't continue - this is pure reasoning text with no JSON
        # Raise explicit error for retry mechanism
        raise ValueError(
            f"No JSON found in response - only conversational reasoning text "
            f"({len(content)} chars). Model likely hit max_tokens before writing JSON. "
            "Raw content preview is withheld from retry prompts; use logs for diagnostics."
        )
    else:
        # Strip everything before the JSON start (handles reasoning models that output
        # plain text reasoning without <think> tags before the JSON)
        if json_start > 0:
            stripped_prefix = content[:json_start]
            content = content[json_start:]
            json_start = 0  # Reset to 0 since we stripped the prefix
            logger.debug(f"Stripped {len(stripped_prefix)} chars of non-JSON prefix")
            logger.debug("Stripped prefix preview redacted (%s)", _content_diagnostics(stripped_prefix))
    
    if json_start >= 0:
        try:
            # Try to find where the first JSON object ends
            # Use a simple brace counter for objects or bracket counter for arrays
            start_char = content[json_start] if json_start < len(content) else ''
            if start_char == '{':
                # Track opening/closing braces
                brace_count = 0
                in_string = False
                escape_next = False
                end_pos = -1
                
                for i in range(json_start, len(content)):
                    char = content[i]
                    if escape_next:
                        escape_next = False
                        continue
                    
                    if char == '\\':
                        escape_next = True
                        continue
                    
                    if char == '"' and not in_string:
                        in_string = True
                    elif char == '"' and in_string:
                        in_string = False
                    elif char == '{' and not in_string:
                        brace_count += 1
                    elif char == '}' and not in_string:
                        brace_count -= 1
                        if brace_count == 0:
                            end_pos = i + 1
                            break
                
                # If we found the end of the first JSON object, extract only that
                if end_pos > 0 and end_pos < len(content):
                    original_length = len(content)
                    content = content[:end_pos]
                    logger.debug(f"Extracted first JSON object (truncated from {original_length} to {end_pos} chars)")
                elif end_pos == -1 and brace_count > 0:
                    # JSON object was never closed - model hit max_tokens
                    last_complete = content.rfind('",')
                    last_complete_context = ""
                    if last_complete > json_start:
                        last_complete_context = f"Last completed property at char {last_complete}: ...{repr(content[max(0,last_complete-50):last_complete+50])}..."
                    
                    _raise_incomplete_json(
                        content,
                        open_braces=brace_count,
                        open_brackets=0,
                        in_string=in_string,
                        detail=last_complete_context,
                    )
            
            elif start_char == '[':
                # Track opening/closing brackets
                bracket_count = 0
                in_string = False
                escape_next = False
                end_pos = -1
                
                for i in range(json_start, len(content)):
                    char = content[i]
                    if escape_next:
                        escape_next = False
                        continue
                    
                    if char == '\\':
                        escape_next = True
                        continue
                    
                    if char == '"' and not in_string:
                        in_string = True
                    elif char == '"' and in_string:
                        in_string = False
                    elif char == '[' and not in_string:
                        bracket_count += 1
                    elif char == ']' and not in_string:
                        bracket_count -= 1
                        if bracket_count == 0:
                            end_pos = i + 1
                            break
                
                # If we found the end of the first JSON array, extract only that
                if end_pos > 0 and end_pos < len(content):
                    original_length = len(content)
                    content = content[:end_pos]
                    logger.debug(f"Extracted first JSON array (truncated from {original_length} to {end_pos} chars)")
                elif end_pos == -1 and bracket_count > 0:
                    # JSON array was never closed - model hit max_tokens
                    _raise_incomplete_json(
                        content,
                        open_braces=0,
                        open_brackets=bracket_count,
                        in_string=in_string,
                    )
        
        except Exception as e:
            # If extraction fails, continue with full content
            logger.debug(f"Failed to extract first JSON object: {e}")
    
    # Safety check: ensure content is not empty after preprocessing
    if not content or not content.strip():
        logger.error(f"Sanitization resulted in empty content! Original length: {len(raw_content)}")
        logger.error("Original content preview redacted (%s)", _content_diagnostics(raw_content))
        # Return original content and let the caller handle the error
        return raw_content.strip()
    
    # STEP 4.7: Fix common invalid \uXXXX patterns from LaTeX
    # Pattern: \u{widehat}, \u{infty}, etc. → these are NOT valid \uXXXX Unicode escapes
    # Replace \u{ with \\u{ to escape the backslash
    
    # Fix \u{word} patterns (invalid Unicode escapes from LaTeX)
    invalid_unicode_pattern = r'\\u\{([a-zA-Z]+)\}'
    if re.search(invalid_unicode_pattern, content):
        content = re.sub(invalid_unicode_pattern, r'\\\\u{\1}', content)
        logger.debug("Fixed invalid \\u{...} LaTeX patterns")
    
    # Fix other common invalid \uXXXX where XXXX is not exactly 4 hex digits
    # Valid: \u03B1, \u0041
    # Invalid: \uinfty, \uphi, \uwidehat
    invalid_u_escape = r'\\u([^0-9a-fA-F{])'  # \u followed by non-hex (except opening brace)
    if re.search(invalid_u_escape, content):
        content = re.sub(invalid_u_escape, r'\\\\u\1', content)
        logger.debug("Fixed invalid \\u escape sequences")
    
    # STEP 4.8: Detect truncation patterns and REJECT (no repair)
    # Two patterns indicate truncation:
    # 1. Trailing newline spam (\n\n\n... or \\n\\n\\n...)
    # 2. Incomplete JSON structure (unclosed braces/brackets/strings)
    
    # Check for trailing spam patterns
    trailing_newline_match = re.search(r'((?:\\n){10,})$', content)
    if not trailing_newline_match:
        trailing_newline_match = re.search(r'(\n{10,})$', content)
    
    if trailing_newline_match:
        matched_text = trailing_newline_match.group(1)
        newline_count = len(matched_text) // 2 if matched_text.startswith('\\n') else len(matched_text)
        logger.error(
            f"JSON TRUNCATION DETECTED: Trailing newline spam pattern detected. "
            f"{newline_count} consecutive newlines at end of response (length: {len(content)} chars). "
            f"This indicates model hit max_tokens and filled remaining space with newlines."
        )
        raise ValueError(
            f"JSON response truncated at max_tokens: detected {newline_count} consecutive newlines "
            f"at end of {len(content)} char response. Model needs to generate more concise output."
        )
    
    # Check for incomplete JSON structure (backup check for other truncation patterns)
    # Track braces/brackets/strings to detect incomplete structure
    open_braces = 0
    open_brackets = 0
    in_string = False
    escape_next = False
    
    for char in content:
        if escape_next:
            escape_next = False
            continue
        if char == '\\':
            escape_next = True
            continue
        if char == '"':
            in_string = not in_string
        elif not in_string:
            if char == '{':
                open_braces += 1
            elif char == '}':
                open_braces -= 1
            elif char == '[':
                open_brackets += 1
            elif char == ']':
                open_brackets -= 1
    
    # If JSON structure is incomplete, raise error
    if open_braces != 0 or open_brackets != 0 or in_string:
        _raise_incomplete_json(
            content,
            open_braces=open_braces,
            open_brackets=open_brackets,
            in_string=in_string,
        )
    
    # STEP 5a: Pre-escape DANGEROUS LaTeX commands that start with valid JSON escape characters
    # This MUST happen BEFORE any json.loads() attempt, including the fast path!
    # 
    # These commands cause the parser to incorrectly interpret them as valid JSON escapes:
    #   \beta (looks like \b backspace + "eta")
    #   \frac (looks like \f form-feed + "rac") 
    #   \nu (looks like \n newline + "u")
    #   \tau (looks like \t tab + "au")
    #   \to (looks like \t tab + "o")  <-- CRITICAL: Very common in math!
    #   \text (looks like \t tab + "ext")  <-- CRITICAL: Very common in math!
    #   \rightarrow (looks like \r carriage-return + "ightarrow")
    # 
    # IMPORTANT: We only pre-escape these specific dangerous patterns, not all LaTeX.
    # The character-by-character parser will handle other LaTeX like \pi, \phi, etc.
    
    # List of dangerous LaTeX commands that start with valid JSON escape characters
    # Format: (pattern to match, safe replacement)
    # NOTE: Order matters for overlapping patterns - longer patterns first!
    # 
    # CRITICAL: Each pattern uses (?<!\\) negative lookbehind to ONLY match
    # unescaped backslashes. Without this, when a model properly escapes its JSON
    # (outputting \\begin), the regex matches \begin WITHIN \\begin and creates
    # \\\begin, which json.loads() then interprets as \ + backspace + egin.
    # The lookbehind ensures \\begin (already escaped) is left untouched.
    dangerous_latex_commands = [
        # Commands starting with \b (backspace) - longer patterns first
        (r'(?<!\\)\\boldsymbol', r'\\\\boldsymbol'),
        (r'(?<!\\)\\bigotimes', r'\\\\bigotimes'),
        (r'(?<!\\)\\bigoplus', r'\\\\bigoplus'),
        (r'(?<!\\)\\bigcap', r'\\\\bigcap'),
        (r'(?<!\\)\\bigcup', r'\\\\bigcup'),
        (r'(?<!\\)\\binom', r'\\\\binom'),
        (r'(?<!\\)\\boxed', r'\\\\boxed'),
        (r'(?<!\\)\\begin', r'\\\\begin'),
        (r'(?<!\\)\\beta', r'\\\\beta'),
        (r'(?<!\\)\\bar', r'\\\\bar'),
        (r'(?<!\\)\\big', r'\\\\big'),
        # Commands starting with \f (form-feed)
        (r'(?<!\\)\\forall', r'\\\\forall'),
        (r'(?<!\\)\\frac', r'\\\\frac'),
        # Commands starting with \n (newline) - longer patterns first
        (r'(?<!\\)\\nabla', r'\\\\nabla'),
        (r'(?<!\\)\\newline', r'\\\\newline'),
        (r'(?<!\\)\\notin', r'\\\\notin'),
        (r'(?<!\\)\\neq', r'\\\\neq'),
        (r'(?<!\\)\\neg', r'\\\\neg'),
        (r'(?<!\\)\\not', r'\\\\not'),
        (r'(?<!\\)\\nu', r'\\\\nu'),
        # Commands starting with \t (tab) - longer patterns first
        # CRITICAL: These are extremely common in mathematical LaTeX!
        (r'(?<!\\)\\textbf', r'\\\\textbf'),
        (r'(?<!\\)\\textit', r'\\\\textit'),
        (r'(?<!\\)\\textrm', r'\\\\textrm'),
        (r'(?<!\\)\\textsc', r'\\\\textsc'),
        (r'(?<!\\)\\textsf', r'\\\\textsf'),
        (r'(?<!\\)\\texttt', r'\\\\texttt'),
        (r'(?<!\\)\\triangle', r'\\\\triangle'),
        (r'(?<!\\)\\times', r'\\\\times'),
        (r'(?<!\\)\\tilde', r'\\\\tilde'),
        (r'(?<!\\)\\theta', r'\\\\theta'),
        (r'(?<!\\)\\text', r'\\\\text'),
        (r'(?<!\\)\\top', r'\\\\top'),
        (r'(?<!\\)\\tau', r'\\\\tau'),
        (r'(?<!\\)\\to', r'\\\\to'),  # CRITICAL: Very common arrow command!
        # Commands starting with \r (carriage-return) - longer patterns first
        (r'(?<!\\)\\rightarrow', r'\\\\rightarrow'),
        (r'(?<!\\)\\Rightarrow', r'\\\\Rightarrow'),
        (r'(?<!\\)\\right', r'\\\\right'),
        (r'(?<!\\)\\rho', r'\\\\rho'),
        (r'(?<!\\)\\real', r'\\\\real'),
        (r'(?<!\\)\\ref', r'\\\\ref'),
        # Commands starting with \u (unicode escape prefix)
        # Note: \uXXXX is handled separately, but these are LaTeX commands
        (r'(?<!\\)\\upsilon', r'\\\\upsilon'),
        (r'(?<!\\)\\underset', r'\\\\underset'),
        (r'(?<!\\)\\underline', r'\\\\underline'),
        (r'(?<!\\)\\uparrow', r'\\\\uparrow'),
    ]
    if not escape_newline_latex_commands:
        dangerous_latex_commands = [
            entry for entry in dangerous_latex_commands if not entry[0].startswith(r'(?<!\\)\\n')
        ]

    # Apply pre-escaping for dangerous LaTeX commands
    # We do this BEFORE any json.loads() attempt to prevent misinterpretation
    newline_prefix = r'(?<!\\)\\n'
    newline_words = "|".join(
        pattern[len(newline_prefix):]
        for pattern, _replacement in dangerous_latex_commands
        if pattern.startswith(newline_prefix)
    )

    def pre_escape(text: str, *, lean_source: bool) -> str:
        if lean_source and newline_words:
            text = _escape_lean_comment_latex(text, newline_words)
        for pattern, replacement in dangerous_latex_commands:
            if lean_source and pattern.startswith(newline_prefix):
                continue
            text = re.sub(pattern, replacement, text)
        return text

    pieces: list[str] = []
    position = 0
    for start, end in _lean_field_value_spans(content, lean_fields):
        pieces.append(pre_escape(content[position:start], lean_source=False))
        pieces.append(pre_escape(content[start:end], lean_source=True))
        position = end
    pieces.append(pre_escape(content[position:], lean_source=False))
    sanitized = "".join(pieces)

    if sanitized != content:
        logger.debug("Pre-escaped dangerous LaTeX commands that start with JSON escape chars")
    
    # Fast path: try parsing as-is first (AFTER pre-escaping dangerous LaTeX)
    try:
        json.loads(sanitized)
        return sanitized  # Already valid
    except json.JSONDecodeError:
        pass  # Need further sanitization
    
    # STEP 5b: Robust escape handling for remaining LaTeX expressions
    # Parse character-by-character to properly handle all remaining escape sequences
    # (e.g., \pi, \phi, \epsilon, \alpha, \gamma, \delta, etc.)
    
    def robust_escape_latex(text):
        r"""
        Parse JSON string and escape invalid backslash sequences.
        Handles complex nested LaTeX like \\phi_{\\\\\\pi_v} correctly.
        
        Strategy:
        - Track if we're inside a JSON string value (between quotes)
        - Inside strings: Replace \X where X is not a valid JSON escape with \\X
        - Outside strings: Preserve structural JSON (braces, brackets, commas)
        - Valid JSON escapes: ", \, /, b, f, n, r, t, uXXXX
        
        NOTE: This function expects dangerous LaTeX commands (\beta, \frac, \nu, \tau, \rightarrow)
        to have been pre-escaped before calling. It handles other LaTeX safely.
        """
        result = []
        i = 0
        in_string = False
        
        while i < len(text):
            char = text[i]
            
            # Toggle string state on unescaped quotes
            if char == '"':
                # Check if this quote is escaped by counting preceding backslashes
                num_backslashes = 0
                j = i - 1
                while j >= 0 and text[j] == '\\':
                    num_backslashes += 1
                    j -= 1
                
                # Quote is unescaped if preceded by even number of backslashes (including 0)
                if num_backslashes % 2 == 0:
                    in_string = not in_string
                
                result.append(char)
                i += 1
                continue
            
            # Handle backslashes inside strings
            if in_string and char == '\\':
                # Look at next character to determine if this is a valid escape
                if i + 1 < len(text):
                    next_char = text[i + 1]
                    
                    # Check if this is already an escaped backslash (\\)
                    if next_char == '\\':
                        # This is \\, which is a valid escaped backslash - pass through both
                        result.append(char)
                        result.append(next_char)
                        i += 2
                        continue
                    
                    # Valid JSON escape sequences  
                    if next_char in '"\\/':
                        # \", \\, \/ - valid escapes, keep as-is
                        result.append(char)
                        i += 1
                        continue
                    
                    # For b, f, n, r, t - these COULD be valid JSON escapes,
                    # but the dangerous LaTeX commands should have been pre-escaped.
                    # If we see \n, \t, etc. at this point, they're likely actual JSON escapes.
                    if next_char in 'bfnrt':
                        # Trust that pre-escaping handled dangerous LaTeX
                        # This is likely a real JSON escape
                        result.append(char)
                        i += 1
                        continue
                    
                    # Check for valid \uXXXX (4 hex digits)
                    if next_char == 'u':
                        if i + 5 < len(text):
                            hex_chars = text[i+2:i+6]
                            try:
                                int(hex_chars, 16)  # Valid hex
                                result.append(char)  # Keep original backslash
                                i += 1
                                continue
                            except ValueError:
                                # Not valid \uXXXX - escape it
                                result.append('\\\\')
                                i += 1
                                continue
                        else:
                            # Not enough chars for \uXXXX - escape it
                            result.append('\\\\')
                            i += 1
                            continue
                    
                    # Invalid escape - need to escape the backslash
                    # This handles remaining LaTeX like \pi, \phi, \epsilon, etc.
                    result.append('\\\\')
                    i += 1
                    continue
                else:
                    # Backslash at end of string - escape it
                    result.append('\\\\')
                    i += 1
                    continue
            
            # Outside strings or non-backslash characters - keep as-is
            result.append(char)
            i += 1
        
        return ''.join(result)
    
    sanitized = robust_escape_latex(sanitized)
    
    # STEP 6: Escape raw control characters (ASCII 0x00-0x1F) ONLY INSIDE STRING VALUES
    # These cause "Invalid control character" errors in json.loads()
    # 
    # CRITICAL: We must ONLY escape control chars inside JSON strings, NOT structural whitespace!
    # Structural whitespace (newlines/tabs between tokens) is valid JSON and must be preserved.
    # 
    # Strategy: Parse character by character, track whether we're inside a string value,
    # and only escape control chars when inside strings.
    try:
        json.loads(sanitized)
        return sanitized  # Already valid after LaTeX fix
    except json.JSONDecodeError as e:
        if "control character" in str(e).lower():
            def escape_control_chars_in_strings(s):
                """Escape control characters ONLY inside JSON string values, preserving structural whitespace."""
                result = []
                in_string = False
                escape_next = False
                
                for char in s:
                    code = ord(char)
                    
                    if escape_next:
                        # Previous char was backslash, this char is escaped
                        result.append(char)
                        escape_next = False
                        continue
                    
                    if char == '\\' and in_string:
                        # Backslash inside string - next char is escaped
                        result.append(char)
                        escape_next = True
                        continue
                    
                    if char == '"' and not escape_next:
                        # Quote toggles string state
                        in_string = not in_string
                        result.append(char)
                        continue
                    
                    # Control characters: 0x00-0x1F (excluding common whitespace outside strings)
                    if code < 0x20:
                        if in_string:
                            # Inside string - escape the control character
                            if code == 0x09:    # Tab -> \t
                                result.append('\\t')
                            elif code == 0x0A:  # Newline -> \n
                                result.append('\\n')
                            elif code == 0x0D:  # Carriage return -> \r
                                result.append('\\r')
                            else:
                                # Other control chars -> \uXXXX
                                result.append(f'\\u{code:04x}')
                        else:
                            # Outside string - preserve structural whitespace
                            # Only preserve newline, tab, carriage return as structural whitespace
                            if code in (0x09, 0x0A, 0x0D):
                                result.append(char)
                            else:
                                # Other control chars outside strings - escape them
                                result.append(f'\\u{code:04x}')
                    else:
                        result.append(char)
                
                return ''.join(result)
            
            sanitized = escape_control_chars_in_strings(sanitized)
            logger.debug("Escaped raw control characters in JSON string values (preserved structural whitespace)")

    # STEP 7: Last-resort visible syntax normalizations (stray characters in
    # key position, trailing commas), verified by a strict reparse. They run
    # only for callers that collect them in ``repairs`` so every applied
    # repair can be published; other callers keep strict parsing.
    if allow_repairs and repairs is not None:
        sanitized = _apply_syntax_repairs(sanitized, repairs)
    return sanitized


def parse_json(
    response_content: str,
    *,
    escape_newline_latex_commands: bool = True,
    allow_repairs: bool = True,
    repairs: Optional[list] = None,
    lean_fields: frozenset[str] = LEAN_SOURCE_FIELDS,
) -> dict:
    """
    Parse JSON response from LLM with sanitization.

    Handles common LLM output quirks like reasoning tokens, markdown blocks,
    control tokens, and LaTeX escape sequences.

    Args:
        response_content: Raw response string to parse
        escape_newline_latex_commands: Passed to ``sanitize_json_response``;
            False keeps JSON ``\\n`` escapes before words such as "using" or
            "neg..." as line breaks instead of reading them as LaTeX commands.
        allow_repairs: Passed to ``sanitize_json_response``; False accepts only
            JSON the model wrote correctly.
        repairs: Optional list receiving one ``OutputRepair`` per applied
            syntax normalization; repairs run only when it is supplied.
        lean_fields: Names of reply fields holding Lean source, whose line
            breaks are kept (or restored when the model escaped them twice).

    Returns:
        Parsed JSON dict. Every object is a ``JsonObject`` (a plain ``dict``
        subclass) whose ``duplicate_keys`` names keys written more than once.
        
    Raises:
        json.JSONDecodeError: If parsing fails after sanitization
        ValueError: If response is empty or too short
    """
    # Handle dict responses that are already parsed
    if isinstance(response_content, dict):
        logger.debug("parse_json: Received already-parsed dict, returning as-is")
        return response_content
    
    # Handle non-string responses
    if not isinstance(response_content, str):
        logger.error(f"parse_json: Received non-string response of type {type(response_content)}")
        raise ValueError(f"Expected string or dict, got {type(response_content)}")
    
    # Check for empty or whitespace-only response
    if not response_content or not response_content.strip():
        logger.error("parse_json: Received empty or whitespace-only response")
        raise ValueError("Empty or whitespace-only response")
    
    # Check for anomalously short response
    if len(response_content.strip()) < 10:
        logger.error(f"parse_json: Response too short ({len(response_content)} chars)")
        logger.error("Short response content redacted (%s)", _content_diagnostics(response_content))
        raise ValueError(f"Response too short ({len(response_content)} chars)")
    
    # Sanitize and parse
    try:
        sanitized_content = sanitize_json_response(
            response_content,
            escape_newline_latex_commands=escape_newline_latex_commands,
            allow_repairs=allow_repairs,
            repairs=repairs,
            lean_fields=lean_fields,
        )
        result = json.loads(sanitized_content, object_pairs_hook=_json_object_pairs_hook)
        _restore_lean_fields(result, lean_fields)
    except ValueError as e:
        # Handle explicit "No JSON found" errors from sanitization
        if "No JSON found" in str(e):
            logger.error("🚨 MODEL OUTPUT CONTAINS NO JSON STRUCTURE")
            logger.error(f"This indicates the model spent all tokens on reasoning text")
            logger.error(f"Consider: shorter prompts, or explicit 'JSON ONLY' instruction")
        logger.error(f"parse_json: {e}")
        raise
    except json.JSONDecodeError as e:
        # Enhanced error logging for JSON decode failures
        error_msg = str(e)
        
        # Detect common truncation patterns
        is_likely_truncated = False
        truncation_hints = []
        
        if "unterminated string" in error_msg.lower():
            is_likely_truncated = True
            truncation_hints.append("unterminated string (string never closed)")
        
        if "expecting" in error_msg.lower() and "eof" in error_msg.lower():
            is_likely_truncated = True
            truncation_hints.append("unexpected end of data")
        
        # Check for unclosed braces/brackets at end
        stripped = sanitized_content.rstrip()
        if stripped and stripped[-1] not in '}]':
            is_likely_truncated = True
            truncation_hints.append("JSON doesn't end with } or ]")
        
        # Count unclosed braces/brackets (rough check)
        open_braces = sanitized_content.count('{') - sanitized_content.count('}')
        open_brackets = sanitized_content.count('[') - sanitized_content.count(']')
        if open_braces > 0 or open_brackets > 0:
            is_likely_truncated = True
            if open_braces > 0:
                truncation_hints.append(f"{open_braces} unclosed braces")
            if open_brackets > 0:
                truncation_hints.append(f"{open_brackets} unclosed brackets")
        
        # Log the error with enhanced diagnostics
        logger.error(f"parse_json: JSON decode failed - {e}")
        
        if is_likely_truncated:
            logger.error(f"🚨 LIKELY TRUNCATED LLM OUTPUT: {', '.join(truncation_hints)}")
            logger.error("This usually means the LLM hit max_tokens limit before completing the JSON response")
        
        logger.error("Original response content redacted (%s)", _content_diagnostics(response_content))
        logger.error("Sanitized content redacted (%s)", _content_diagnostics(sanitized_content))
        logger.error(f"Error position: line {e.lineno}, column {e.colno}, char {e.pos}")
        raise
    except Exception as e:
        # Catch any other parsing errors
        logger.error(f"parse_json: Unexpected error during parsing - {type(e).__name__}: {e}")
        logger.error("Response content redacted (%s)", _content_diagnostics(response_content))
        raise
    
    # Handle array responses - extract first element
    if isinstance(result, list):
        if len(result) > 0:
            logger.warning("LLM returned array instead of object - using first element")
            result = result[0]
        else:
            logger.error("parse_json: LLM returned empty array")
            raise ValueError("LLM returned empty array")
    
    return result
