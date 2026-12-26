"""Shared integrity checks for Lean 4 proof outputs."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from backend.autonomous.prompts.proof_prompts import build_proof_statement_alignment_prompt
from backend.shared.api_client_manager import RetryableProviderError, api_client_manager
from backend.shared.config import rag_config, system_config
from backend.shared.json_parser import parse_json
from backend.shared.lean4_client import LeanAxiomAudit, get_lean4_client
from backend.shared.response_extraction import extract_message_text
from backend.shared.model_error_utils import is_non_retryable_model_error
from backend.shared.proof_outline import blank_comments
from backend.shared.utils import count_tokens

logger = logging.getLogger(__name__)

_LEAN_DECL_NAME = r"(?:[A-Za-z_][A-Za-z0-9_'.]*|«[^»]+»)"

_DECLARATION_DEVICE_COMMAND_RE = re.compile(
    r"^\s*(?:@\[[^\]]+\]\s*)*(?:private\s+|protected\s+|noncomputable\s+|unsafe\s+)*"
    r"(axiom|constant|opaque)\b(?P<body>.*?)"
    r"(?=^\s*(?:@\[[^\]]+\]\s*)*(?:private\s+|protected\s+|noncomputable\s+|unsafe\s+)*"
    r"(?:axiom|constant|opaque|theorem|lemma|def|example|import|namespace|section|end|open|"
    r"variable|variables|structure|class|inductive|instance|abbrev)\b|\Z)",
    re.MULTILINE | re.DOTALL,
)
_DECLARATION_NAME_RE = re.compile(_LEAN_DECL_NAME)
_DECLARATION_BINDER_RE = re.compile(rf"\(\s*({_LEAN_DECL_NAME}(?:\s+{_LEAN_DECL_NAME})*)\s*:")
_DECLARATION_LEADING_NAMES_RE = re.compile(rf"^\s*({_LEAN_DECL_NAME}(?:\s+{_LEAN_DECL_NAME})*)\s*(?::|:=|where\b|$)")


@dataclass
class LeanProofIntegrityResult:
    """Result of non-Lean integrity checks applied after Lean accepts code."""
    valid: bool
    reason: str = ""
    category: str = "ok"
    introduced_devices: list[str] = field(default_factory=list)
    matches_intended: Optional[bool] = None
    actual_theorem_statement: str = ""
    actual_theorem_name: str = ""
    relationship_to_candidate: str = ""
    downshift_reason: str = ""


def strip_lean_comments_and_strings(code: str) -> str:
    """Best-effort removal of comments and string literals before source scanning."""
    without_block_comments = re.sub(r"/-.*?-/", " ", code or "", flags=re.DOTALL)
    without_line_comments = re.sub(r"--[^\n]*", " ", without_block_comments)
    return re.sub(r'"(?:\\.|[^"\\])*"', ' "" ', without_line_comments)


def find_declaration_devices(code: str) -> set[tuple[str, str]]:
    """Return axiom/constant/opaque declarations found in Lean source."""
    devices: set[tuple[str, str]] = set()
    for match in _DECLARATION_DEVICE_COMMAND_RE.finditer(strip_lean_comments_and_strings(code)):
        kind = match.group(1)
        body = match.group("body") or ""
        names: list[str] = []

        for binder_match in _DECLARATION_BINDER_RE.finditer(body):
            names.extend(name.group(0) for name in _DECLARATION_NAME_RE.finditer(binder_match.group(1)))

        if not names:
            leading_match = _DECLARATION_LEADING_NAMES_RE.match(body)
            if leading_match:
                names.extend(name.group(0) for name in _DECLARATION_NAME_RE.finditer(leading_match.group(1)))

        for name in names:
            devices.add((kind, name))
    return devices


def find_introduced_declaration_devices(lean_code: str, allowed_baseline: str = "") -> list[str]:
    """Return declaration devices present in ``lean_code`` but absent from baseline."""
    allowed = find_declaration_devices(allowed_baseline)
    introduced: list[str] = []
    for kind, name in sorted(find_declaration_devices(lean_code)):
        if (kind, name) not in allowed:
            introduced.append(f"{kind} {name}")
    return introduced


# Source-level shortcuts the kernel axiom audit would reject anyway (or, for
# `#exit`, could not audit). Spotting them in the text rejects the attempt
# before Lean runs.
_PROOF_SHORTCUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("native_decide", re.compile(r"(?<![A-Za-z0-9_'.])native_decide(?![A-Za-z0-9_'])")),
    ("decide +native", re.compile(r"(?<![A-Za-z0-9_'.])decide\s*\(?\s*\+\s*native(?![A-Za-z0-9_'])")),
    ("#exit", re.compile(r"(?m)^\s*#exit\b")),
)


def find_proof_shortcuts(code: str) -> set[str]:
    """Return the compiler-trust and early-exit shortcuts used in Lean source."""
    stripped = strip_lean_comments_and_strings(code)
    return {name for name, pattern in _PROOF_SHORTCUT_PATTERNS if pattern.search(stripped)}


# `instance` as an attribute (`attribute [local instance 100] f`) or in a
# `deriving instance` command declares nothing of its own.
_PROOF_DECLARATION_RE = re.compile(
    r"(?<![A-Za-z0-9_'.])(?:theorem|lemma|example|(?<!deriving\s)instance(?!\s*(?:\d+\s*)?[\],]))(?![A-Za-z0-9_'])"
)
_QUOTE_CHAR_LITERAL_RE = re.compile(r"""'\\?"'""")


def declares_a_proof(code: str) -> bool:
    """Whether Lean source has a theorem, lemma, example, or instance outside comments and strings."""
    source = _QUOTE_CHAR_LITERAL_RE.sub("' '", code or "")
    return bool(_PROOF_DECLARATION_RE.search(blank_comments(source, strings=True)))


def validate_lean_proof_integrity(
    *,
    lean_code: str,
    allowed_baseline: str = "",
) -> LeanProofIntegrityResult:
    """Source scan for proof devices Lean accepts but MOTO does not.

    Runs before Lean: new axiom/constant/opaque declarations, `native_decide`
    (and `decide +native`), and `#exit`. Devices already present in the allowed
    baseline (a LeanOJ template) are not counted.
    """
    introduced = find_introduced_declaration_devices(
        lean_code=lean_code,
        allowed_baseline=allowed_baseline,
    )
    if introduced:
        return LeanProofIntegrityResult(
            valid=False,
            category="forbidden_declaration_device",
            introduced_devices=introduced,
            reason=(
                "LEAN PROOF INTEGRITY REJECTED: the submitted Lean code introduces new "
                "axiom/constant/opaque declarations not present in the allowed baseline: "
                f"{', '.join(introduced[:8])}. Do not prove results by adding fake assumptions; "
                "use constructive Lean/Mathlib proof terms or tactics."
            ),
        )
    shortcuts = sorted(find_proof_shortcuts(lean_code) - find_proof_shortcuts(allowed_baseline))
    if shortcuts:
        if shortcuts == ["#exit"]:
            detail = (
                "it contains `#exit`, which stops Lean before the end of the file, so the rest "
                "of the file is never checked. Remove `#exit` and submit the complete file."
            )
        else:
            detail = (
                f"it uses {', '.join(f'`{name}`' for name in shortcuts)}, which trusts compiled "
                "evaluation the Lean kernel does not check. Prove the same step with `decide`, "
                "`norm_num`, `simp`, `omega`, or other kernel-checked tactics."
            )
        return LeanProofIntegrityResult(
            valid=False,
            category="forbidden_proof_shortcut",
            introduced_devices=shortcuts,
            reason=f"LEAN PROOF INTEGRITY REJECTED before Lean ran: {detail}",
        )
    return LeanProofIntegrityResult(valid=True)


# The axioms Lean and Mathlib themselves rest on. A verified proof may depend
# on these and on axioms its allowed baseline (a LeanOJ template) declares.
STANDARD_LEAN_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
_COMPILER_TRUST_AXIOMS = frozenset({"Lean.ofReduceBool", "Lean.trustCompiler"})


def _is_compiler_trust_axiom(name: str) -> bool:
    return name in _COMPILER_TRUST_AXIOMS or "native_decide" in name


def classify_audited_axioms(
    axioms: tuple[str, ...] | list[str],
    *,
    allowed_baseline: str = "",
    allow_placeholders: bool = False,
) -> LeanProofIntegrityResult:
    """Judge the axioms the Lean kernel reported for an accepted source.

    ``allow_placeholders`` accepts `sorryAx`, for a scaffold whose open steps are
    still `sorry`.
    """
    baseline_names = {name for kind, name in find_declaration_devices(allowed_baseline) if kind == "axiom"}

    def allowed(name: str) -> bool:
        return name in STANDARD_LEAN_AXIOMS or (allow_placeholders and name == "sorryAx") or any(
            name == baseline or name.endswith(f".{baseline}") for baseline in baseline_names
        )

    extra = sorted(name for name in axioms if not allowed(name))
    if not extra:
        return LeanProofIntegrityResult(valid=True)
    if "sorryAx" in extra:
        detail = "it depends on `sorryAx`, so part of the proof is still a `sorry` placeholder."
    elif all(_is_compiler_trust_axiom(name) for name in extra):
        detail = (
            "it relies on `native_decide` (compiled evaluation the Lean kernel does not check). "
            "Prove the same step with `decide` or other kernel-checked tactics."
        )
    else:
        detail = (
            f"it depends on axioms outside Lean's standard ones: {', '.join(extra[:8])}. "
            "Do not prove results from added assumptions; use kernel-checked Lean/Mathlib proofs."
        )
    return LeanProofIntegrityResult(
        valid=False,
        category="forbidden_axiom_dependency",
        introduced_devices=[f"axiom {name}" for name in extra],
        reason=(
            "LEAN PROOF INTEGRITY REJECTED: Lean accepted the code, but the kernel's axiom audit "
            f"shows {detail} Only `propext`, `Classical.choice`, and `Quot.sound` are allowed."
        ),
    )


async def audit_lean_proof_axioms(
    *,
    lean_code: str,
    allowed_baseline: str = "",
    allow_placeholders: bool = False,
    require_proof: bool = True,
) -> LeanProofIntegrityResult:
    """Kernel-level axiom audit of Lean-accepted code.

    A file that proves nothing is refused first (``require_proof``): Lean accepts
    one holding only comments, definitions, or `#check` lines. This waits until
    Lean has accepted the file, so a failing name lookup still gets Lean's answer.
    Otherwise only what Lean itself reports can reject a proof. When the audit
    cannot be run or read, the Lean-accepted proof is kept and the gap is logged.
    """
    if require_proof and not declares_a_proof(lean_code):
        return LeanProofIntegrityResult(
            valid=False,
            category="forbidden_proof_shortcut",
            reason=(
                "LEAN PROOF INTEGRITY REJECTED: Lean accepted the file, but it proves nothing. It has no "
                "`theorem` or `lemma` outside comments, so Lean checked no claim. State the result as a "
                "`theorem` and prove it. If the code does contain one, check that a `--` comment is not "
                "swallowing it because line breaks are missing."
            ),
        )
    audit_axioms = getattr(get_lean4_client(), "audit_axioms", None)
    audit = None
    if audit_axioms is not None:
        audit = await audit_axioms(lean_code, timeout=system_config.lean4_proof_timeout)
    if not isinstance(audit, LeanAxiomAudit) or audit.status == "unavailable":
        logger.warning(
            "Lean axiom audit unavailable; keeping the Lean-accepted proof: %s",
            getattr(audit, "detail", "") or "no audit result",
        )
        return LeanProofIntegrityResult(valid=True, category="axiom_audit_unavailable")
    if audit.status == "blocked":
        return LeanProofIntegrityResult(
            valid=False,
            category="axiom_audit_blocked",
            reason=(
                "LEAN PROOF INTEGRITY REJECTED: Lean stopped before the end of the file, so the "
                "proof's axioms could not be audited. Remove any `#exit` and submit the complete file."
            ),
        )
    return classify_audited_axioms(
        audit.axioms,
        allowed_baseline=allowed_baseline,
        allow_placeholders=allow_placeholders,
    )


def extract_primary_lean_theorem(lean_code: str) -> tuple[str, str]:
    """Best-effort extraction of the main theorem/lemma header from Lean code."""
    cleaned = strip_lean_comments_and_strings(lean_code)
    headers: list[tuple[str, str]] = []
    collecting = False
    current: list[str] = []

    def flush_current() -> None:
        nonlocal current
        if not current:
            return
        header = " ".join(part.strip() for part in current if part.strip())
        header = re.sub(r"\s*:=\s*by\b.*$", "", header).strip()
        header = re.sub(r"\s*:=\s*.*$", "", header).strip()
        if header:
            parts = header.split()
            name = ""
            if len(parts) >= 2 and parts[0] in {"theorem", "lemma"}:
                name = parts[1]
            headers.append((name, header))
        current = []

    for raw_line in cleaned.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if re.match(r"^(theorem|lemma|example)\b", stripped):
            if collecting:
                flush_current()
            collecting = True
            current = [stripped]
            if ":=" in stripped:
                flush_current()
                collecting = False
            continue
        if collecting:
            if re.match(
                r"^(def|structure|class|inductive|instance|abbrev|namespace|section|end|open|variable|variables)\b",
                stripped,
            ):
                flush_current()
                collecting = False
                continue
            current.append(stripped)
            if ":=" in stripped:
                flush_current()
                collecting = False

    if collecting:
        flush_current()

    return headers[-1] if headers else ("", "")


async def validate_lean_statement_alignment(
    *,
    user_prompt: str,
    theorem_statement: str,
    formal_sketch: str,
    lean_code: str,
    source_excerpt: str,
    validator_model: str,
    validator_context: int,
    validator_max_tokens: int,
    task_id: str,
    role_id: str,
) -> LeanProofIntegrityResult:
    """Classify whether accepted Lean code matches the intended claim without rejecting it."""
    fallback_name, fallback_statement = extract_primary_lean_theorem(lean_code)
    prompt = build_proof_statement_alignment_prompt(
        user_prompt=user_prompt,
        theorem_statement=theorem_statement,
        formal_sketch=formal_sketch,
        lean_code=lean_code,
        source_excerpt=source_excerpt,
    )
    max_input_tokens = rag_config.get_available_input_tokens(validator_context, validator_max_tokens)
    trimmed_excerpt = source_excerpt or ""
    while count_tokens(prompt) > max_input_tokens and len(trimmed_excerpt) > 1500:
        trimmed_excerpt = trimmed_excerpt[: max(len(trimmed_excerpt) // 2, 1500)]
        prompt = build_proof_statement_alignment_prompt(
            user_prompt=user_prompt,
            theorem_statement=theorem_statement,
            formal_sketch=formal_sketch,
            lean_code=lean_code,
            source_excerpt=trimmed_excerpt,
        )
    if count_tokens(prompt) > max_input_tokens:
        return LeanProofIntegrityResult(
            valid=True,
            category="statement_alignment_unavailable",
            reason="Statement-alignment classifier prompt exceeded the configured context window; preserving Lean-accepted proof.",
            matches_intended=None,
            actual_theorem_statement=fallback_statement or theorem_statement,
            actual_theorem_name=fallback_name,
            relationship_to_candidate="alignment_unavailable",
        )

    try:
        response = await api_client_manager.generate_completion(
            task_id=task_id,
            role_id=role_id,
            model=validator_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=validator_max_tokens,
        )
        if not response or not response.get("choices"):
            return LeanProofIntegrityResult(
                valid=True,
                category="statement_alignment_unavailable",
                reason="Statement-alignment classifier returned no response; preserving Lean-accepted proof.",
                matches_intended=None,
                actual_theorem_statement=fallback_statement or theorem_statement,
                actual_theorem_name=fallback_name,
                relationship_to_candidate="alignment_unavailable",
            )
        message = response["choices"][0].get("message", {})
        content = extract_message_text(message)
        if not content:
            return LeanProofIntegrityResult(
                valid=True,
                category="statement_alignment_unavailable",
                reason="Statement-alignment classifier returned empty content; preserving Lean-accepted proof.",
                matches_intended=None,
                actual_theorem_statement=fallback_statement or theorem_statement,
                actual_theorem_name=fallback_name,
                relationship_to_candidate="alignment_unavailable",
            )
        data = parse_json(content)
        if isinstance(data, list):
            data = data[0] if data else {}
        if not isinstance(data, dict):
            data = {}
    except Exception as exc:
        if isinstance(exc, RetryableProviderError) or is_non_retryable_model_error(exc):
            raise
        logger.warning("Lean statement alignment validation failed: %s", exc)
        return LeanProofIntegrityResult(
            valid=True,
            category="statement_alignment_unavailable",
            reason=(
                "Statement-alignment classification failed before a usable decision was produced; "
                f"preserving Lean-accepted proof. {type(exc).__name__}: {exc}"
            ),
            matches_intended=None,
            actual_theorem_statement=fallback_statement or theorem_statement,
            actual_theorem_name=fallback_name,
            relationship_to_candidate="alignment_unavailable",
        )

    raw_matches = data.get("matches_intended")
    if isinstance(raw_matches, bool):
        matches_intended = raw_matches
    else:
        decision = str(data.get("decision") or "").strip().lower()
        matches_intended = decision == "accept" if decision else None

    actual_statement = str(
        data.get("actual_theorem_statement")
        or data.get("proved_theorem_statement")
        or data.get("verified_theorem_statement")
        or ""
    ).strip()
    if not actual_statement:
        actual_statement = theorem_statement if matches_intended is True else (fallback_statement or theorem_statement)
    actual_name = str(data.get("actual_theorem_name") or data.get("theorem_name") or fallback_name).strip()
    relationship = str(data.get("relationship_to_candidate") or data.get("relationship") or "").strip()
    downshift_reason = str(data.get("downshift_reason") or data.get("summary") or "").strip()
    reasoning = str(data.get("reasoning") or data.get("summary") or "").strip()

    category = "statement_alignment" if matches_intended is True else "statement_downshifted"
    if matches_intended is None:
        category = "statement_alignment_uncertain"

    return LeanProofIntegrityResult(
        valid=True,
        reason=reasoning or downshift_reason,
        category=category,
        matches_intended=matches_intended,
        actual_theorem_statement=actual_statement,
        actual_theorem_name=actual_name,
        relationship_to_candidate=relationship,
        downshift_reason=downshift_reason,
    )


async def validate_full_lean_proof_integrity(
    *,
    user_prompt: str,
    theorem_statement: str,
    formal_sketch: str,
    lean_code: str,
    source_excerpt: str,
    allowed_baseline: str,
    validator_model: Optional[str] = None,
    validator_context: int = 0,
    validator_max_tokens: int = 0,
    task_id: str = "proof_integrity_000",
    role_id: str = "proof_integrity_validator",
    require_statement_alignment: bool = True,
) -> LeanProofIntegrityResult:
    """Run all post-Lean integrity checks used by proof-producing systems."""
    structural = validate_lean_proof_integrity(
        lean_code=lean_code,
        allowed_baseline=allowed_baseline,
    )
    if not structural.valid:
        return structural
    axiom_audit = await audit_lean_proof_axioms(
        lean_code=lean_code,
        allowed_baseline=allowed_baseline,
    )
    if not axiom_audit.valid:
        return axiom_audit
    if not require_statement_alignment:
        return structural
    if not validator_model:
        fallback_name, fallback_statement = extract_primary_lean_theorem(lean_code)
        return LeanProofIntegrityResult(
            valid=True,
            category="statement_alignment_unavailable",
            reason="No validator model configured for statement alignment; preserving Lean-accepted proof.",
            matches_intended=None,
            actual_theorem_statement=fallback_statement or theorem_statement,
            actual_theorem_name=fallback_name,
            relationship_to_candidate="alignment_unavailable",
        )
    return await validate_lean_statement_alignment(
        user_prompt=user_prompt,
        theorem_statement=theorem_statement,
        formal_sketch=formal_sketch,
        lean_code=lean_code,
        source_excerpt=source_excerpt,
        validator_model=validator_model,
        validator_context=validator_context,
        validator_max_tokens=validator_max_tokens,
        task_id=task_id,
        role_id=role_id,
    )
