"""
Lean 4 clients for formal proof verification.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import time
import uuid
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from backend.shared.chat_log_recorder import (
    axiom_audit_argument,
    hypothesis_probe_argument,
    lean_code_argument,
    recorded_lean_check,
    tactic_script_argument,
)
from backend.shared.build_info import get_build_info
from backend.shared.config import system_config
from backend.shared.lean_source_evidence import (
    LEAN_COMPILE_RECEIPT_VERSION,
    LEAN_IMPORT_PARSER_VERSION,
    LEAN_SOURCE_TRANSFORMATION_VERSION,
    LEAN_VERIFICATION_PROFILE_VERSION,
    parse_explicit_import_modules,
    seal_receipt,
    source_bytes,
    source_sha256,
    transformations_between,
)
from backend.shared.lean_workspace_paths import (
    WORKSPACE_PATH_FIX,
    WORKSPACE_PATH_GUIDANCE,
    WorkspacePathProblem,
    describe_workspace_path_problem,
    measured_workspace_path_problem,
    windows_workspace_path_problem,
)
from backend.shared.log_redaction import redact_log_text
from backend.shared.models import LeanCompileReceipt, LeanImportEvidence
from backend.shared.lean_execution_gate import (
    LEAN_PRIORITY_WORKFLOW,
    LeanExecutionGate,
    current_lean_check_priority,
)
from backend.shared.system_memory import describe_memory_snapshot, system_memory_snapshot

logger = logging.getLogger(__name__)


# Regexes used to reject vacuous proofs. A `sorry` or `admit` anywhere in the
# theorem body lets Lean 4 compile the file successfully (only emitting a
# warning), which historically made the verifier report `success=True` for
# proofs that were not proofs at all. These patterns match the tokens only
# when they are standalone identifiers so that legitimate substrings (like
# `sorryFree` or `admittedly`) are not flagged.
_FORBIDDEN_PROOF_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"(?<![A-Za-z0-9_'])sorry(?![A-Za-z0-9_'])")),
    ("admit", re.compile(r"(?<![A-Za-z0-9_'])admit(?![A-Za-z0-9_'])")),
)

# Lean 4 emits this warning whenever a declaration's body still contains
# `sorry`. We pick it up in the diagnostics output because it is the
# authoritative signal from Lean that the proof is incomplete.
_SORRY_WARNING_MARKERS: tuple[str, ...] = (
    "declaration uses 'sorry'",
    "uses 'sorry'",
    "contains 'sorry'",
    # Lean 4 also emits a warning about `sorryAx` when the axiom leaks into
    # the term elaborator. Treat it the same as a sorry warning.
    "uses sorry",
    "contains sorry",
)


@dataclass
class Lean4Result:
    """Result of one Lean 4 proof check."""
    success: bool
    error_output: str = ""
    diagnostic_output: str = ""
    goal_states: str = ""
    raw_stderr: str = ""
    tactic_error_slice: str = ""
    failing_tactic_index: int = -1
    checked_source: str = ""
    compile_receipt: Optional[LeanCompileReceipt] = None


@dataclass(frozen=True)
class LeanAxiomAudit:
    """What the Lean kernel reported about the axioms an accepted source depends on.

    ``reported``: ``axioms`` is the complete list for every declaration of the file.
    ``blocked``: Lean finished cleanly but the source kept the report from running.
    ``unavailable``: the audit could not be run or read; nothing is known.
    """
    status: Literal["reported", "blocked", "unavailable"]
    axioms: tuple[str, ...] = ()
    detail: str = ""


# Appended to an audit copy of an accepted source. It lists every axiom that
# any declaration of the file depends on, using Lean's own `collectAxioms`.
_AXIOM_AUDIT_COMMAND = """

open Lean Elab Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let names := env.constants.foldStage2 (fun acc n _ => acc.push n) (#[] : Array Name)
  let mut found : NameSet := {}
  for n in names do
    for a in (← collectAxioms n) do
      found := found.insert a
  IO.println "__MARKER__ BEGIN"
  for a in found.toList do
    IO.println s!"__MARKER__ AXIOM {a}"
  IO.println "__MARKER__ END"
"""


def _build_axiom_audit_source(prepared_code: str, marker: str) -> str:
    """Return ``prepared_code`` followed by the axiom report command."""
    first_token = _strip_lean_comments_and_strings(prepared_code).split(maxsplit=1)[:1]
    # `import Lean` makes the report command available under narrow imports.
    # A `module`/`prelude` header must stay first, so such files are left as is.
    header = "" if first_token and first_token[0] in {"module", "prelude"} else "import Lean\n"
    return f"{header}{prepared_code}{_AXIOM_AUDIT_COMMAND.replace('__MARKER__', marker)}"


def _parse_axiom_audit_output(returncode: int, output: str, marker: str) -> LeanAxiomAudit:
    text = output or ""
    if returncode != 0 or "error:" in text.lower():
        return LeanAxiomAudit(
            status="unavailable",
            detail=f"Lean did not complete the axiom audit (exit code {returncode}).",
        )
    lines = [line.strip() for line in text.splitlines()]
    if f"{marker} BEGIN" not in lines or f"{marker} END" not in lines:
        return LeanAxiomAudit(
            status="blocked",
            detail="Lean finished without reaching the end of the file.",
        )
    prefix = f"{marker} AXIOM "
    axioms = sorted({line[len(prefix):].strip() for line in lines if line.startswith(prefix)})
    return LeanAxiomAudit(status="reported", axioms=tuple(name for name in axioms if name))


_AXIOM_AUDIT_CACHE_LIMIT = 256


@dataclass(frozen=True)
class LeanHypothesisProbe:
    """Result of trying to prove a verified theorem's hypotheses contradictory.

    ``contradictory``: Lean proved, and the kernel checked, that the hypotheses
    cannot all hold. ``not_shown``: neither the accepted proof nor a few automatic
    tactics prove that; it says nothing about whether the hypotheses can hold.
    ``not_applicable``: the theorem has no hypotheses (counting those bundled in
    the file's own structures), or its conclusion is itself ``False`` (an
    impossibility result). ``unavailable``: the check could not be run or read.
    """
    status: Literal["contradictory", "not_shown", "not_applicable", "unavailable"]
    detail: str = ""


# Appended to a probe copy of an accepted source. It checks the file's theorem
# named exactly the target name, or else the one theorem whose name ends with
# `.target` (several such theorems are ambiguous, so none is checked: a vacuous
# helper must never stand in for the real theorem). It moves every binder of the
# theorem's type (explicit hypotheses and leading `∀`/`→` premises alike) into
# a goal `∀ binders, False`, tries to prove it, and has the kernel check any
# proof found. A hypothesis is a Prop binder, or a structure declared in the
# file that carries Prop fields (assumptions bundled in a context object). A
# theorem with neither has nothing to test, and one whose conclusion is `False`,
# or false on its own (such as `0 = 1`), is an impossibility result, not a
# vacuous one, so both are skipped.
# The goal is tried two ways: first from the accepted proof itself (`vacuous`
# looks for a proof of `False` that uses only the theorem's own hypotheses, also
# inside the file's lemmas it applies; a `False` under any further assumption,
# as in a proof by contradiction, does not count), then with automatic tactics.
# Every attempt has its own step limit, so one that runs out never ends the
# check. The tactics are parsed at run time, so a file without Mathlib still
# gets the core ones instead of failing to parse.
_HYPOTHESIS_PROBE_COMMAND = """

set_option maxHeartbeats 0 in
set_option maxRecDepth 4000 in
open Lean Meta Elab Term Tactic Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let target := "__TARGET__"
  let names := env.constants.foldStage2 (fun acc n _ => acc.push n) (#[] : Array Name)
  let exact := names.filter fun n => n.toString == target
  let suffixed := names.filter fun n => n.toString.endsWith ("." ++ target)
  let targets := if !exact.isEmpty then exact else if suffixed.size == 1 then suffixed else #[]
  let inFile (n : Name) : Bool := (env.getModuleIdxFor? n).isNone
  let scripts := #["(intros; omega)", "(intros; linarith)", "(intros; simp_all)",
    "(intros; exfalso; aesop)", "(intros; decide)"]
  let tactics := scripts.filterMap fun s => (Parser.runParserCategory env `tactic s).toOption
  -- Runs one attempt under its own step limit; any failure, also that limit, is `none`.
  let attempt (steps : Nat) (act : TermElabM (Option Expr)) : TermElabM (Option Expr) :=
    tryCatchRuntimeEx
      (withTheReader Core.Context (fun c => { c with maxHeartbeats := steps * 1000 }) <|
        withCurrHeartbeats act)
      (fun _ => pure none)
  -- Closes `goal` with the automatic tactics; returns the kernel-checkable proof.
  let close (goal : Expr) : TermElabM (Option Expr) := do
    for tac in tactics do
      let found ← attempt 100000 do
        let mvar ← mkFreshExprMVar goal
        let rest ← Term.withoutErrToSorry <| Tactic.run mvar.mvarId! (Tactic.evalTactic tac)
        if !rest.isEmpty then return none
        let v ← instantiateMVars mvar
        if v.hasSorry || v.hasMVar || v.hasFVar then return none
        return some v
      if found.isSome then return found
    return none
  -- A proof of `∀ binders, False` read off the accepted proof of theorem `n`.
  let rec vacuous (n : Name) (fuel : Nat) (memo : IO.Ref (Std.HashMap Name (Option Expr))) :
      MetaM (Option Expr) := do
    match fuel with
    | 0 => return none
    | fuel + 1 =>
      if let some known := (← memo.get)[n]? then return known
      let some (.thmInfo info) := (← getEnv).find? n | return none
      let found ← forallTelescope info.type fun xs _ => do
        let mut stack := #[info.value.beta xs]
        let mut seen : Std.HashSet Expr := {}
        while !stack.isEmpty do
          let e := stack.back!
          stack := stack.pop
          if seen.contains e then continue
          if seen.size > 200000 then return none
          seen := seen.insert e
          match e with
          | .mdata _ b => stack := stack.push b
          | .proj _ _ b => stack := stack.push b
          | .lam _ _ b _ => stack := stack.push b
          | .letE _ _ v b _ =>
            stack := (stack.push v).push (b.instantiate1 v)
          | .app .. =>
            let fn := e.getAppFn
            let args := e.getAppArgs
            stack := stack ++ args
            if fn.isLambda then
              stack := stack.push e.headBeta
              continue
            if !fn.isConst && !fn.isFVar then stack := stack.push fn
            -- A term with loose bound variables depends on a further assumption.
            if e.hasLooseBVars then continue
            let type := (← inferType e).consumeMData
            if type.isConstOf ``False then
              return some (← mkLambdaFVars xs e)
            if type.isConstOf ``Empty then
              return some (← mkLambdaFVars xs (mkApp2 (mkConst ``Empty.elim [levelZero]) (mkConst ``False) e))
            -- `absurd ha hna` closes any goal without stating `False`.
            if fn.isConstOf ``absurd && args.size ≥ 4 then
              return some (← mkLambdaFVars xs (mkApp args[3]! args[2]!))
            if let .const c us := fn then
              if c != n && inFile c then
                if let some pf ← vacuous c fuel memo then
                  let some cinfo := (← getEnv).find? c | continue
                  let applied := (pf.instantiateLevelParams cinfo.levelParams us).beta args
                  if (← inferType applied).consumeMData.isConstOf ``False then
                    return some (← mkLambdaFVars xs applied)
          | _ => pure ()
        return none
      memo.modify (·.insert n found)
      return found
  -- Whether a binder type is a structure of this file that carries assumptions.
  let rec bundles (type : Expr) (fuel : Nat) : MetaM Bool := do
    match fuel with
    | 0 => return false
    | fuel + 1 => forallTelescopeReducing type fun _ result => do
      let .const s _ := result.getAppFn | return false
      if !inFile s || !isStructure (← getEnv) s then return false
      let some (.inductInfo si) := (← getEnv).find? s | return false
      let some ctor := (← getEnv).find? si.ctors.head! | return false
      forallTelescope ctor.type fun ys _ => do
        (ys.extract si.numParams ys.size).anyM fun y => do
          let fieldType ← inferType y
          if ← Meta.isProp fieldType then return !fieldType.isConstOf ``True
          bundles fieldType fuel
  let mut results : Array String := #[]
  for nm in targets do
    let r ← liftTermElabM do
      let some info := (← getEnv).find? nm | return "not_applicable"
      if !info.isTheorem then return "not_applicable"
      let shape ← forallTelescope info.type fun xs body => do
        if body.isConstOf ``False then return none
        let props ← xs.filterM fun x => do Meta.isProp (← inferType x)
        let others := xs.filter fun x => !props.contains x
        let bundled ← others.anyM fun x => do bundles (← inferType x) 4
        if props.isEmpty && !bundled then return none
        let goal ← mkForallFVars xs (mkConst ``False)
        -- A conclusion false on its own (such as `0 = 1`) makes the theorem an
        -- impossibility result about its hypotheses, not a vacuous one.
        let refute ← if props.any (fun p => body.containsFVar p.fvarId!) then pure none
          else
            try pure (some (← mkForallFVars others (mkNot body)))
            catch _ => pure none
        -- Bundled assumptions that contradict each other refute any conclusion.
        let dataOnly ← if bundled then
            try pure (some (← mkForallFVars others (mkConst ``False)))
            catch _ => pure none
          else pure none
        return some (goal, refute, dataOnly)
      let some (goal, refute, dataOnly) := shape | return "not_applicable"
      let memo ← IO.mkRef {}
      let mut proof ← attempt 400000 (vacuous nm 32 memo)
      if let some refuteGoal := refute then
        if (← close refuteGoal).isSome then
          let some dataGoal := dataOnly | return "not_applicable"
          -- With no Prop binder the two goals are the same one.
          let known := dataGoal == goal && proof.isSome
          if !known && (← close dataGoal).isNone then return "not_applicable"
      if proof.isNone then proof ← close goal
      let some v := proof | return "not_shown"
      try
        addDecl (Declaration.thmDecl
          { name := nm ++ `_moto_hypothesis_probe, levelParams := info.levelParams,
            type := goal, value := v })
        return "contradictory"
      catch _ => return "not_shown"
    results := results.push r
  IO.println "__MARKER__ BEGIN"
  for r in results do
    IO.println s!"__MARKER__ RESULT {r}"
  IO.println "__MARKER__ END"
"""

# A Lean name with no whitespace, quotes, or backslashes, safe inside the probe's string literal.
_LEAN_NAME_PATTERN = re.compile(r'^[^\s"\\]+$')
_HYPOTHESIS_PROBE_CACHE_LIMIT = 256
# A Lean error diagnostic line ("file:line:col: error..."), not user text that merely says "error:".
_LEAN_ERROR_DIAGNOSTIC = re.compile(r"(?m)^\S[^\n]*:\d+:\d+: error")


def _build_hypothesis_probe_source(prepared_code: str, theorem_name: str, marker: str) -> str:
    """Return ``prepared_code`` followed by the hypothesis probe command."""
    first_token = _strip_lean_comments_and_strings(prepared_code).split(maxsplit=1)[:1]
    header = "" if first_token and first_token[0] in {"module", "prelude"} else "import Lean\n"
    command = _HYPOTHESIS_PROBE_COMMAND.replace("__MARKER__", marker).replace(
        "__TARGET__", theorem_name
    )
    return f"{header}{prepared_code}{command}"


def _parse_hypothesis_probe_output(returncode: int, output: str, marker: str) -> LeanHypothesisProbe:
    text = output or ""
    if returncode != 0 or _LEAN_ERROR_DIAGNOSTIC.search(text):
        return LeanHypothesisProbe(
            status="unavailable",
            detail=f"Lean did not complete the hypothesis check (exit code {returncode}).",
        )
    lines = [line.strip() for line in text.splitlines()]
    if f"{marker} BEGIN" not in lines or f"{marker} END" not in lines:
        return LeanHypothesisProbe(
            status="unavailable", detail="Lean finished without reaching the end of the file."
        )
    prefix = f"{marker} RESULT "
    results = {line[len(prefix):].strip() for line in lines if line.startswith(prefix)}
    if not results:
        return LeanHypothesisProbe(status="unavailable", detail="The theorem was not found.")
    for status in ("contradictory", "not_shown", "not_applicable"):
        if status in results:
            return LeanHypothesisProbe(status=status)
    return LeanHypothesisProbe(status="unavailable", detail="The check gave no readable result.")


def _strip_lean_comments_and_strings(code: str) -> str:
    """Best-effort removal of Lean 4 comments and string literals.

    The forbidden-token scan runs on the stripped text so that a legitimate
    string literal containing the word ``sorry`` (for example in a
    documentation block) does not cause a false rejection. This is a
    deliberate approximation: we accept an occasional over-strip over
    misclassifying a real ``sorry`` in code as harmless.
    """
    if not code:
        return ""

    without_block_comments = re.sub(r"/-.*?-/", " ", code, flags=re.DOTALL)
    without_line_comments = re.sub(r"--[^\n]*", " ", without_block_comments)
    without_strings = re.sub(r'"(?:\\.|[^"\\])*"', ' "" ', without_line_comments)
    return without_strings


def _detect_forbidden_placeholder(code: str) -> Optional[str]:
    """Return the forbidden token name if ``code`` contains a placeholder proof.

    Checks for bare ``sorry`` / ``admit`` tokens after stripping comments and
    string literals. Returns ``None`` when the code is free of known
    placeholder markers.
    """
    stripped = _strip_lean_comments_and_strings(code)
    for token_name, pattern in _FORBIDDEN_PROOF_TOKEN_PATTERNS:
        if pattern.search(stripped):
            return token_name
    return None


def _output_contains_sorry_warning(output: str) -> bool:
    lowered = (output or "").lower()
    return any(marker in lowered for marker in _SORRY_WARNING_MARKERS)


_PLACEHOLDER_REJECTION_PREFIX = "PROOF REJECTED: PLACEHOLDER USED"
_MATHLIB_CACHE_ARCHIVE_RE = re.compile(r"\(([^()\r\n]+?\.ltar)\)")
_LEAN_WORKSPACE_ERROR_PREFIX = "LEAN 4 WORKSPACE ERROR"
_OLEAN_OBJECT_FILE_MISSING_RE = re.compile(
    r"object file ['\"](?P<path>[^'\"\r\n]*?\.olean)['\"] of module .*? does not exist",
    re.IGNORECASE,
)
_LAKE_BUILD_LIB_MARKER = "/.lake/build/lib/lean/"
_LEAN_WORKSPACE_ERROR_MARKERS: tuple[str, ...] = (
    "imports are out of date",
    "invalid or corrupt .olean",
    "invalid or corrupt olean",
    "setup-file",
)

_LEAN_WORKSPACE_COMBINED_MARKERS: tuple[tuple[str, ...], ...] = (
    ("no such file or directory", ".lake"),
)

# Git refuses to check out a package whose working tree a previous checkout
# left half-written (for example when the disk filled up mid-update).
_INTERRUPTED_CHECKOUT_MARKERS: tuple[str, ...] = (
    "would be overwritten by checkout",
    "commit your changes or stash them",
    "please move or remove them",
    "index.lock",
)

# MOTO keeps its own Mathlib download cache so pruning it never touches the
# shared cache other Lean projects on the machine may rely on.
_MOTO_MATHLIB_CACHE_DIRNAME = ".moto_mathlib_cache"


def _shared_mathlib_cache_dir() -> Optional[Path]:
    """Mathlib's default download cache, resolved the way Mathlib's `cache` tool does."""
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache) / "mathlib"
    if os.name == "nt":
        drive, home_path = os.environ.get("HOMEDRIVE"), os.environ.get("HOMEPATH")
        home = f"{drive}{home_path}" if drive and home_path else None
    else:
        home = os.environ.get("HOME")
    return Path(home) / ".cache" / "mathlib" if home else None

# Windows reports over-long paths as "path not found" (os error 3) or
# "filename too long" (os error 206) when Mathlib's cache unpacks.
_WINDOWS_PATH_ERROR_RE = re.compile(
    r"\(os error (?:3|206)\)|cannot find the path specified|filename or extension is too long",
    re.IGNORECASE,
)

LEAN_WORKSPACE_REPAIR_REQUIRED_REASON = "lean_workspace_repair_required"
LEAN_WORKSPACE_REPAIR_TITLE = "Lean 4 setup needs repair"
LEAN_WORKSPACE_PATH_TOO_LONG = "lean_workspace_path_too_long"
LEAN_WORKSPACE_SETUP_FAILED = "lean_workspace_setup_failed"
LEAN_WORKSPACE_OUT_OF_MEMORY = "lean_out_of_memory"
_LEAN_WORKSPACE_DETAIL_LIMIT = 1800
_LEAN_WORKSPACE_SETUP_MESSAGE = (
    "Lean 4 could not prepare its Mathlib workspace, so proofs cannot be checked."
)
_LEAN_WORKSPACE_SETUP_GUIDANCE = (
    "Check your internet connection and free disk space (Mathlib needs several GB), then "
    "press Start or a proof-check button again to retry Lean setup; no restart is needed. "
    "Saved proof progress is kept."
)
LEAN_OUT_OF_MEMORY_TITLE = "Not enough free memory (RAM) for Lean 4"
_LEAN_OUT_OF_MEMORY_HEADLINE = "Lean 4 ran out of memory"
_LEAN_OUT_OF_MEMORY_MESSAGE = (
    f"{_LEAN_OUT_OF_MEMORY_HEADLINE} while loading Mathlib because this computer is low on "
    "free memory (RAM), so proofs cannot be checked right now."
)
_LEAN_OUT_OF_MEMORY_NOT_A_PROOF = "It is not a proof error or a damaged Mathlib install."
_LEAN_OUT_OF_MEMORY_GUIDANCE = (
    "Free memory by closing or unloading memory-heavy programs (for example local AI model "
    "apps with models loaded), then press Start or a proof-check button again. MOTO retries "
    "Lean without a restart, and saved proof progress is kept."
)
_LEAN_DIAGNOSTIC_EXCERPT_LIMIT = 400
# What Lean prints when Windows refuses its memory: it cannot read a compiled
# module (`failed to read file '...olean'` with no header reason) or its runtime
# reports the allocation failure directly. Header and checksum problems name a
# reason after the path and stay cache problems.
_LEAN_MEMORY_FAILURE_RE = re.compile(
    r"failed to read file ['\"][^'\"\r\n]+\.[io]lean(?:\.[A-Za-z]+)?['\"](?!\s*,)"
    r"|internal panic: out of memory"
    r"|out of memory in 'new'"
    r"|std::bad_alloc"
    r"|not enough memory"
    r"|paging file is too small",
    re.IGNORECASE,
)
_LEAN_WORKSPACE_PATH_RESUME_GUIDANCE = (
    f"{WORKSPACE_PATH_FIX}, then relaunch MOTO and press Start again. "
    "Saved proof progress is kept."
)


class LeanWorkspaceRepairRequiredError(RuntimeError):
    """Lean cannot check proofs until the operator repairs its Mathlib workspace.

    Workflows stop instead of treating this as a proof failure, rejection, or
    model feedback.
    """

    def __init__(
        self,
        *,
        failure_kind: str,
        message: str,
        terminal_guidance: str,
        detail: str = "",
        workspace_path_length: Optional[int] = None,
        max_supported_length: Optional[int] = None,
    ) -> None:
        super().__init__(f"{_LEAN_WORKSPACE_ERROR_PREFIX}: {message}")
        self.reason = LEAN_WORKSPACE_REPAIR_REQUIRED_REASON
        self.failure_kind = failure_kind
        self.message = message
        self.terminal_guidance = terminal_guidance
        self.detail = redact_log_text(detail, _LEAN_WORKSPACE_DETAIL_LIMIT)
        self.workspace_path_length = workspace_path_length
        self.max_supported_length = max_supported_length

    @property
    def title(self) -> str:
        """User-facing heading; a memory shortage is not a broken setup."""
        if self.failure_kind == LEAN_WORKSPACE_OUT_OF_MEMORY:
            return LEAN_OUT_OF_MEMORY_TITLE
        return LEAN_WORKSPACE_REPAIR_TITLE

    def to_payload(self) -> dict[str, Any]:
        """Return the non-secret user-facing repair payload."""
        payload: dict[str, Any] = {
            "reason": self.reason,
            "lean_workspace_failure": self.failure_kind,
            "title": self.title,
            "message": self.message,
            "problem": self.message,
            "terminal_guidance": self.terminal_guidance,
            "error_detail": self.detail,
            "recoverable": True,
            "workflow_continues": False,
        }
        if self.workspace_path_length is not None:
            payload["workspace_path_length"] = self.workspace_path_length
        if self.max_supported_length is not None:
            payload["max_supported_length"] = self.max_supported_length
        return payload

    def to_repair_event(self, *, workflow_mode: str, stopped_subject: str) -> dict[str, Any]:
        """Return the ``lean_workspace_repair_required`` WebSocket event payload."""
        return {
            **self.to_payload(),
            "workflow_mode": workflow_mode,
            "notification_kind": "model_error",
            "message": (
                f"{stopped_subject} stopped because Lean 4 cannot check proofs. {self.message}"
            ),
        }


def is_lean_workspace_error_text(text: Any) -> bool:
    """True when stored Lean output is a workspace failure, not a proof result."""
    return str(text or "").lstrip().upper().startswith(_LEAN_WORKSPACE_ERROR_PREFIX)


def is_lean_memory_error_text(text: Any) -> bool:
    """True when a workspace failure says Lean ran out of memory."""
    return is_lean_workspace_error_text(text) and _LEAN_OUT_OF_MEMORY_HEADLINE in str(text)


def is_lean_memory_failure_output(output: Any) -> bool:
    """True when raw Lean or Lake output shows the computer ran out of memory."""
    return bool(_LEAN_MEMORY_FAILURE_RE.search(str(output or "")))

# Lean emits "bad import" when an `import` statement references a module whose
# .lean source doesn't exist. This is NOT an infrastructure error — it means the
# proof code has a wrong/stale module path (e.g. Mathlib reorganised its tree).
# We must NOT let this trigger the expensive workspace-repair loop.
_BAD_IMPORT_RE = re.compile(
    r"(?:bad import|unknown module|could not find module)[^\n]*",
    re.IGNORECASE,
)


def _olean_module_source_is_missing(olean_path: str) -> bool:
    """True when a missing ``.olean`` belongs to a module with no ``.lean`` source.

    Lean reports an import of a module that no longer exists the same way as a
    missing compiled file. When the owning package is present but has no source
    for the module, the import is wrong; the workspace is fine. A path outside a
    Lake build directory, or a missing package, stays an infrastructure problem.
    """
    normalized = olean_path.replace("\\", "/")
    marker_index = normalized.find(_LAKE_BUILD_LIB_MARKER)
    if marker_index < 0:
        return False
    package_root = Path(normalized[:marker_index])
    module_path = normalized[marker_index + len(_LAKE_BUILD_LIB_MARKER):]
    if not module_path.lower().endswith(".olean") or not package_root.is_dir():
        return False
    return not (package_root / f"{module_path[:-len('.olean')]}.lean").exists()


def _has_bad_import(output: str) -> bool:
    """True when Lean rejected an import of a module that does not exist."""
    text = output or ""
    if _BAD_IMPORT_RE.search(text):
        return True
    missing_oleans = [match.group("path") for match in _OLEAN_OBJECT_FILE_MISSING_RE.finditer(text)]
    return bool(missing_oleans) and all(
        _olean_module_source_is_missing(path) for path in missing_oleans
    )
_BAD_IMPORT_HINT = (
    "HINT: One or more `import` statements reference Mathlib modules that do not "
    "exist in the current Mathlib version. Mathlib4 frequently reorganises its "
    "module tree. Common renames include:\n"
    "  • Mathlib.Analysis.NormedSpace.Banach → Mathlib.Analysis.Normed.Operator.Banach\n"
    "  • Mathlib.Analysis.NormedSpace.OperatorNorm → Mathlib.Analysis.Normed.Operator.NormedSpace\n"
    "  • Mathlib.Topology.MetricSpace.BanachFixedPoint → Mathlib.Topology.MetricSpace.Contracting\n"
    "Use `import Mathlib` (imports everything) or check the current Mathlib4 source tree "
    "for the correct module path."
)

# Markdown fence markers the LLM occasionally emits inside the `lean_code`
# JSON field even when instructed to return raw code. Strip them defensively so
# Lean 4 does not fail to parse the generated file on a stray ```lean line.
_LEAN_FENCE_OPEN_RE = re.compile(r"^\s*```(?:lean4?|lean)?\s*$", re.IGNORECASE)
_LEAN_FENCE_CLOSE_RE = re.compile(r"^\s*```\s*$")

# Recognizes Lean's "unsolved goals" / "no goals to be solved" diagnostic text.
# We treat "no goals to be solved" specially because it almost always means the
# model appended one tactic too many after the proof was already closed.
_NO_GOALS_DIAGNOSTIC_RE = re.compile(
    r"(no goals to be solved|no goals|goals accomplished already)",
    re.IGNORECASE,
)
_NO_GOALS_HINT = (
    "HINT: Lean reported 'no goals to be solved'. This almost always means the "
    "previous tactic already closed the proof and the tactic at the reported "
    "line/column is extraneous. Remove that tactic (or any tactics after the "
    "goal-closing step) and resubmit. Do NOT add more tactics to try to fix it."
)


def _strip_markdown_fences(code: str) -> str:
    """Remove stray ``` / ```lean fences from LLM output."""
    if not code or "```" not in code:
        return code

    lines = code.splitlines()
    cleaned: list[str] = []
    in_fence = False
    for line in lines:
        if _LEAN_FENCE_OPEN_RE.match(line):
            in_fence = not in_fence
            continue
        if _LEAN_FENCE_CLOSE_RE.match(line):
            in_fence = not in_fence
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def _deduplicate_leading_import(code: str) -> str:
    """Collapse repeated ``import Mathlib`` prefixes the model sometimes emits."""
    if not code:
        return code
    lines = code.splitlines()
    kept: list[str] = []
    seen_imports: set[str] = set()
    past_imports = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("import "):
            if past_imports:
                kept.append(line)
                continue
            if stripped in seen_imports:
                continue
            seen_imports.add(stripped)
            kept.append(line)
        else:
            if stripped:
                past_imports = True
            kept.append(line)
    return "\n".join(kept)


def _format_placeholder_rejection(token_name: str, *, from_lean_diagnostic: bool) -> str:
    """Produce a structured, model-readable error for placeholder proofs."""
    if from_lean_diagnostic:
        reason = (
            "Lean 4 reported 'declaration uses sorry': the theorem body contains "
            "`sorry` or another placeholder. Lean only emits a warning for this, "
            "but MOTO rejects it because a proof with `sorry` is not a proof."
        )
    else:
        reason = (
            f"The submitted Lean 4 code contains a placeholder token `{token_name}`. "
            "MOTO rejects proofs that use `sorry` or `admit` anywhere in the "
            "theorem body because they do not actually prove the goal."
        )
    return (
        f"{_PLACEHOLDER_REJECTION_PREFIX}\n"
        f"{reason}\n"
        "Required fix: produce a Lean 4 proof that closes every goal without "
        "using `sorry`, `admit`, unresolved `axiom` stubs introduced solely to "
        "trivialize the target theorem, or any other placeholder. If the target "
        "cannot be proved yet, do not replace it with a narrower, easier, "
        "routine, trivial, local, or merely supporting lemma; keep attacking "
        "the same selected target so Lean feedback exposes the real blocker."
    )


# A further Lean check runs beside others only with this much free commit and RAM
# (each Lean process loading Mathlib holds about 8 GB).
_EXTRA_LEAN_CHECK_COMMIT_BYTES = 10 * 1024 ** 3
_EXTRA_LEAN_CHECK_PHYSICAL_BYTES = 9 * 1024 ** 3


def _memory_allows_another_lean_check(pending_loads: int = 0) -> bool:
    """True when memory is free for one more Mathlib load beyond ``pending_loads``
    checks that were just started and have not allocated their memory yet."""
    snapshot = system_memory_snapshot()
    if snapshot is None:
        return False
    loads = max(int(pending_loads), 0) + 1
    if snapshot.available_bytes < loads * _EXTRA_LEAN_CHECK_COMMIT_BYTES:
        return False
    physical = snapshot.physical_available_bytes
    return physical is None or physical >= loads * _EXTRA_LEAN_CHECK_PHYSICAL_BYTES


def _max_parallel_lean_checks() -> int:
    return max(int(system_config.lean4_max_parallel_checks or 1), 1)


class Lean4Client:
    """Subprocess wrapper around the Lean 4 toolchain."""

    _lean_execution_gate: Optional[LeanExecutionGate] = None
    # Counts finished workspace repairs, so checks that failed together on the
    # same broken workspace repair it once and the rest just check again.
    _workspace_repair_generation = 0
    _last_workspace_repair_succeeded = False

    def __init__(self, lean_path: str, workspace_dir: str) -> None:
        self.lean_path = str(lean_path or "").strip()
        self.workspace_dir = Path(workspace_dir).resolve()
        self._workspace_ready = False
        self._workspace_unhealthy_error = ""
        self._workspace_lock = asyncio.Lock()
        self._workspace_bootstrap_task: Optional[asyncio.Task[bool]] = None
        self._workspace_bootstrap_state = "not_started"
        self._workspace_bootstrap_error = ""
        self._workspace_failure_detail = ""
        self._workspace_failure_kind = ""
        self._workspace_failure_message = ""
        # A too-long workspace path cannot change without moving MOTO and
        # relaunching, so it latches for the life of this process.
        self._workspace_path_problem: Optional[WorkspacePathProblem] = None
        self._lean_version = ""
        self._shared_cache_noted = False
        # Definitive axiom audits by exact source: a proof audited inside its
        # attempt loop is not run through Lean again by the later integrity check.
        self._axiom_audit_cache: OrderedDict[str, LeanAxiomAudit] = OrderedDict()
        self._hypothesis_probe_cache: OrderedDict[str, LeanHypothesisProbe] = OrderedDict()

    @classmethod
    def lean_execution_gate(cls) -> LeanExecutionGate:
        """The process-wide gate every subprocess Lean check passes through."""
        if Lean4Client._lean_execution_gate is None:
            Lean4Client._lean_execution_gate = LeanExecutionGate(
                max_parallel=lambda: _max_parallel_lean_checks(),
                memory_allows_another=lambda pending: _memory_allows_another_lean_check(pending),
            )
        return Lean4Client._lean_execution_gate

    async def _repair_once_since(self, repair_generation: int, combined_output: str) -> bool:
        """Repair the workspace unless a repair already finished after this check ran.

        Called while holding the exclusive gate slot. When another check has
        repaired the workspace in the meantime, this check just runs again.
        """
        if Lean4Client._workspace_repair_generation != repair_generation:
            # Run again only on a repaired workspace; after a failed repair this
            # check reports the workspace error instead of wiping it again.
            return Lean4Client._last_workspace_repair_succeeded
        repaired = False
        try:
            repaired = await self._repair_workspace_after_infrastructure_error(combined_output)
            return repaired
        finally:
            Lean4Client._last_workspace_repair_succeeded = bool(repaired)
            Lean4Client._workspace_repair_generation += 1

    def _resolve_executable(self, name: str) -> str:
        if self.lean_path:
            lean_bin = Path(self.lean_path).resolve()
            sibling = lean_bin.parent / (f"{name}.exe" if lean_bin.suffix.lower() == ".exe" else name)
            if sibling.exists():
                return str(sibling)

        resolved = shutil.which(name)
        if resolved:
            return resolved
        return name

    @property
    def lake_path(self) -> str:
        return self._resolve_executable("lake")

    def uses_persistent_server(self) -> bool:
        """Return True when the client keeps a long-lived Lean process."""
        return False

    def is_server_active(self) -> bool:
        """Return True when the persistent server is currently alive."""
        return False

    async def warm_start(self) -> None:
        """Compatibility wrapper for explicitly requested workspace preparation."""
        await self.await_workspace_ready()

    async def close(self) -> None:
        """Release client resources during backend shutdown."""
        task = self._workspace_bootstrap_task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                logger.debug("Lean 4 workspace bootstrap cancelled during client close")
            except Exception as exc:
                logger.debug("Lean 4 workspace bootstrap failed during client close: %s", exc)
        self._workspace_bootstrap_task = None
        if self._workspace_bootstrap_state == "starting":
            self._workspace_bootstrap_state = "not_started"

    def get_workspace_status(self) -> dict[str, Any]:
        """Return cached workspace state without starting Lean or touching the filesystem.

        Every failure except a too-long folder path is retryable in place: the
        next proof check, workflow Start, or proof round tries setup again.
        """
        failed = self._workspace_bootstrap_state == "failed"
        return {
            "state": self._workspace_bootstrap_state,
            "ready": bool(self._workspace_ready and self._workspace_bootstrap_state == "ready"),
            "error": self._workspace_bootstrap_error or self._workspace_unhealthy_error,
            "failure_kind": (self._workspace_failure_kind or LEAN_WORKSPACE_SETUP_FAILED) if failed else "",
            "retry_available": failed and self._workspace_path_problem is None,
        }

    def start_workspace_bootstrap(self) -> asyncio.Task[bool]:
        """Start one shared workspace bootstrap task and return it without waiting."""
        task = self._workspace_bootstrap_task
        if task is not None and not task.done():
            return task
        if self._latched_path_problem() is not None:
            async def _path_blocked() -> bool:
                return False

            task = asyncio.create_task(_path_blocked())
            self._workspace_bootstrap_task = task
            return task
        if self._workspace_ready and self._workspace_bootstrap_state == "ready":
            async def _already_ready() -> bool:
                return True

            task = asyncio.create_task(_already_ready())
            self._workspace_bootstrap_task = task
            return task

        self._workspace_bootstrap_state = "starting"
        self._workspace_bootstrap_error = ""
        self._workspace_failure_kind = ""
        self._workspace_failure_message = ""
        task = asyncio.create_task(self._run_workspace_bootstrap())
        self._workspace_bootstrap_task = task
        return task

    async def await_workspace_ready(self) -> bool:
        """Wait for the shared bootstrap without letting one cancelled waiter stop it."""
        task = self.start_workspace_bootstrap()
        return await asyncio.shield(task)

    def require_workspace(self) -> None:
        """Raise ``LeanWorkspaceRepairRequiredError`` when Lean is known to be unusable.

        Called before model calls whose output only matters if Lean later runs.
        It never starts or waits for setup: a first-time setup keeps running in
        the background and Lean checks wait for it. Workflow Start routes kick a
        fresh setup attempt, so pressing Start retries a failed workspace.
        """
        if self._latched_path_problem() is not None:
            raise self.workspace_repair_required_error()
        if self._workspace_bootstrap_state == "failed":
            raise self.workspace_repair_required_error()

    async def retry_failed_workspace(self) -> None:
        """Give a failed setup one fresh attempt; a too-long path is never retried."""
        if self._workspace_bootstrap_state == "failed" and self._latched_path_problem() is None:
            await self.await_workspace_ready()

    def workspace_repair_required_error(
        self,
        error_output: str = "",
    ) -> LeanWorkspaceRepairRequiredError:
        """Build the typed repair error for the current workspace failure."""
        problem = self._workspace_path_problem or windows_workspace_path_problem(self.workspace_dir)
        detail = (
            error_output
            or self._workspace_failure_detail
            or self._workspace_unhealthy_error
            or self._workspace_bootstrap_error
        )
        if problem is not None:
            return LeanWorkspaceRepairRequiredError(
                failure_kind=LEAN_WORKSPACE_PATH_TOO_LONG,
                message=describe_workspace_path_problem(problem),
                terminal_guidance=_LEAN_WORKSPACE_PATH_RESUME_GUIDANCE,
                detail=detail,
                workspace_path_length=problem.workspace_path_length,
                max_supported_length=problem.max_supported_length,
            )
        # The text check also covers results from another client instance
        # (the LSP client's subprocess fallback keeps its own state).
        if (
            self._workspace_failure_kind == LEAN_WORKSPACE_OUT_OF_MEMORY
            or is_lean_memory_error_text(error_output)
        ):
            return LeanWorkspaceRepairRequiredError(
                failure_kind=LEAN_WORKSPACE_OUT_OF_MEMORY,
                message=(
                    self._workspace_failure_message
                    or f"{_LEAN_OUT_OF_MEMORY_MESSAGE} {_LEAN_OUT_OF_MEMORY_NOT_A_PROOF}"
                ),
                terminal_guidance=_LEAN_OUT_OF_MEMORY_GUIDANCE,
                detail=detail,
            )
        return LeanWorkspaceRepairRequiredError(
            failure_kind=LEAN_WORKSPACE_SETUP_FAILED,
            message=_LEAN_WORKSPACE_SETUP_MESSAGE,
            terminal_guidance=_LEAN_WORKSPACE_SETUP_GUIDANCE,
            detail=detail,
        )

    def _latched_path_problem(self) -> Optional[WorkspacePathProblem]:
        """Return (and latch) a workspace path that is too long for Mathlib."""
        if self._workspace_path_problem is None:
            problem = windows_workspace_path_problem(self.workspace_dir)
            if problem is not None:
                self._mark_workspace_path_too_long(problem)
        return self._workspace_path_problem

    async def _run_workspace_bootstrap(self) -> bool:
        try:
            async with self._workspace_lock:
                ready = await self._ensure_workspace_locked()
            if not ready:
                self._workspace_bootstrap_state = "failed"
                self._workspace_failure_kind = self._workspace_failure_kind or LEAN_WORKSPACE_SETUP_FAILED
                self._workspace_bootstrap_error = self._workspace_unhealthy_error or (
                    f"{_LEAN_WORKSPACE_ERROR_PREFIX}: Lean 4 workspace preparation failed."
                )
                return False
            await self._after_workspace_bootstrap()
            self._workspace_bootstrap_state = "ready"
            self._workspace_bootstrap_error = ""
            self._clear_workspace_failure()
            return True
        except asyncio.CancelledError:
            self._workspace_bootstrap_state = "not_started"
            raise
        except MemoryError:
            # MOTO's own process could not allocate while preparing Lean; the
            # install is untouched, so the next attempt retries the same steps.
            # State is set first in case building the message fails as well.
            self._workspace_ready = False
            self._workspace_bootstrap_state = "failed"
            self._workspace_failure_kind = LEAN_WORKSPACE_OUT_OF_MEMORY
            self._mark_workspace_out_of_memory("MemoryError: not enough memory for the MOTO backend")
            return False
        except Exception as exc:
            logger.exception("Lean 4 workspace bootstrap failed")
            self._workspace_ready = False
            self._workspace_bootstrap_state = "failed"
            self._workspace_failure_kind = LEAN_WORKSPACE_SETUP_FAILED
            self._workspace_bootstrap_error = (
                f"{_LEAN_WORKSPACE_ERROR_PREFIX}: Lean 4 workspace preparation failed: "
                f"{type(exc).__name__}: {exc}"
            )
            return False

    async def _after_workspace_bootstrap(self) -> None:
        """Run client-specific initialization after the shared workspace is ready."""
        return

    def get_mathlib_package_dir(self) -> Path:
        """Return the resolved Mathlib package directory inside the workspace."""
        return self.workspace_dir / ".lake" / "packages" / "mathlib"

    def get_mathlib_source_roots(self) -> list[Path]:
        """Return Mathlib source roots that can be indexed for lemma search."""
        package_dir = self.get_mathlib_package_dir()
        source_root = package_dir / "Mathlib"
        return [source_root] if source_root.exists() else []

    def get_mathlib_index_path(self) -> Path:
        """Return the cache path used for the local Mathlib declaration index."""
        return self.workspace_dir / ".moto_mathlib_index.json"

    @property
    def mathlib_cache_dir(self) -> Path:
        """Mathlib download cache used by this workspace's `lake exe cache` calls.

        An operator-set ``MATHLIB_CACHE_DIR`` is honored; otherwise MOTO uses a
        folder it owns so pruning old downloads never touches other projects.
        """
        operator_dir = os.environ.get("MATHLIB_CACHE_DIR", "").strip()
        if operator_dir:
            return Path(operator_dir)
        return self.workspace_dir / _MOTO_MATHLIB_CACHE_DIRNAME

    def _owns_mathlib_cache_dir(self) -> bool:
        return self.mathlib_cache_dir == self.workspace_dir / _MOTO_MATHLIB_CACHE_DIRNAME

    def _note_shared_mathlib_cache(self) -> None:
        """Point once per process at the shared download cache older MOTO builds filled."""
        if self._shared_cache_noted or not self._owns_mathlib_cache_dir():
            return
        self._shared_cache_noted = True
        shared_dir = _shared_mathlib_cache_dir()
        if shared_dir is not None and shared_dir.is_dir():
            logger.info(
                "MOTO now keeps Mathlib downloads in %s and prunes old ones automatically. "
                "Older MOTO builds stored every Mathlib version they downloaded in the shared "
                "folder %s; delete that folder to free its space unless another Lean project uses it.",
                self.mathlib_cache_dir,
                shared_dir,
            )

    def get_mathlib_commit(self) -> str:
        """Best-effort lookup of the pinned Mathlib source revision."""
        manifest_path = self.workspace_dir / "lake-manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for package in manifest.get("packages", []) or []:
                    if package.get("name") != "mathlib":
                        continue
                    for key in ("rev", "inputRev", "version"):
                        value = str(package.get(key, "")).strip()
                        if value:
                            return value
            except Exception as exc:
                logger.debug("Failed to read lake-manifest.json for Mathlib revision: %s", exc)

        package_dir = self.get_mathlib_package_dir()
        head_path = package_dir / ".git" / "HEAD"
        if head_path.exists():
            try:
                head_value = head_path.read_text(encoding="utf-8").strip()
                if head_value.startswith("ref:"):
                    ref_name = head_value.split(":", 1)[1].strip()
                    ref_path = package_dir / ".git" / ref_name
                    if ref_path.exists():
                        return ref_path.read_text(encoding="utf-8").strip()
                if head_value:
                    return head_value
            except Exception as exc:
                logger.debug("Failed to read Mathlib git HEAD: %s", exc)

        return ""

    async def _run_process(
        self,
        args: list[str],
        *,
        cwd: Path,
        timeout: Optional[int] = None,
    ) -> tuple[int, str, str]:
        process = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "MATHLIB_CACHE_DIR": str(self.mathlib_cache_dir)},
        )
        try:
            if timeout is not None:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(process.communicate(), timeout=timeout)
            else:
                stdout_bytes, stderr_bytes = await process.communicate()
        except asyncio.CancelledError:
            process.kill()
            await process.communicate()
            raise
        except asyncio.TimeoutError:
            process.kill()
            await process.communicate()
            return (
                -1,
                "",
                f"Lean 4 process timed out after {timeout} seconds.",
            )

        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        return process.returncode, stdout, stderr

    async def _run_lean_file_once(
        self,
        *,
        temp_filename: str,
        prepared_code: str,
        timeout: int,
    ) -> tuple[int, str, str]:
        temp_path = self.workspace_dir / temp_filename
        try:
            await asyncio.to_thread(temp_path.write_bytes, prepared_code.encode("utf-8"))
            return await self._run_process(
                [self.lake_path, "env", self.lean_path or self._resolve_executable("lean"), temp_filename],
                cwd=self.workspace_dir,
                timeout=timeout,
            )
        except MemoryError:
            # The backend itself could not allocate around the Lean run.
            return -1, "", "MemoryError: not enough memory for the MOTO backend to run Lean 4"
        finally:
            try:
                if temp_path.exists():
                    await asyncio.to_thread(temp_path.unlink)
            except OSError:
                logger.debug("Could not remove temporary Lean file %s", temp_path)

    @staticmethod
    def _combined_process_output(stdout: str, stderr: str) -> str:
        return "\n".join(part for part in [stdout.strip(), stderr.strip()] if part).strip()

    @staticmethod
    def _is_workspace_infrastructure_error(output: str) -> bool:
        text = output or ""
        lowered = text.lower()

        # A "bad import" is a proof-level error (stale/renamed Mathlib module),
        # not infrastructure failure. Short-circuit to avoid the repair loop.
        if _has_bad_import(text):
            return False

        if bool(_OLEAN_OBJECT_FILE_MISSING_RE.search(text)):
            return True
        if any(marker in lowered for marker in _LEAN_WORKSPACE_ERROR_MARKERS):
            return True
        if any(all(part in lowered for part in combo) for combo in _LEAN_WORKSPACE_COMBINED_MARKERS):
            return True
        return False

    @staticmethod
    def _format_workspace_infrastructure_error(output: str) -> str:
        detail = " ".join((output or "").split())
        if len(detail) > 2000:
            detail = detail[:2000] + "..."
        return (
            f"{_LEAN_WORKSPACE_ERROR_PREFIX}: Mathlib cache/workspace repair failed. "
            "This is an infrastructure problem, not a proof error. "
            "Lean reported missing or invalid compiled Mathlib artifacts. "
            f"Original diagnostic: {detail or '[none]'}"
        )

    def _mark_workspace_unhealthy(self, output: str) -> None:
        if self._workspace_path_problem is not None:
            self._mark_workspace_path_too_long(self._workspace_path_problem, output)
            return
        self._workspace_ready = False
        self._workspace_failure_kind = LEAN_WORKSPACE_SETUP_FAILED
        self._workspace_failure_message = ""
        self._workspace_failure_detail = output or ""
        self._workspace_unhealthy_error = self._format_workspace_infrastructure_error(output)
        self._workspace_bootstrap_state = "failed"
        self._workspace_bootstrap_error = self._workspace_unhealthy_error

    def _mark_workspace_path_too_long(self, problem: WorkspacePathProblem, output: str = "") -> None:
        self._workspace_ready = False
        self._workspace_path_problem = problem
        self._workspace_failure_kind = LEAN_WORKSPACE_PATH_TOO_LONG
        self._workspace_failure_message = ""
        if output:
            self._workspace_failure_detail = output
        self._workspace_unhealthy_error = (
            f"{_LEAN_WORKSPACE_ERROR_PREFIX}: {describe_workspace_path_problem(problem)} "
            f"{WORKSPACE_PATH_GUIDANCE} This is a setup problem, not a proof error."
        )
        self._workspace_bootstrap_state = "failed"
        self._workspace_bootstrap_error = self._workspace_unhealthy_error

    def _mark_workspace_out_of_memory(self, output: str, *, installation_verified: bool = False) -> None:
        """Record that Lean could not get memory; the Mathlib install is not damaged.

        Nothing is wiped or downloaded again. After a failed check on a verified
        install the retry only re-confirms readiness, so the next check simply
        runs Lean again once memory is free.
        """
        if self._workspace_path_problem is not None:
            self._mark_workspace_path_too_long(self._workspace_path_problem, output)
            return
        memory_note = describe_memory_snapshot(system_memory_snapshot())
        message = " ".join(
            part
            for part in (_LEAN_OUT_OF_MEMORY_MESSAGE, memory_note, _LEAN_OUT_OF_MEMORY_NOT_A_PROOF)
            if part
        )
        excerpt = " ".join((output or "").split())[:_LEAN_DIAGNOSTIC_EXCERPT_LIMIT]
        if not installation_verified:
            self._workspace_ready = False
        self._workspace_failure_kind = LEAN_WORKSPACE_OUT_OF_MEMORY
        self._workspace_failure_message = message
        self._workspace_failure_detail = output or ""
        self._workspace_unhealthy_error = (
            f"{_LEAN_WORKSPACE_ERROR_PREFIX}: {message} "
            f"Lean reported: {excerpt or '[no output]'}"
        )
        self._workspace_bootstrap_state = "failed"
        self._workspace_bootstrap_error = self._workspace_unhealthy_error
        logger.warning("%s", self._workspace_unhealthy_error)

    def _out_of_memory_result(self, output: str, *, raw_stderr: str = "", tactic_script: bool = False) -> Lean4Result:
        """A check Lean could not run for lack of memory: a typed stop, never proof feedback."""
        self._mark_workspace_out_of_memory(output, installation_verified=True)
        error_output = self._workspace_unhealthy_error
        if tactic_script:
            return Lean4Result(
                success=False,
                error_output=error_output,
                raw_stderr=raw_stderr,
                tactic_error_slice=error_output,
                failing_tactic_index=-1,
            )
        return Lean4Result(success=False, error_output=error_output, raw_stderr=raw_stderr)

    def _clear_workspace_failure(self) -> None:
        self._workspace_failure_kind = ""
        self._workspace_failure_message = ""
        self._workspace_failure_detail = ""

    async def _diagnose_path_failure(self, output: str) -> Optional[WorkspacePathProblem]:
        """Measure the cloned Mathlib tree when setup failed with a Windows path error."""
        if not _WINDOWS_PATH_ERROR_RE.search(output or ""):
            return None
        return await asyncio.to_thread(measured_workspace_path_problem, self.workspace_dir)

    async def _record_workspace_setup_failure(self, output: str) -> None:
        if is_lean_memory_failure_output(output):
            self._mark_workspace_out_of_memory(output)
            return
        problem = await self._diagnose_path_failure(output)
        if problem is not None:
            self._mark_workspace_path_too_long(problem, output)
        else:
            self._mark_workspace_unhealthy(output)

    def _workspace_unavailable_result(self, *, tactic_script: bool = False) -> Lean4Result:
        error_output = self._workspace_unhealthy_error or (
            f"{_LEAN_WORKSPACE_ERROR_PREFIX}: Lean 4 workspace is not ready. "
            "This is an infrastructure problem, not a proof error."
        )
        if tactic_script:
            return Lean4Result(
                success=False,
                error_output=error_output,
                tactic_error_slice=error_output,
                failing_tactic_index=-1,
            )
        return Lean4Result(success=False, error_output=error_output)

    @staticmethod
    def _is_stale_lake_state(output: str) -> bool:
        """Detect Lake errors caused by a stale .lake directory from a prior failed clone."""
        text = (output or "").lower()
        return (
            "url has changed" in text
            or "exited with code 128" in text
            or ("delete" in text and "packages" in text and "manually" in text)
            or any(marker in text for marker in _INTERRUPTED_CHECKOUT_MARKERS)
        )

    def _wipe_lake_directory(self) -> None:
        """Remove the .lake directory to give lake update a clean slate."""
        lake_dir = self.workspace_dir / ".lake"
        if not lake_dir.exists():
            return
        for attempt in range(3):
            try:
                shutil.rmtree(lake_dir, onerror=self._rmtree_onerror)
                logger.info("Removed stale .lake directory at %s", lake_dir)
                return
            except OSError as exc:
                if attempt < 2:
                    time.sleep(1)
                else:
                    logger.warning("Failed to remove .lake directory at %s after 3 attempts: %s", lake_dir, exc)

    @staticmethod
    def _rmtree_onerror(func: Any, path: str, exc_info: Any) -> None:
        """Handle permission errors during rmtree by clearing read-only and retrying."""
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except OSError as exc:
            logger.debug("Failed to recover rmtree operation for %s: %s", path, exc)

    async def _restore_interrupted_package_checkouts(self) -> bool:
        """Undo half-applied git checkouts left in the workspace's Lake packages.

        A checkout cut short (for example by a full disk) leaves modified and
        untracked files that make every later checkout fail. Resetting to the
        recorded commit keeps the download; ignored build output (`.lake`) is
        kept. Returns False when a package could not be restored.
        """
        packages_dir = self.workspace_dir / ".lake" / "packages"
        if not packages_dir.is_dir():
            return True
        package_dirs = sorted(path for path in packages_dir.iterdir() if (path / ".git").exists())
        git_cmd = shutil.which("git")
        if not package_dirs or not git_cmd:
            return True
        status_args = [git_cmd, "status", "--porcelain", "--untracked-files=normal"]
        for package_dir in package_dirs:
            rc, stdout, stderr = await self._run_process(status_args, cwd=package_dir)
            if rc == 0 and not stdout.strip():
                continue
            logger.warning(
                "Lean 4 package %s has an interrupted git checkout; restoring it. Details: %s",
                package_dir.name,
                (stderr or stdout).strip()[:500],
            )
            for repair_args in (
                [git_cmd, "reset", "--hard", "--quiet", "HEAD"],
                [git_cmd, "clean", "-fd", "--quiet"],
                status_args,
            ):
                rc, stdout, stderr = await self._run_process(repair_args, cwd=package_dir)
                if rc != 0:
                    logger.warning(
                        "Could not restore Lean 4 package %s: %s",
                        package_dir.name,
                        (stderr or stdout).strip()[:500],
                    )
                    return False
            if stdout.strip():
                return False
        return True

    async def _prune_mathlib_cache(self, lake_cmd: str) -> None:
        """Delete downloaded Mathlib archives the installed version no longer uses."""
        if not self._owns_mathlib_cache_dir():
            return
        rc, stdout, stderr = await self._run_process(
            [lake_cmd, "exe", "cache", "clean"],
            cwd=self.workspace_dir,
        )
        if rc != 0:
            logger.warning(
                "Could not prune old Mathlib downloads (proof checking is unaffected): %s",
                (stderr or stdout).strip()[:500],
            )

    async def _repair_workspace_after_infrastructure_error(self, output: str) -> bool:
        logger.warning(
            "Lean 4 workspace infrastructure error detected; invalidating workspace cache and refetching Mathlib artifacts. Diagnostic: %s",
            self._format_workspace_infrastructure_error(output),
        )
        async with self._workspace_lock:
            if self._latched_path_problem() is not None:
                return False
            self._workspace_unhealthy_error = ""
            self._clear_workspace_failure()
            self._workspace_ready = False
            await asyncio.to_thread(self._wipe_lake_directory)
            repaired = await self._ensure_workspace_locked()
            if not repaired:
                # Keep a more specific failure the repair attempt recorded.
                if self._workspace_failure_kind != LEAN_WORKSPACE_OUT_OF_MEMORY:
                    self._mark_workspace_unhealthy(output)
            else:
                self._workspace_bootstrap_state = "ready"
                self._workspace_bootstrap_error = ""
                self._clear_workspace_failure()
            return repaired

    async def get_version(self) -> str:
        """Return the Lean 4 version string when available."""
        lean_cmd = self.lean_path or self._resolve_executable("lean")
        returncode, stdout, stderr = await self._run_process(
            [self.lake_path, "env", lean_cmd, "--version"],
            cwd=self.workspace_dir if self.workspace_dir.exists() else Path.cwd(),
            timeout=15,
        )
        if returncode != 0:
            return (stderr or stdout).strip()
        return (stdout or stderr).strip()

    async def _build_compile_receipt(
        self,
        *,
        original_source: str,
        checked_source: str,
        checker_mode: Literal["subprocess", "lsp"],
        timeout: int,
        verification_profile: str,
    ) -> LeanCompileReceipt:
        """Capture immutable evidence only after Lean accepted exact checked bytes."""
        lean_version = (await self.get_version()).strip()
        mathlib_revision = self.get_mathlib_commit().strip()
        if not lean_version or not mathlib_revision:
            raise RuntimeError(
                "Lean accepted the proof, but immutable toolchain evidence could not be captured."
            )
        build = get_build_info()
        original_imports = set(parse_explicit_import_modules(original_source))
        imports = [
            LeanImportEvidence(
                module_name=module,
                parser_version=LEAN_IMPORT_PARSER_VERSION,
                ordinal=index,
                present_in_original_source=module in original_imports,
            )
            for index, module in enumerate(parse_explicit_import_modules(checked_source))
        ]
        payload = {
            "schema_version": LEAN_COMPILE_RECEIPT_VERSION,
            "result": "accepted",
            "checker_mode": checker_mode,
            "verification_profile": verification_profile,
            "verification_profile_version": LEAN_VERIFICATION_PROFILE_VERSION,
            "source_transformation_version": LEAN_SOURCE_TRANSFORMATION_VERSION,
            "source_transformations": transformations_between(original_source, checked_source),
            "original_source_sha256": source_sha256(original_source),
            "original_source_byte_length": len(source_bytes(original_source)),
            "checked_source_sha256": source_sha256(checked_source),
            "checked_source_byte_length": len(source_bytes(checked_source)),
            "checked_source_artifact": "",
            "lean_version": lean_version,
            "mathlib_revision": mathlib_revision,
            "moto_version": build.version,
            "moto_build_commit": build.build_commit,
            "moto_api_contract_version": build.api_contract_version,
            "timeout_seconds": int(timeout),
            "completed_at": datetime.now(timezone.utc),
            "explicit_imports": [item.model_dump(mode="json") for item in imports],
            "migration_kind": "original_verification",
            "receipt_digest": "0" * 64,
        }
        return seal_receipt(LeanCompileReceipt.model_validate(payload))

    async def _attach_success_evidence(
        self,
        result: Lean4Result,
        *,
        original_source: str,
        checked_source: str,
        checker_mode: Literal["subprocess", "lsp"],
        timeout: int,
        verification_profile: str,
    ) -> Lean4Result:
        if not result.success:
            return result
        result.checked_source = checked_source
        result.compile_receipt = await self._build_compile_receipt(
            original_source=original_source,
            checked_source=checked_source,
            checker_mode=checker_mode,
            timeout=timeout,
            verification_profile=verification_profile,
        )
        return result

    def get_cached_version(self) -> str:
        """Return the version observed by bootstrap without invoking Lean."""
        return self._lean_version

    async def ensure_workspace(self) -> bool:
        """Wait for the shared, lazily started Mathlib workspace bootstrap."""
        return await self.await_workspace_ready()

    async def _ensure_workspace_locked(self) -> bool:
        """Create a reusable Mathlib-enabled workspace while holding the workspace lock."""
        if self._latched_path_problem() is not None:
            logger.warning("Lean 4 workspace not prepared: %s", self._workspace_unhealthy_error)
            return False
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

        lean_toolchain_path = self.workspace_dir / "lean-toolchain"
        lakefile_path = self.workspace_dir / "lakefile.lean"
        root_file_path = self.workspace_dir / "MOTOProofWorkspace.lean"

        if not lean_toolchain_path.exists():
            lean_toolchain_path.write_text("leanprover/lean4:stable\n", encoding="utf-8")

        if not lakefile_path.exists():
            lakefile_path.write_text(
                "\n".join(
                    [
                        "import Lake",
                        "open Lake DSL",
                        "",
                        "package «moto_proof_workspace» where",
                        "",
                        "require mathlib from git",
                        '  "https://github.com/leanprover-community/mathlib4.git"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

        if not root_file_path.exists():
            root_file_path.write_text("import Mathlib\n", encoding="utf-8")

        lake_cmd = self.lake_path
        if not shutil.which(Path(lake_cmd).name) and not Path(lake_cmd).exists():
            logger.warning("Lean 4 workspace not ready: 'lake' executable was not found.")
            return False

        mathlib_pkg_dir = self.workspace_dir / ".lake" / "packages" / "mathlib"
        manifest_path = self.workspace_dir / "lake-manifest.json"

        if not mathlib_pkg_dir.exists() or not self._workspace_ready:
            self._note_shared_mathlib_cache()
            if not await self._restore_interrupted_package_checkouts():
                logger.warning(
                    "Lean 4 package checkout could not be restored; wiping .lake and reinstalling Mathlib."
                )
                await asyncio.to_thread(self._wipe_lake_directory)

            # Mathlib is installed once and then kept at its recorded version:
            # `lake update` would move it to the newest Mathlib on every start.
            if not mathlib_pkg_dir.exists() or not manifest_path.exists():
                logger.info("Installing Mathlib into the Lean 4 workspace at %s", self.workspace_dir)

                # NO TIMEOUT: lake update clones the multi-GB Mathlib repo. Do NOT add a timeout here.
                update_rc, update_stdout, update_stderr = await self._run_process(
                    [lake_cmd, "update"],
                    cwd=self.workspace_dir,
                )
                if update_rc != 0:
                    combined_update_output = "\n".join(
                        part for part in (update_stdout, update_stderr) if part
                    ).strip()
                    lake_dir = self.workspace_dir / ".lake"
                    if lake_dir.exists() and self._is_stale_lake_state(combined_update_output):
                        logger.warning(
                            "lake update failed due to stale .lake state; wiping .lake directory and retrying."
                        )
                        await asyncio.to_thread(self._wipe_lake_directory)
                        # NO TIMEOUT: lake update clones the multi-GB Mathlib repo. Do NOT add a timeout here.
                        update_rc, update_stdout, update_stderr = await self._run_process(
                            [lake_cmd, "update"],
                            cwd=self.workspace_dir,
                        )
                    if update_rc != 0:
                        await self._record_workspace_setup_failure(update_stderr or update_stdout)
                        logger.warning(
                            "Lean 4 workspace update failed: %s",
                            (update_stderr or update_stdout).strip(),
                        )
                        return False
            else:
                logger.info(
                    "Preparing Lean 4 workspace at %s with installed Mathlib %s",
                    self.workspace_dir,
                    self.get_mathlib_commit()[:12] or "<unknown>",
                )

            # The project's lean-toolchain MUST match Mathlib's pinned toolchain,
            # otherwise `lake exe cache get` refuses to download the prebuilt
            # `.olean` files. When that happens, every later `import Mathlib`
            # tries to read object files compiled with a different Lean version
            # (or missing entirely) and aborts with:
            #     error: object file '.../Mathlib/....olean' ...
            # Align the toolchains automatically and re-run `lake update` so the
            # workspace is actually usable for proof checking.
            if self._align_toolchain_with_mathlib(lean_toolchain_path, mathlib_pkg_dir):
                logger.info(
                    "Aligned workspace lean-toolchain with Mathlib; re-running lake update."
                )
                # NO TIMEOUT: lake update clones the multi-GB Mathlib repo. Do NOT add a timeout here.
                update_rc, update_stdout, update_stderr = await self._run_process(
                    [lake_cmd, "update"],
                    cwd=self.workspace_dir,
                )
                if update_rc != 0:
                    await self._record_workspace_setup_failure(update_stderr or update_stdout)
                    logger.warning(
                        "Lean 4 workspace update after toolchain alignment failed: %s",
                        (update_stderr or update_stdout).strip(),
                    )
                    return False

            cache_rc, cache_stdout, cache_stderr = await self._fetch_mathlib_cache(
                lake_cmd=lake_cmd,
                cwd=self.workspace_dir,
            )
            if cache_rc != 0:
                await self._record_workspace_setup_failure(cache_stderr or cache_stdout)
                logger.error(
                    "Lean 4 Mathlib cache fetch failed; proof checking would hit "
                    "'object file' errors. Details: %s",
                    (cache_stderr or cache_stdout).strip(),
                )
                return False

            # Sanity check: verify the cache is actually usable before marking ready.
            # lake exe cache get can report success while files are missing on disk.
            # NO TIMEOUT: First-time elaboration of `import Mathlib` against a fresh
            # olean cache can take too long on a cold machine even when all
            # files are present. A timeout here would false-report failure, wipe a
            # valid .lake directory, and loop forever. Do NOT add a timeout.
            sanity_rc, sanity_stdout, sanity_stderr = await self._run_process(
                [lake_cmd, "env", self.lean_path or self._resolve_executable("lean"),
                 root_file_path.name],
                cwd=self.workspace_dir,
            )
            if sanity_rc != 0:
                sanity_output = self._combined_process_output(sanity_stdout, sanity_stderr)
                # Checked first: a memory shortage must never wipe a good install.
                if is_lean_memory_failure_output(sanity_output):
                    self._mark_workspace_out_of_memory(sanity_output)
                    return False
                if self._is_workspace_infrastructure_error(sanity_output):
                    logger.warning(
                        "Lean 4 workspace sanity check failed — Mathlib cache is incomplete. "
                        "Wiping .lake and marking unhealthy. Details: %s",
                        sanity_output[:500],
                    )
                    await asyncio.to_thread(self._wipe_lake_directory)
                else:
                    logger.warning(
                        "Lean 4 workspace sanity check failed; setup will be retried by the next "
                        "proof check or workflow Start. Details: %s",
                        sanity_output[:500],
                    )
                self._mark_workspace_unhealthy(sanity_output)
                return False

            await self._prune_mathlib_cache(lake_cmd)

        self._workspace_ready = True
        self._workspace_unhealthy_error = ""
        return True

    async def _fetch_mathlib_cache(
        self,
        *,
        lake_cmd: str,
        cwd: Path,
    ) -> tuple[int, str, str]:
        """Fetch Mathlib's cache, retrying once after pruning corrupt downloads.

        NO TIMEOUT: This downloads ~6 GB of prebuilt olean files. Do NOT add a timeout.
        """
        cache_args = [lake_cmd, "exe", "cache", "get"]
        cache_rc, cache_stdout, cache_stderr = await self._run_process(
            cache_args,
            cwd=cwd,
        )
        if cache_rc == 0:
            return cache_rc, cache_stdout, cache_stderr

        failed_output = "\n".join(part for part in (cache_stdout, cache_stderr) if part).strip()
        if await self._diagnose_path_failure(failed_output) is not None:
            # The archives are intact; Windows cannot unpack them under this
            # path. Deleting or refetching them would only waste the download.
            return cache_rc, cache_stdout, cache_stderr
        removed_archives = self._remove_failed_mathlib_cache_archives(
            failed_output,
            cache_dir=self.mathlib_cache_dir,
        )
        if removed_archives:
            logger.warning(
                "Lean 4 Mathlib cache fetch failed after corrupt archive download; "
                "removed %d failed .ltar archive(s) and retrying once.",
                removed_archives,
            )
        else:
            logger.warning(
                "Lean 4 Mathlib cache fetch failed; retrying once in case another "
                "cache process left transient state behind. Details: %s",
                failed_output,
            )

        return await self._run_process(
            cache_args,
            cwd=cwd,
        )

    @staticmethod
    def _remove_failed_mathlib_cache_archives(output: str, *, cache_dir: Path) -> int:
        """Delete only the failed `.ltar` archives named by `lake exe cache get`."""
        removed = 0
        seen: set[Path] = set()
        for match in _MATHLIB_CACHE_ARCHIVE_RE.finditer(output or ""):
            archive_path = Path(match.group(1).strip())
            if archive_path in seen:
                continue
            seen.add(archive_path)

            if archive_path.suffix.lower() != ".ltar":
                continue
            in_cache_dir = os.path.normcase(str(archive_path.parent.resolve())) == os.path.normcase(
                str(cache_dir.resolve())
            )
            if archive_path.parent.name.lower() != "mathlib" and not in_cache_dir:
                continue

            try:
                if archive_path.exists():
                    archive_path.unlink()
                    removed += 1
            except OSError as exc:
                logger.debug("Failed to remove corrupt Mathlib cache archive %s: %s", archive_path, exc)
        return removed

    @staticmethod
    def _align_toolchain_with_mathlib(
        workspace_toolchain_path: Path,
        mathlib_pkg_dir: Path,
    ) -> bool:
        """Copy Mathlib's lean-toolchain into the workspace if they differ.

        Returns True when a change was made, False otherwise.
        """
        mathlib_toolchain_path = mathlib_pkg_dir / "lean-toolchain"
        if not mathlib_toolchain_path.exists():
            return False

        try:
            mathlib_toolchain = mathlib_toolchain_path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            logger.debug("Failed to read Mathlib lean-toolchain: %s", exc)
            return False

        if not mathlib_toolchain:
            return False

        try:
            current_toolchain = (
                workspace_toolchain_path.read_text(encoding="utf-8").strip()
                if workspace_toolchain_path.exists()
                else ""
            )
        except OSError as exc:
            logger.debug("Failed to read workspace lean-toolchain: %s", exc)
            current_toolchain = ""

        if current_toolchain == mathlib_toolchain:
            return False

        try:
            workspace_toolchain_path.write_text(
                mathlib_toolchain + "\n", encoding="utf-8"
            )
        except OSError as exc:
            logger.warning("Failed to write workspace lean-toolchain: %s", exc)
            return False

        logger.info(
            "Updated workspace lean-toolchain: '%s' -> '%s'",
            current_toolchain or "<missing>",
            mathlib_toolchain,
        )
        return True

    def _prepare_lean_code(self, lean_code: str) -> str:
        stripped = (lean_code or "").strip()
        if not stripped:
            return ""

        stripped = _strip_markdown_fences(stripped).strip()
        stripped = _deduplicate_leading_import(stripped).strip()
        if not stripped:
            return ""

        first_lines = stripped.splitlines()[:5]
        if not any(line.strip().startswith("import ") for line in first_lines):
            stripped = f"import Mathlib\n\n{stripped}"
        return stripped + "\n"

    @staticmethod
    def _prioritize_errors_in_output(output: str) -> str:
        """Reorder Lean 4 diagnostics so ``error:`` lines come first.

        Lean 4 emits warnings (e.g., deprecation notices) alongside real
        errors. The displayed error preview and the retry prompt excerpt can
        get truncated on the warning line, hiding the actual failure from the
        model. This helper surfaces error lines (and a few lines of trailing
        context) before the remaining diagnostics without dropping any
        information.
        """
        raw = output or ""
        if not raw.strip():
            return raw

        lines = raw.splitlines()
        error_pattern = re.compile(r":\s*error\s*:", re.IGNORECASE)
        error_indices = [idx for idx, line in enumerate(lines) if error_pattern.search(line)]
        if not error_indices:
            return raw

        ordered: list[str] = []
        seen: set[int] = set()
        for idx in error_indices:
            for offset in range(idx, min(len(lines), idx + 4)):
                if offset in seen:
                    continue
                seen.add(offset)
                ordered.append(lines[offset])
        for idx, line in enumerate(lines):
            if idx in seen:
                continue
            seen.add(idx)
            ordered.append(line)
        return "\n".join(ordered)

    @staticmethod
    def _extract_goal_states(output: str) -> str:
        goal_lines = [line for line in output.splitlines() if "⊢" in line or "goals" in line.lower()]
        return "\n".join(goal_lines).strip()

    @staticmethod
    def _extract_error_line_number(output: str, filename: str) -> int:
        pattern = re.compile(rf"{re.escape(filename)}:(\d+):\d+:\s+error:")
        match = pattern.search(output or "")
        if not match:
            return -1
        try:
            return int(match.group(1))
        except ValueError:
            return -1

    @staticmethod
    def _has_no_goals_diagnostic(output: str) -> bool:
        """Return True when Lean's output contains a 'no goals to be solved' error."""
        return bool(_NO_GOALS_DIAGNOSTIC_RE.search(output or ""))

    @staticmethod
    def _annotate_no_goals_hint(error_output: str) -> str:
        """Prepend the targeted 'no goals' hint if Lean reported that diagnostic.

        Appending a concrete repair instruction to the feedback dramatically
        improves the next LLM attempt, because the raw diagnostic by itself
        tends to make models try to *add* more tactics rather than removing
        the extraneous one.
        """
        if not error_output:
            return error_output
        if not Lean4Client._has_no_goals_diagnostic(error_output):
            return error_output
        if _NO_GOALS_HINT in error_output:
            return error_output
        return f"{_NO_GOALS_HINT}\n\n{error_output}"

    @staticmethod
    def _annotate_bad_import_hint(error_output: str) -> str:
        """Prepend a hint when Lean reports a bad/unknown import.

        This tells the LLM that module paths have been renamed and suggests
        alternatives, preventing it from assuming the workspace is broken.
        """
        if not error_output:
            return error_output
        if not _has_bad_import(error_output):
            return error_output
        if _BAD_IMPORT_HINT in error_output:
            return error_output
        return f"{_BAD_IMPORT_HINT}\n\n{error_output}"

    @staticmethod
    def _format_tactic_lines(tactic_list: list[str]) -> list[str]:
        lines: list[str] = []
        for tactic in tactic_list:
            stripped = str(tactic or "").rstrip()
            if not stripped:
                continue
            for line in stripped.splitlines():
                lines.append(f"  {line.rstrip()}")
        return lines

    def _build_tactic_script(
        self,
        theorem_header: str,
        tactic_list: list[str],
    ) -> tuple[str, list[tuple[int, int, str]]]:
        header = (theorem_header or "").strip()
        if not header:
            return "", []

        if ":= by" not in header and not header.rstrip().endswith("by"):
            header = f"{header} := by"

        user_lines = header.splitlines()
        formatted_tactic_lines = self._format_tactic_lines(tactic_list)
        if not formatted_tactic_lines:
            return "", []

        tactic_ranges: list[tuple[int, int, str]] = []
        current_line = len(user_lines) + 1
        for tactic in tactic_list:
            stripped = str(tactic or "").rstrip()
            if not stripped:
                continue
            tactic_lines = [f"  {line.rstrip()}" for line in stripped.splitlines()]
            start_line = current_line
            end_line = current_line + len(tactic_lines) - 1
            tactic_ranges.append((start_line, end_line, stripped))
            user_lines.extend(tactic_lines)
            current_line = end_line + 1

        body = "\n".join(user_lines)
        needs_import = not any(line.strip().startswith("import ") for line in user_lines[:5])
        import_offset = 2 if needs_import else 0
        code = self._prepare_lean_code(body)
        adjusted_ranges = [
            (start + import_offset, end + import_offset, tactic)
            for start, end, tactic in tactic_ranges
        ]
        return code, adjusted_ranges

    @staticmethod
    def _compose_tactic_source_for_evidence(
        theorem_header: str,
        tactic_list: list[str],
    ) -> str:
        """Serialize caller tactic input before checker normalization."""
        header = (theorem_header or "").strip()
        if header and ":= by" not in header and not header.rstrip().endswith("by"):
            header = f"{header} := by"
        lines = [header] if header else []
        for tactic in tactic_list:
            stripped = str(tactic or "").rstrip()
            if stripped:
                lines.extend(f"  {line.rstrip()}" for line in stripped.splitlines())
        return "\n".join(lines)

    @staticmethod
    def _extract_tactic_error_slice(
        combined_output: str,
        temp_filename: str,
        tactic_ranges: list[tuple[int, int, str]],
    ) -> tuple[str, int]:
        error_line = Lean4Client._extract_error_line_number(combined_output, temp_filename)
        failing_tactic_index = -1
        failing_tactic = ""
        if error_line >= 0:
            for index, (start_line, end_line, tactic) in enumerate(tactic_ranges):
                if start_line <= error_line <= end_line:
                    failing_tactic_index = index
                    failing_tactic = tactic
                    break

        output_lines = (combined_output or "").splitlines()
        matching_index = next(
            (
                idx
                for idx, line in enumerate(output_lines)
                if temp_filename in line and "error:" in line
            ),
            -1,
        )
        if matching_index >= 0:
            error_slice = "\n".join(output_lines[matching_index : matching_index + 6]).strip()
        else:
            error_slice = (combined_output or "").strip()

        if failing_tactic:
            error_slice = (
                f"Likely failing tactic {failing_tactic_index + 1}: {failing_tactic}\n"
                f"{error_slice}"
            ).strip()
        return error_slice, failing_tactic_index

    @recorded_lean_check("check_proof", lean_code_argument)
    async def check_proof(self, lean_code: str, timeout: int = 600, *, allow_placeholders: bool = False) -> Lean4Result:
        """Write a temp Lean file, run Lean 4, and return structured feedback."""
        if not system_config.lean4_enabled:
            return Lean4Result(success=False, error_output="Lean 4 is disabled in system configuration.")

        prepared_code = self._prepare_lean_code(lean_code)
        if not prepared_code:
            return Lean4Result(success=False, error_output="No Lean 4 code was provided.")

        # Fast pre-check: reject placeholder proofs before invoking Lean so
        # the model learns the rejection reason even when Lean would have
        # compiled the file with only a warning. LeanOJ can opt out when it
        # intentionally wants to harvest a compiling incomplete scaffold.
        placeholder = _detect_forbidden_placeholder(prepared_code)
        if placeholder and not allow_placeholders:
            return Lean4Result(
                success=False,
                error_output=_format_placeholder_rejection(placeholder, from_lean_diagnostic=False),
            )

        workspace_ready = await self.ensure_workspace()
        if not workspace_ready:
            return self._workspace_unavailable_result()

        temp_filename = f"MOTOProofCheck_{uuid.uuid4().hex}.lean"
        async with self.lean_execution_gate().slot():
            workspace_ready = await self.ensure_workspace()
            if not workspace_ready:
                return self._workspace_unavailable_result()
            repair_generation = Lean4Client._workspace_repair_generation
            returncode, stdout, stderr = await self._run_lean_file_once(
                temp_filename=temp_filename,
                prepared_code=prepared_code,
                timeout=timeout,
            )
        combined_output = self._combined_process_output(stdout, stderr)
        if returncode != 0 and is_lean_memory_failure_output(combined_output):
            return self._out_of_memory_result(combined_output, raw_stderr=stderr.strip())
        if self._is_workspace_infrastructure_error(combined_output):
            # Repair rewrites the shared workspace, so it runs alone.
            async with self.lean_execution_gate().slot(exclusive=True):
                repaired = await self._repair_once_since(repair_generation, combined_output)
                if repaired:
                    returncode, stdout, stderr = await self._run_lean_file_once(
                        temp_filename=temp_filename,
                        prepared_code=prepared_code,
                        timeout=timeout,
                    )
                    combined_output = self._combined_process_output(stdout, stderr)
                    if returncode != 0 and is_lean_memory_failure_output(combined_output):
                        return self._out_of_memory_result(combined_output, raw_stderr=stderr.strip())
                elif self._workspace_failure_kind == LEAN_WORKSPACE_OUT_OF_MEMORY:
                    return self._workspace_unavailable_result()
                if self._is_workspace_infrastructure_error(combined_output):
                    self._mark_workspace_unhealthy(combined_output)
                    return Lean4Result(
                        success=False,
                        error_output=self._workspace_unhealthy_error,
                        goal_states=self._extract_goal_states(combined_output),
                        raw_stderr=stderr.strip(),
                    )

        goal_states = self._extract_goal_states(combined_output)

        # Positive pass: Lean must exit cleanly AND the diagnostics must
        # not contain an `error:` line AND must not contain Lean's own
        # "declaration uses 'sorry'" warning. We treat the sorry warning
        # as a proof-level failure so vacuous proofs cannot slip through.
        lowered = combined_output.lower()
        has_error_diagnostic = "error:" in lowered
        has_sorry_warning = _output_contains_sorry_warning(combined_output)
        lean_exited_cleanly = returncode == 0
        positive_pass = lean_exited_cleanly and not has_error_diagnostic and (allow_placeholders or not has_sorry_warning)

        if positive_pass:
            result = Lean4Result(
                success=True,
                error_output="",
                diagnostic_output=combined_output,
                goal_states=goal_states,
                raw_stderr=stderr.strip(),
            )
            try:
                return await self._attach_success_evidence(
                    result,
                    original_source=lean_code,
                    checked_source=prepared_code,
                    checker_mode="subprocess",
                    timeout=timeout,
                    verification_profile=(
                        "partial_scaffold" if allow_placeholders else "full_proof"
                    ),
                )
            except Exception as exc:
                logger.error("Lean proof evidence capture failed after acceptance: %s", exc)
                return Lean4Result(
                    success=False,
                    error_output=(
                        "LEAN 4 EVIDENCE ERROR: Lean accepted the source, but immutable "
                        "proof-time evidence could not be captured. The proof was not registered."
                    ),
                )

        if has_sorry_warning and not has_error_diagnostic and lean_exited_cleanly:
            rejection = _format_placeholder_rejection("sorry", from_lean_diagnostic=True)
            detail = f"{rejection}\n\nOriginal Lean 4 diagnostics:\n{combined_output}".strip()
            return Lean4Result(
                success=False,
                error_output=detail,
                goal_states=goal_states,
                raw_stderr=stderr.strip(),
            )

        error_output = combined_output or "Lean 4 rejected the proof without additional diagnostics."
        return Lean4Result(
            success=False,
            error_output=self._annotate_bad_import_hint(
                self._annotate_no_goals_hint(self._prioritize_errors_in_output(error_output))
            ),
            goal_states=goal_states,
            raw_stderr=stderr.strip(),
        )

    @recorded_lean_check("audit_axioms", axiom_audit_argument)
    async def audit_axioms(self, lean_code: str, timeout: int = 600) -> LeanAxiomAudit:
        """Ask the Lean kernel which axioms the declarations of ``lean_code`` depend on.

        Runs a second subprocess check of an audit copy of an already accepted
        source. It never starts workspace setup, repairs the workspace, or
        produces a compile receipt; anything that keeps Lean from reporting
        is returned as ``unavailable`` for the caller to decide on.
        """
        if not system_config.lean4_enabled:
            return LeanAxiomAudit(status="unavailable", detail="Lean 4 is disabled.")
        prepared_code = self._prepare_lean_code(lean_code)
        if not prepared_code:
            return LeanAxiomAudit(status="unavailable", detail="No Lean 4 code was provided.")
        if not self.get_workspace_status()["ready"]:
            return LeanAxiomAudit(status="unavailable", detail="The Lean 4 workspace is not ready.")

        cache_key = hashlib.sha256(prepared_code.encode("utf-8")).hexdigest()
        cached = self._axiom_audit_cache.get(cache_key)
        if cached is not None:
            self._axiom_audit_cache.move_to_end(cache_key)
            return cached
        marker = f"MOTO_AXIOM_AUDIT_{uuid.uuid4().hex}"
        audit_source = _build_axiom_audit_source(prepared_code, marker)
        temp_filename = f"MOTOAxiomAudit_{uuid.uuid4().hex}.lean"
        async with self.lean_execution_gate().slot():
            returncode, stdout, stderr = await self._run_lean_file_once(
                temp_filename=temp_filename,
                prepared_code=audit_source,
                timeout=timeout,
            )
        combined_output = self._combined_process_output(stdout, stderr)
        audit = _parse_axiom_audit_output(returncode, combined_output, marker)
        if audit.status in {"reported", "blocked"}:
            self._axiom_audit_cache[cache_key] = audit
            while len(self._axiom_audit_cache) > _AXIOM_AUDIT_CACHE_LIMIT:
                self._axiom_audit_cache.popitem(last=False)
        return audit

    @recorded_lean_check("probe_hypotheses", hypothesis_probe_argument)
    async def probe_hypothesis_vacuity(
        self, lean_code: str, theorem_name: str, timeout: int = 600
    ) -> LeanHypothesisProbe:
        """Try to prove that the hypotheses of an accepted theorem contradict each other.

        Like ``audit_axioms``, this runs a second subprocess check of a copy of
        an already accepted source. It never starts workspace setup, repairs the
        workspace, or produces a compile receipt. Only ``contradictory`` carries
        evidence; every other result says nothing about whether the hypotheses
        can hold.
        """
        name = str(theorem_name or "").strip()
        if not system_config.lean4_enabled:
            return LeanHypothesisProbe(status="unavailable", detail="Lean 4 is disabled.")
        if not name or not _LEAN_NAME_PATTERN.match(name):
            return LeanHypothesisProbe(status="unavailable", detail="No usable theorem name.")
        prepared_code = self._prepare_lean_code(lean_code)
        if not prepared_code:
            return LeanHypothesisProbe(status="unavailable", detail="No Lean 4 code was provided.")
        if not self.get_workspace_status()["ready"]:
            return LeanHypothesisProbe(
                status="unavailable", detail="The Lean 4 workspace is not ready."
            )

        cache_key = hashlib.sha256(f"{name}\n{prepared_code}".encode("utf-8")).hexdigest()
        cached = self._hypothesis_probe_cache.get(cache_key)
        if cached is not None:
            self._hypothesis_probe_cache.move_to_end(cache_key)
            return cached
        marker = f"MOTO_HYPOTHESIS_PROBE_{uuid.uuid4().hex}"
        probe_source = _build_hypothesis_probe_source(prepared_code, name, marker)
        temp_filename = f"MOTOHypothesisProbe_{uuid.uuid4().hex}.lean"
        async with self.lean_execution_gate().slot():
            returncode, stdout, stderr = await self._run_lean_file_once(
                temp_filename=temp_filename,
                prepared_code=probe_source,
                timeout=timeout,
            )
        combined_output = self._combined_process_output(stdout, stderr)
        probe = _parse_hypothesis_probe_output(returncode, combined_output, marker)
        if probe.status != "unavailable":
            self._hypothesis_probe_cache[cache_key] = probe
            while len(self._hypothesis_probe_cache) > _HYPOTHESIS_PROBE_CACHE_LIMIT:
                self._hypothesis_probe_cache.popitem(last=False)
        return probe

    @recorded_lean_check("check_tactic_script", tactic_script_argument)
    async def check_tactic_script(
        self,
        theorem_header: str,
        tactic_list: list[str],
        timeout: int = 600,
    ) -> Lean4Result:
        """Compile-check a theorem header plus tactic list using the standard Lean subprocess path.

        When Lean reports ``no goals to be solved`` at an identifiable tactic
        index, this method performs a single deterministic auto-repair pass by
        dropping the extraneous tactic(s) and re-checking before returning the
        result. This avoids burning an LLM retry on a purely mechanical fix.
        """
        if not system_config.lean4_enabled:
            return Lean4Result(success=False, error_output="Lean 4 is disabled in system configuration.")

        return await self._check_tactic_script_with_auto_repair(
            theorem_header=theorem_header,
            tactic_list=list(tactic_list or []),
            timeout=timeout,
            auto_repair_attempts_remaining=1,
        )

    async def _check_tactic_script_with_auto_repair(
        self,
        *,
        theorem_header: str,
        tactic_list: list[str],
        timeout: int,
        auto_repair_attempts_remaining: int,
    ) -> Lean4Result:
        result = await self._run_tactic_script_once(
            theorem_header=theorem_header,
            tactic_list=tactic_list,
            timeout=timeout,
        )

        if (
            not result.success
            and auto_repair_attempts_remaining > 0
            and result.failing_tactic_index >= 0
            and self._has_no_goals_diagnostic(result.error_output)
            and result.failing_tactic_index < len(tactic_list)
        ):
            trimmed = tactic_list[: result.failing_tactic_index]
            if trimmed and trimmed != tactic_list:
                logger.info(
                    "Lean 4 reported 'no goals' at tactic index %s; "
                    "auto-trimming %s trailing tactic(s) and retrying once.",
                    result.failing_tactic_index,
                    len(tactic_list) - len(trimmed),
                )
                repaired = await self._check_tactic_script_with_auto_repair(
                    theorem_header=theorem_header,
                    tactic_list=trimmed,
                    timeout=timeout,
                    auto_repair_attempts_remaining=auto_repair_attempts_remaining - 1,
                )
                if repaired.success:
                    return repaired

        return result

    async def _run_tactic_script_once(
        self,
        *,
        theorem_header: str,
        tactic_list: list[str],
        timeout: int,
    ) -> Lean4Result:
        prepared_code, tactic_ranges = self._build_tactic_script(theorem_header, tactic_list)
        if not prepared_code:
            return Lean4Result(success=False, error_output="No tactic script could be constructed from the provided theorem header and tactics.")

        placeholder = _detect_forbidden_placeholder(prepared_code)
        if placeholder:
            return Lean4Result(
                success=False,
                error_output=_format_placeholder_rejection(placeholder, from_lean_diagnostic=False),
            )

        workspace_ready = await self.ensure_workspace()
        if not workspace_ready:
            return self._workspace_unavailable_result(tactic_script=True)

        temp_filename = f"MOTOProofTacticCheck_{uuid.uuid4().hex}.lean"
        async with self.lean_execution_gate().slot():
            workspace_ready = await self.ensure_workspace()
            if not workspace_ready:
                return self._workspace_unavailable_result(tactic_script=True)
            repair_generation = Lean4Client._workspace_repair_generation
            returncode, stdout, stderr = await self._run_lean_file_once(
                temp_filename=temp_filename,
                prepared_code=prepared_code,
                timeout=timeout,
            )
        combined_output = self._combined_process_output(stdout, stderr)
        if returncode != 0 and is_lean_memory_failure_output(combined_output):
            return self._out_of_memory_result(
                combined_output, raw_stderr=stderr.strip(), tactic_script=True
            )
        if self._is_workspace_infrastructure_error(combined_output):
            # Repair rewrites the shared workspace, so it runs alone.
            async with self.lean_execution_gate().slot(exclusive=True):
                repaired = await self._repair_once_since(repair_generation, combined_output)
                if repaired:
                    returncode, stdout, stderr = await self._run_lean_file_once(
                        temp_filename=temp_filename,
                        prepared_code=prepared_code,
                        timeout=timeout,
                    )
                    combined_output = self._combined_process_output(stdout, stderr)
                    if returncode != 0 and is_lean_memory_failure_output(combined_output):
                        return self._out_of_memory_result(
                            combined_output, raw_stderr=stderr.strip(), tactic_script=True
                        )
                elif self._workspace_failure_kind == LEAN_WORKSPACE_OUT_OF_MEMORY:
                    return self._workspace_unavailable_result(tactic_script=True)
                if self._is_workspace_infrastructure_error(combined_output):
                    self._mark_workspace_unhealthy(combined_output)
                    error_output = self._workspace_unhealthy_error
                    return Lean4Result(
                        success=False,
                        error_output=error_output,
                        goal_states=self._extract_goal_states(combined_output),
                        raw_stderr=stderr.strip(),
                        tactic_error_slice=error_output,
                        failing_tactic_index=-1,
                    )

        goal_states = self._extract_goal_states(combined_output)
        lowered = combined_output.lower()
        has_error_diagnostic = "error:" in lowered
        has_sorry_warning = _output_contains_sorry_warning(combined_output)
        lean_exited_cleanly = returncode == 0
        positive_pass = (
            lean_exited_cleanly
            and not has_error_diagnostic
            and not has_sorry_warning
        )
        tactic_error_slice, failing_tactic_index = self._extract_tactic_error_slice(
            combined_output,
            temp_filename,
            tactic_ranges,
        )

        if positive_pass:
            result = Lean4Result(
                success=True,
                error_output="",
                diagnostic_output=combined_output,
                goal_states=goal_states,
                raw_stderr=stderr.strip(),
                tactic_error_slice="",
                failing_tactic_index=-1,
            )
            try:
                return await self._attach_success_evidence(
                    result,
                    original_source=self._compose_tactic_source_for_evidence(
                        theorem_header, tactic_list
                    ),
                    checked_source=prepared_code,
                    checker_mode="subprocess",
                    timeout=timeout,
                    verification_profile="tactic_script",
                )
            except Exception as exc:
                logger.error("Lean tactic evidence capture failed after acceptance: %s", exc)
                return Lean4Result(
                    success=False,
                    error_output=(
                        "LEAN 4 EVIDENCE ERROR: Lean accepted the tactic script, but immutable "
                        "proof-time evidence could not be captured. The proof was not registered."
                    ),
                    tactic_error_slice="Immutable proof-time evidence capture failed.",
                )

        if has_sorry_warning and not has_error_diagnostic and lean_exited_cleanly:
            rejection = _format_placeholder_rejection("sorry", from_lean_diagnostic=True)
            detail = f"{rejection}\n\nOriginal Lean 4 diagnostics:\n{combined_output}".strip()
            return Lean4Result(
                success=False,
                error_output=detail,
                goal_states=goal_states,
                raw_stderr=stderr.strip(),
                tactic_error_slice=rejection,
                failing_tactic_index=failing_tactic_index,
            )

        error_output = tactic_error_slice or combined_output or "Lean 4 rejected the tactic script without additional diagnostics."
        return Lean4Result(
            success=False,
            error_output=self._annotate_bad_import_hint(
                self._annotate_no_goals_hint(self._prioritize_errors_in_output(error_output))
            ),
            goal_states=goal_states,
            raw_stderr=stderr.strip(),
            tactic_error_slice=self._annotate_bad_import_hint(
                self._annotate_no_goals_hint(tactic_error_slice)
            ),
            failing_tactic_index=failing_tactic_index,
        )


class Lean4LspClient(Lean4Client):
    """Persistent Lean LSP client with subprocess fallback."""

    def __init__(self, lean_path: str, workspace_dir: str, *, idle_timeout: int = 600) -> None:
        super().__init__(lean_path=lean_path, workspace_dir=workspace_dir)
        self._idle_timeout = max(int(idle_timeout or 0), 0)
        self._subprocess_fallback = Lean4Client(lean_path=lean_path, workspace_dir=workspace_dir)
        self._server_process: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task[None]] = None
        self._stderr_task: Optional[asyncio.Task[None]] = None
        self._startup_lock = asyncio.Lock()
        # One check at a time on the server; waiting workflow checks go first.
        self._operation_gate = LeanExecutionGate()
        self._pending_responses: dict[int, asyncio.Future[Any]] = {}
        self._diagnostics_by_uri: dict[str, dict[str, Any]] = {}
        self._file_progress_by_uri: dict[str, dict[str, Any]] = {}
        self._open_document_versions: dict[str, int] = {}
        self._stderr_buffer: list[str] = []
        self._next_request_id = 0
        self._next_document_version = 0
        self._initialized = False
        self._lsp_healthy = True
        # After a server failure LSP is retried once this monotonic time passes;
        # the wait doubles with each failure in a row and resets on a success.
        self._lsp_retry_at = 0.0
        self._lsp_failure_backoff = 0.0
        self._idle_handle: Optional[asyncio.TimerHandle] = None
        self._expected_shutdown = False
        self._server_mathlib_loading_noted = False
        self._room_task: Optional[asyncio.Task[None]] = None
        # True while the running server holds its slot in the shared Lean gate.
        self._server_slot_held = False
        self._closed = False
        self.lean_execution_gate().set_resident_release_hook(self._make_room_for_queued_work)

    def uses_persistent_server(self) -> bool:
        return True

    def is_server_active(self) -> bool:
        return bool(
            self._server_process
            and self._server_process.returncode is None
            and self._initialized
            and self._reader_task is not None
            and not self._reader_task.done()
        )

    async def warm_start(self) -> None:
        """Compatibility wrapper for explicitly requested workspace/LSP preparation."""
        await self.await_workspace_ready()

    async def _after_workspace_bootstrap(self) -> None:
        self._subprocess_fallback._workspace_ready = True
        self._subprocess_fallback._workspace_bootstrap_state = "ready"
        self._subprocess_fallback._workspace_unhealthy_error = ""
        self._subprocess_fallback._workspace_bootstrap_error = ""
        if not system_config.lean4_lsp_enabled or not self._lsp_usable():
            return
        try:
            await self._ensure_server_started()
        except Exception as exc:
            await self._mark_unhealthy(f"warm start failed: {exc}")

    async def close(self) -> None:
        # A closed client never starts another server (a check already waiting
        # on it falls back to subprocess).
        self._closed = True
        await super().close()
        await self._subprocess_fallback.close()
        await self._shutdown_server(mark_unhealthy=False)

    def _cancel_idle_shutdown(self) -> None:
        if self._idle_handle is not None:
            self._idle_handle.cancel()
            self._idle_handle = None

    def _schedule_idle_shutdown(self) -> None:
        self._cancel_idle_shutdown()
        if self._idle_timeout <= 0 or not self.is_server_active():
            return
        loop = asyncio.get_running_loop()
        self._idle_handle = loop.call_later(
            self._idle_timeout,
            lambda: asyncio.create_task(self._shutdown_if_idle()),
        )

    async def _shutdown_if_idle(self) -> None:
        if self._operation_gate.busy() or self._operation_gate.has_waiters():
            self._schedule_idle_shutdown()
            return
        # Hold the server's gate so no check starts a new server mid-shutdown.
        await self._operation_gate.acquire(priority=LEAN_PRIORITY_WORKFLOW)
        try:
            await self._shutdown_server(mark_unhealthy=False)
        finally:
            self._operation_gate.release()

    def _make_room_for_queued_work(self) -> None:
        """Stop the idle server when queued Lean work needs its memory or a repair is due."""
        if self._room_task is not None and not self._room_task.done():
            return
        if self._server_process is None:
            return
        if self._operation_gate.busy() or self._operation_gate.has_waiters():
            return  # it stops taking new work (see _lsp_usable) and is stopped once idle
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        logger.info("Stopping the idle Lean 4 LSP server so queued Lean work can run.")
        self._room_task = loop.create_task(self._shutdown_if_idle())

    async def _shutdown_server(self, *, mark_unhealthy: bool) -> None:
        self._cancel_idle_shutdown()

        if mark_unhealthy:
            self._lsp_healthy = False

        # Signal the reader loop that any upcoming EOF is intentional so it
        # does not log the shutdown as an unexpected failure.
        self._expected_shutdown = True

        process = self._server_process
        self._server_process = None
        self._initialized = False
        # Take this server's reader tasks now: awaiting the exit below can let a
        # new server start, and its tasks must not be cancelled here.
        server_tasks = [self._reader_task, self._stderr_task]
        self._reader_task = None
        self._stderr_task = None
        slot_held = self._server_slot_held
        self._server_slot_held = False

        pending = list(self._pending_responses.values())
        self._pending_responses.clear()
        for future in pending:
            if not future.done():
                future.set_exception(RuntimeError("Lean 4 LSP server stopped before replying."))

        try:
            if process is not None:
                if process.stdin is not None and not process.stdin.is_closing():
                    process.stdin.close()
                    with suppress(Exception):
                        await process.stdin.wait_closed()
                if process.returncode is None:
                    process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), timeout=5)
                    except asyncio.TimeoutError:
                        process.kill()
                        with suppress(Exception):
                            await process.wait()

            for task in server_tasks:
                if task is not None:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        finally:
            # Also when this shutdown is cancelled midway: never orphan the
            # server process or keep its gate slot.
            if process is not None and process.returncode is None:
                with suppress(Exception):
                    process.kill()
            for task in server_tasks:
                if task is not None and not task.done():
                    task.cancel()
            self._server_mathlib_loading_noted = False
            if slot_held:
                # Only now has this server's memory been given back.
                self.lean_execution_gate().release_resident()

        self._diagnostics_by_uri.clear()
        self._file_progress_by_uri.clear()
        self._open_document_versions.clear()

    def _stderr_tail(self) -> str:
        return "\n".join(self._stderr_buffer[-200:]).strip()

    def _next_id(self) -> int:
        self._next_request_id += 1
        return self._next_request_id

    def _next_version(self) -> int:
        self._next_document_version += 1
        return self._next_document_version

    async def _read_message(self, reader: asyncio.StreamReader) -> dict[str, Any]:
        headers: dict[str, str] = {}
        while True:
            line = await reader.readline()
            if not line:
                raise EOFError("Lean 4 LSP stream closed.")
            if line in (b"\r\n", b"\n"):
                break
            decoded = line.decode("utf-8", errors="replace").strip()
            if ":" not in decoded:
                continue
            key, value = decoded.split(":", 1)
            headers[key.strip().lower()] = value.strip()

        content_length_raw = headers.get("content-length", "")
        if not content_length_raw:
            raise ValueError("Lean 4 LSP message did not include Content-Length.")

        content_length = int(content_length_raw)
        payload = await reader.readexactly(content_length)
        return json.loads(payload.decode("utf-8", errors="replace"))

    async def _write_message(self, payload: dict[str, Any]) -> None:
        if self._server_process is None or self._server_process.stdin is None or self._server_process.returncode is not None:
            raise RuntimeError("Lean 4 LSP server is not running.")

        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("utf-8")
        self._server_process.stdin.write(header + body)
        await self._server_process.stdin.drain()

    async def _send_request(self, method: str, params: dict[str, Any], *, timeout: int) -> Any:
        request_id = self._next_id()
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._pending_responses[request_id] = future
        await self._write_message(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": params,
            }
        )
        try:
            return await asyncio.wait_for(future, timeout=timeout)
        finally:
            self._pending_responses.pop(request_id, None)

    async def _send_notification(self, method: str, params: dict[str, Any]) -> None:
        await self._write_message(
            {
                "jsonrpc": "2.0",
                "method": method,
                "params": params,
            }
        )

    def _store_diagnostics(self, params: dict[str, Any]) -> None:
        uri = str(params.get("uri", "") or "").strip()
        if not uri:
            return
        version = params.get("version")
        if version is None:
            version = self._open_document_versions.get(uri, -1)
        self._diagnostics_by_uri[uri] = {
            "version": int(version) if isinstance(version, int) else self._open_document_versions.get(uri, -1),
            "diagnostics": list(params.get("diagnostics") or []),
        }

    def _store_file_progress(self, params: dict[str, Any]) -> None:
        text_document = params.get("textDocument") or {}
        uri = str(text_document.get("uri", "") or "").strip()
        if not uri:
            return
        processing = list(params.get("processing") or [])
        self._file_progress_by_uri[uri] = {
            "version": text_document.get("version", self._open_document_versions.get(uri, -1)),
            "fatal_error": any(item.get("kind") == "fatalError" for item in processing if isinstance(item, dict)),
        }

    async def _reader_loop(self) -> None:
        assert self._server_process is not None and self._server_process.stdout is not None
        reader = self._server_process.stdout

        try:
            while True:
                payload = await self._read_message(reader)
                if "id" in payload and ("result" in payload or "error" in payload):
                    response_id = payload.get("id")
                    future = self._pending_responses.get(response_id)
                    if future is None or future.done():
                        continue
                    if "error" in payload and payload["error"]:
                        error = payload["error"]
                        future.set_exception(RuntimeError(f"Lean 4 LSP error: {error}"))
                    else:
                        future.set_result(payload.get("result"))
                    continue

                method = str(payload.get("method", "") or "")
                params = payload.get("params") or {}
                if method == "textDocument/publishDiagnostics" and isinstance(params, dict):
                    self._store_diagnostics(params)
                elif method == "$/lean/fileProgress" and isinstance(params, dict):
                    self._store_file_progress(params)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._expected_shutdown:
                logger.info("Lean 4 LSP reader exited after idle shutdown")
            else:
                logger.warning("Lean 4 LSP reader stopped: %s", exc)
            pending = list(self._pending_responses.values())
            self._pending_responses.clear()
            for future in pending:
                if not future.done():
                    future.set_exception(RuntimeError(f"Lean 4 LSP reader stopped: {exc}"))

    async def _stderr_loop(self) -> None:
        assert self._server_process is not None and self._server_process.stderr is not None
        reader = self._server_process.stderr
        try:
            while True:
                line = await reader.readline()
                if not line:
                    return
                decoded = line.decode("utf-8", errors="replace").rstrip()
                if decoded:
                    self._stderr_buffer.append(decoded)
                    if len(self._stderr_buffer) > 200:
                        self._stderr_buffer = self._stderr_buffer[-200:]
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Lean 4 LSP stderr reader stopped: %s", exc)

    async def _ensure_server_started(self) -> bool:
        if not self._lsp_healthy:
            return False

        async with self._startup_lock:
            if self.is_server_active():
                return True

            if self._server_process is not None:
                # Exited, or its reader stopped: replace it with a fresh server.
                await self._shutdown_server(mark_unhealthy=False)

            if self._closed or not self.lean_execution_gate().try_acquire_resident():
                # No room for another Mathlib load now (or a repair is due):
                # this check runs as a queued subprocess instead.
                return False
            self._server_slot_held = True
            try:
                process = await asyncio.create_subprocess_exec(
                    self.lake_path,
                    "serve",
                    cwd=str(self.workspace_dir),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                self._server_process = process
                self._expected_shutdown = False
                self._reader_task = asyncio.create_task(self._reader_loop())
                self._stderr_task = asyncio.create_task(self._stderr_loop())

                root_uri = self.workspace_dir.resolve().as_uri()
                await self._send_request(
                    "initialize",
                    {
                        "processId": None,
                        "rootPath": str(self.workspace_dir),
                        "rootUri": root_uri,
                        "capabilities": {},
                        "clientInfo": {"name": "MOTO", "version": "build4"},
                        "workspaceFolders": [
                            {
                                "uri": root_uri,
                                "name": self.workspace_dir.name or "workspace",
                            }
                        ],
                    },
                    timeout=30,
                )
                await self._send_notification("initialized", {})
                self._initialized = True
                if self._closed:
                    # The client was closed while this server started.
                    await self._shutdown_server(mark_unhealthy=False)
                    return False
                self._schedule_idle_shutdown()
                logger.info("Lean 4 LSP server started for workspace %s", self.workspace_dir)
                return True
            except asyncio.CancelledError:
                # Stopped while starting: stop the half-started server and give
                # back its gate slot before passing the cancellation on.
                await asyncio.shield(self._shutdown_server(mark_unhealthy=False))
                raise
            except Exception as exc:
                await self._mark_unhealthy(f"startup failed: {type(exc).__name__}: {exc}")
                return False

    async def _mark_unhealthy(self, reason: str) -> None:
        self._lsp_failure_backoff = min(
            max(self._lsp_failure_backoff * 2, _LSP_RETRY_BACKOFF_MIN_SECONDS),
            _LSP_RETRY_BACKOFF_MAX_SECONDS,
        )
        self._lsp_retry_at = time.monotonic() + self._lsp_failure_backoff
        logger.warning(
            "Lean 4 LSP unhealthy; using subprocess mode and retrying LSP in %.0f s: %s",
            self._lsp_failure_backoff,
            reason or "(no detail)",
        )
        await self._shutdown_server(mark_unhealthy=True)

    def _lsp_usable(self) -> bool:
        """True when LSP may be used now, re-enabling it once its retry time passes."""
        if self._closed:
            return False
        gate = self.lean_execution_gate()
        if gate.exclusive_held_or_waiting() or gate.resident_blocking():
            # A repair is due, or queued Lean work needs the server's memory:
            # take no new work so the server can be stopped once idle.
            return False
        if not self._subprocess_fallback._workspace_ready:
            return False  # a failed repair left the shared workspace unusable
        if self._lsp_healthy:
            return True
        if self._lsp_retry_at and time.monotonic() >= self._lsp_retry_at:
            logger.info("Retrying the Lean 4 LSP server after its failure wait.")
            self._lsp_healthy = True
            return True
        return False

    def _note_lsp_success(self) -> None:
        self._lsp_failure_backoff = 0.0

    def _should_overflow_to_subprocess(self) -> bool:
        """Run beside the busy LSP server when memory allows another Lean process."""
        if not (self._operation_gate.busy() or self._operation_gate.has_waiters()):
            return False
        if current_lean_check_priority() > LEAN_PRIORITY_WORKFLOW and self._operation_gate.has_waiters(
            max_priority=LEAN_PRIORITY_WORKFLOW
        ):
            # Workflow checks waiting for the server go first.
            return False
        return self.lean_execution_gate().can_admit_now(require_memory=True)

    async def _acquire_server_or_overflow(self) -> bool:
        """Wait for the LSP server; False means run as a subprocess instead.

        The check keeps its place in the queue while it waits; the choice is
        looked at again periodically so a check queued while memory was short
        can still run beside the server later.
        """
        acquire = asyncio.ensure_future(self._operation_gate.acquire())
        try:
            while True:
                done, _ = await asyncio.wait({acquire}, timeout=_LSP_OVERFLOW_RECHECK_SECONDS)
                if done:
                    acquire.result()
                    return True
                if not self._lsp_usable() or self._should_overflow_to_subprocess():
                    break
        except BaseException:
            await self._abandon_server_acquire(acquire)
            raise
        await self._abandon_server_acquire(acquire)
        return False

    async def _abandon_server_acquire(self, acquire: asyncio.Future) -> None:
        acquire.cancel()
        try:
            await acquire
        except asyncio.CancelledError:
            return
        except Exception:
            return
        # It was granted just as it was abandoned: give the slot back.
        self._release_server()

    def _release_server(self) -> None:
        self._operation_gate.release()
        # The server may now be idle; queued subprocess work may need it stopped.
        self.lean_execution_gate().poke()

    def _lsp_connection_broken(self) -> bool:
        process = self._server_process
        reader = self._reader_task
        return bool(
            process is None
            or process.returncode is not None
            or reader is None
            or reader.done()
        )

    async def _restart_after_timeout(self, timeout: int) -> None:
        # The server may still be elaborating the timed-out file; start fresh for
        # the next check instead of queueing behind it. LSP stays enabled.
        logger.warning(
            "Lean 4 LSP check timed out after %s s; restarting the LSP server for the next check.",
            timeout,
        )
        await self._shutdown_server(mark_unhealthy=False)

    @staticmethod
    def _diagnostic_is_error(diagnostic: dict[str, Any]) -> bool:
        severity = diagnostic.get("severity")
        if severity is not None:
            return int(severity) == 1
        message = str(diagnostic.get("message", "") or "").strip()
        return bool(message)

    @staticmethod
    def _severity_label(diagnostic: dict[str, Any]) -> str:
        severity = diagnostic.get("severity")
        try:
            severity_num = int(severity)
        except (TypeError, ValueError):
            severity_num = 1
        return {
            1: "error",
            2: "warning",
            3: "information",
            4: "hint",
        }.get(severity_num, "error")

    def _format_diagnostic_output(self, temp_filename: str, diagnostics: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for diagnostic in diagnostics:
            range_info = diagnostic.get("range") or {}
            start = range_info.get("start") or {}
            line_number = int(start.get("line", 0) or 0) + 1
            column_number = int(start.get("character", 0) or 0) + 1
            severity = self._severity_label(diagnostic)
            message = str(diagnostic.get("message", "") or "").strip() or "Lean 4 reported a diagnostic without a message."
            message_lines = message.splitlines() or [message]
            lines.append(f"{temp_filename}:{line_number}:{column_number}: {severity}: {message_lines[0]}")
            lines.extend(message_lines[1:])
        return "\n".join(lines).strip()

    def _result_from_diagnostics(
        self,
        temp_filename: str,
        diagnostics: list[dict[str, Any]],
        *,
        tactic_ranges: Optional[list[tuple[int, int, str]]] = None,
        fatal_error: bool = False,
    ) -> Lean4Result:
        combined_output = self._format_diagnostic_output(temp_filename, diagnostics)
        goal_states = self._extract_goal_states(combined_output)
        raw_stderr = self._stderr_tail()
        has_errors = fatal_error or any(self._diagnostic_is_error(diagnostic) for diagnostic in diagnostics)
        has_sorry_warning = _output_contains_sorry_warning(combined_output) or any(
            _output_contains_sorry_warning(str(diagnostic.get("message", "") or ""))
            for diagnostic in diagnostics
        )

        if not has_errors and not has_sorry_warning:
            return Lean4Result(
                success=True,
                error_output="",
                diagnostic_output=combined_output,
                goal_states=goal_states,
                raw_stderr=raw_stderr,
            )

        if has_sorry_warning and not has_errors:
            rejection = _format_placeholder_rejection("sorry", from_lean_diagnostic=True)
            detail = f"{rejection}\n\nOriginal Lean 4 diagnostics:\n{combined_output}".strip()
            return Lean4Result(
                success=False,
                error_output=detail,
                goal_states=goal_states,
                raw_stderr=raw_stderr,
                tactic_error_slice=rejection,
                failing_tactic_index=-1,
            )

        tactic_error_slice = ""
        failing_tactic_index = -1
        if tactic_ranges:
            tactic_error_slice, failing_tactic_index = self._extract_tactic_error_slice(
                combined_output,
                temp_filename,
                tactic_ranges,
            )

        error_output = tactic_error_slice or combined_output
        if not error_output and fatal_error:
            error_output = "Lean 4 LSP reported a fatal error while processing the proof."
        if not error_output:
            error_output = "Lean 4 rejected the proof without additional diagnostics."

        return Lean4Result(
            success=False,
            error_output=self._annotate_bad_import_hint(
                self._annotate_no_goals_hint(self._prioritize_errors_in_output(error_output))
            ),
            goal_states=goal_states,
            raw_stderr=raw_stderr,
            tactic_error_slice=self._annotate_bad_import_hint(
                self._annotate_no_goals_hint(tactic_error_slice)
            ),
            failing_tactic_index=failing_tactic_index,
        )

    async def _check_via_lsp(
        self,
        prepared_code: str,
        *,
        temp_filename: str,
        timeout: int,
        tactic_ranges: Optional[list[tuple[int, int, str]]] = None,
    ) -> Lean4Result:
        if not await self._ensure_server_started():
            raise _LspUnavailableError("Lean 4 LSP server is unavailable.")

        temp_path = self.workspace_dir / temp_filename
        uri = temp_path.resolve().as_uri()
        version = self._next_version()
        self._diagnostics_by_uri.pop(uri, None)
        self._file_progress_by_uri.pop(uri, None)
        self._open_document_versions[uri] = version

        try:
            await asyncio.to_thread(temp_path.write_bytes, prepared_code.encode("utf-8"))
            if not self._server_mathlib_loading_noted:
                # The first file opened makes this server load Mathlib.
                self._server_mathlib_loading_noted = True
                self.lean_execution_gate().note_resident_load()
            await self._send_notification(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": "lean4",
                        "version": version,
                        "text": prepared_code,
                    },
                    "dependencyBuildMode": "once",
                },
            )
            await self._send_request(
                "textDocument/waitForDiagnostics",
                {
                    "uri": uri,
                    "version": version,
                },
                timeout=timeout,
            )

            diagnostic_bundle = self._diagnostics_by_uri.get(uri) or {}
            progress_bundle = self._file_progress_by_uri.get(uri) or {}
            diagnostics = list(diagnostic_bundle.get("diagnostics") or [])
            fatal_error = bool(progress_bundle.get("fatal_error"))
            return self._result_from_diagnostics(
                temp_filename,
                diagnostics,
                tactic_ranges=tactic_ranges,
                fatal_error=fatal_error,
            )
        finally:
            if self.is_server_active():
                with suppress(Exception):
                    await self._send_notification(
                        "textDocument/didClose",
                        {
                            "textDocument": {
                                "uri": uri,
                            }
                        },
                    )
            self._diagnostics_by_uri.pop(uri, None)
            self._file_progress_by_uri.pop(uri, None)
            self._open_document_versions.pop(uri, None)
            with suppress(OSError):
                if temp_path.exists():
                    await asyncio.to_thread(temp_path.unlink)

    @recorded_lean_check("check_proof", lean_code_argument)
    async def check_proof(self, lean_code: str, timeout: int = 600, *, allow_placeholders: bool = False) -> Lean4Result:
        """Check a proof through the persistent Lean LSP when healthy, otherwise fall back."""
        if not system_config.lean4_enabled:
            return Lean4Result(success=False, error_output="Lean 4 is disabled in system configuration.")

        prepared_code = self._prepare_lean_code(lean_code)
        if not prepared_code:
            return Lean4Result(success=False, error_output="No Lean 4 code was provided.")

        placeholder = _detect_forbidden_placeholder(prepared_code)
        if placeholder and allow_placeholders:
            return await self._subprocess_fallback.check_proof(
                lean_code,
                timeout=timeout,
                allow_placeholders=True,
            )
        if placeholder:
            return Lean4Result(
                success=False,
                error_output=_format_placeholder_rejection(placeholder, from_lean_diagnostic=False),
            )

        workspace_ready = await self.ensure_workspace()
        if not workspace_ready:
            return self._workspace_unavailable_result()

        if not self._lsp_usable() or self._should_overflow_to_subprocess():
            return await self._subprocess_fallback.check_proof(lean_code, timeout=timeout)

        result: Optional[Lean4Result] = None
        if await self._acquire_server_or_overflow():
            try:
                if self._lsp_usable():
                    result = await self._lsp_check_proof_locked(lean_code, prepared_code, timeout)
            finally:
                self._release_server()
        if result is None:
            return await self._subprocess_fallback.check_proof(lean_code, timeout=timeout)
        return result

    async def _lsp_check_proof_locked(
        self, lean_code: str, prepared_code: str, timeout: int
    ) -> Optional[Lean4Result]:
        """Run one proof check on the LSP server; None means use subprocess instead."""
        self._cancel_idle_shutdown()
        try:
            result = await self._check_via_lsp(
                prepared_code,
                temp_filename=f"MOTOProofCheck_{uuid.uuid4().hex}.lean",
                timeout=timeout,
            )
            if not result.success and is_lean_memory_failure_output(result.error_output):
                return self._out_of_memory_result(result.error_output)
            if self._is_workspace_infrastructure_error(result.error_output):
                await self._mark_unhealthy(result.error_output)
                return None
            self._note_lsp_success()
            if result.success:
                try:
                    return await self._attach_success_evidence(
                        result,
                        original_source=lean_code,
                        checked_source=prepared_code,
                        checker_mode="lsp",
                        timeout=timeout,
                        verification_profile="full_proof",
                    )
                except Exception as exc:
                    logger.error("Lean LSP evidence capture failed after acceptance: %s", exc)
                    return Lean4Result(
                        success=False,
                        error_output=(
                            "LEAN 4 EVIDENCE ERROR: Lean accepted the source, but immutable "
                            "proof-time evidence could not be captured. The proof was not registered."
                        ),
                    )
            return result
        except asyncio.TimeoutError:
            if self._lsp_connection_broken():
                # The server or its reader died, so no verdict was coming.
                await self._mark_unhealthy("TimeoutError: the LSP server stopped answering")
                return None
            await self._restart_after_timeout(timeout)
            return Lean4Result(
                success=False,
                error_output=f"Lean 4 process timed out after {timeout} seconds.",
            )
        except _LspUnavailableError:
            return None
        except Exception as exc:
            await self._mark_unhealthy(f"{type(exc).__name__}: {exc}")
            return None
        finally:
            if self._lsp_healthy:
                self._schedule_idle_shutdown()

    @recorded_lean_check("check_tactic_script", tactic_script_argument)
    async def check_tactic_script(
        self,
        theorem_header: str,
        tactic_list: list[str],
        timeout: int = 600,
    ) -> Lean4Result:
        """Check a tactic script through the persistent Lean LSP when healthy, otherwise fall back.

        Mirrors the subprocess path by performing one deterministic auto-repair
        attempt when Lean reports ``no goals to be solved`` at a known tactic
        index.
        """
        if not system_config.lean4_enabled:
            return Lean4Result(success=False, error_output="Lean 4 is disabled in system configuration.")

        return await self._check_tactic_script_via_lsp_with_auto_repair(
            theorem_header=theorem_header,
            tactic_list=list(tactic_list or []),
            timeout=timeout,
            auto_repair_attempts_remaining=1,
        )

    async def _check_tactic_script_via_lsp_with_auto_repair(
        self,
        *,
        theorem_header: str,
        tactic_list: list[str],
        timeout: int,
        auto_repair_attempts_remaining: int,
    ) -> Lean4Result:
        result = await self._run_tactic_script_via_lsp_once(
            theorem_header=theorem_header,
            tactic_list=tactic_list,
            timeout=timeout,
        )

        if (
            not result.success
            and auto_repair_attempts_remaining > 0
            and result.failing_tactic_index >= 0
            and self._has_no_goals_diagnostic(result.error_output)
            and result.failing_tactic_index < len(tactic_list)
        ):
            trimmed = tactic_list[: result.failing_tactic_index]
            if trimmed and trimmed != tactic_list:
                logger.info(
                    "Lean 4 LSP reported 'no goals' at tactic index %s; "
                    "auto-trimming %s trailing tactic(s) and retrying once.",
                    result.failing_tactic_index,
                    len(tactic_list) - len(trimmed),
                )
                repaired = await self._check_tactic_script_via_lsp_with_auto_repair(
                    theorem_header=theorem_header,
                    tactic_list=trimmed,
                    timeout=timeout,
                    auto_repair_attempts_remaining=auto_repair_attempts_remaining - 1,
                )
                if repaired.success:
                    return repaired

        return result

    async def _run_tactic_script_via_lsp_once(
        self,
        *,
        theorem_header: str,
        tactic_list: list[str],
        timeout: int,
    ) -> Lean4Result:
        prepared_code, tactic_ranges = self._build_tactic_script(theorem_header, tactic_list)
        if not prepared_code:
            return Lean4Result(success=False, error_output="No tactic script could be constructed from the provided theorem header and tactics.")

        placeholder = _detect_forbidden_placeholder(prepared_code)
        if placeholder:
            return Lean4Result(
                success=False,
                error_output=_format_placeholder_rejection(placeholder, from_lean_diagnostic=False),
            )

        workspace_ready = await self.ensure_workspace()
        if not workspace_ready:
            return self._workspace_unavailable_result(tactic_script=True)

        if not self._lsp_usable() or self._should_overflow_to_subprocess():
            return await self._subprocess_fallback._run_tactic_script_once(
                theorem_header=theorem_header,
                tactic_list=tactic_list,
                timeout=timeout,
            )

        result: Optional[Lean4Result] = None
        if await self._acquire_server_or_overflow():
            try:
                if self._lsp_usable():
                    result = await self._lsp_tactic_script_locked(
                        theorem_header, tactic_list, prepared_code, tactic_ranges, timeout
                    )
            finally:
                self._release_server()
        if result is None:
            return await self._subprocess_fallback._run_tactic_script_once(
                theorem_header=theorem_header,
                tactic_list=tactic_list,
                timeout=timeout,
            )
        return result

    async def _lsp_tactic_script_locked(
        self,
        theorem_header: str,
        tactic_list: list[str],
        prepared_code: str,
        tactic_ranges: list[tuple[int, int, str]],
        timeout: int,
    ) -> Optional[Lean4Result]:
        """Run one tactic-script check on the LSP server; None means use subprocess instead."""
        self._cancel_idle_shutdown()
        try:
            result = await self._check_via_lsp(
                prepared_code,
                temp_filename=f"MOTOProofTacticCheck_{uuid.uuid4().hex}.lean",
                timeout=timeout,
                tactic_ranges=tactic_ranges,
            )
            if not result.success and is_lean_memory_failure_output(result.error_output):
                return self._out_of_memory_result(result.error_output, tactic_script=True)
            if self._is_workspace_infrastructure_error(result.error_output):
                await self._mark_unhealthy(result.error_output)
                return None
            self._note_lsp_success()
            if result.success:
                try:
                    return await self._attach_success_evidence(
                        result,
                        original_source=self._compose_tactic_source_for_evidence(
                            theorem_header, tactic_list
                        ),
                        checked_source=prepared_code,
                        checker_mode="lsp",
                        timeout=timeout,
                        verification_profile="tactic_script",
                    )
                except Exception as exc:
                    logger.error("Lean LSP tactic evidence capture failed after acceptance: %s", exc)
                    return Lean4Result(
                        success=False,
                        error_output=(
                            "LEAN 4 EVIDENCE ERROR: Lean accepted the tactic script, but "
                            "immutable proof-time evidence could not be captured."
                        ),
                        tactic_error_slice="Immutable proof-time evidence capture failed.",
                    )
            return result
        except asyncio.TimeoutError:
            if self._lsp_connection_broken():
                await self._mark_unhealthy("TimeoutError: the LSP server stopped answering")
                return None
            await self._restart_after_timeout(timeout)
            error_output = f"Lean 4 process timed out after {timeout} seconds."
            return Lean4Result(
                success=False,
                error_output=error_output,
                tactic_error_slice=error_output,
                failing_tactic_index=-1,
            )
        except _LspUnavailableError:
            return None
        except Exception as exc:
            await self._mark_unhealthy(f"{type(exc).__name__}: {exc}")
            return None
        finally:
            if self._lsp_healthy:
                self._schedule_idle_shutdown()


_LSP_OVERFLOW_RECHECK_SECONDS = 15.0
_LSP_RETRY_BACKOFF_MIN_SECONDS = 60.0
_LSP_RETRY_BACKOFF_MAX_SECONDS = 1800.0


class _LspUnavailableError(RuntimeError):
    """The LSP server could not start; its startup failure is already recorded."""


_lean4_client: Optional[Lean4Client] = None


def _build_client(lean_path: str, workspace_dir: str) -> Lean4Client:
    if system_config.lean4_lsp_enabled:
        return Lean4LspClient(
            lean_path=lean_path,
            workspace_dir=workspace_dir,
            idle_timeout=system_config.lean4_lsp_idle_timeout,
        )
    return Lean4Client(
        lean_path=lean_path,
        workspace_dir=workspace_dir,
    )


def initialize_lean4_client(lean_path: Optional[str] = None, workspace_dir: Optional[str] = None) -> Lean4Client:
    """Create or replace the singleton Lean 4 client."""
    global _lean4_client
    _lean4_client = _build_client(
        lean_path=lean_path or system_config.lean4_path,
        workspace_dir=workspace_dir or system_config.lean4_workspace_dir,
    )
    return _lean4_client


def get_lean4_client() -> Lean4Client:
    """Return the singleton Lean 4 client, creating it from config if needed."""
    global _lean4_client
    if _lean4_client is None:
        _lean4_client = _build_client(
            lean_path=system_config.lean4_path,
            workspace_dir=system_config.lean4_workspace_dir,
        )
    return _lean4_client


def start_lean4_workspace_bootstrap() -> asyncio.Task[bool]:
    """Lazily start the singleton workspace bootstrap without awaiting it."""
    return get_lean4_client().start_workspace_bootstrap()


def require_lean_workspace(client: Any = None) -> None:
    """Raise ``LeanWorkspaceRepairRequiredError`` when Lean is known to be unusable.

    ``client`` is the checker the caller will run Lean with (the singleton by
    default); a checker without workspace management needs no guard.
    """
    checker = get_lean4_client() if client is None else client
    require = getattr(checker, "require_workspace", None)
    if require is not None:
        require()


async def recover_lean_workspace(client: Any = None) -> None:
    """Like ``require_lean_workspace``, after one fresh attempt at a failed setup.

    Used once per proof round, rigor cycle, or final-solver attempt, so a brief
    failure (such as a network blip during setup) does not stop a long run.
    """
    checker = get_lean4_client() if client is None else client
    retry = getattr(checker, "retry_failed_workspace", None)
    if retry is not None:
        await retry()
    require_lean_workspace(checker)


def raise_for_lean_workspace_failure(result: Optional[Lean4Result]) -> None:
    """Turn a workspace-failure Lean result into the typed repair error."""
    if result is None or result.success or not is_lean_workspace_error_text(result.error_output):
        return
    raise get_lean4_client().workspace_repair_required_error(result.error_output)


async def close_lean4_client() -> None:
    """Close the singleton Lean 4 client if it owns a persistent server."""
    client = _lean4_client
    if client is not None:
        await client.close()


def clear_lean4_client() -> None:
    """Reset the singleton Lean 4 client."""
    global _lean4_client
    _lean4_client = None
