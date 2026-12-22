"""Lean check that tries to prove a verified theorem's hypotheses contradictory.

Lean itself never runs here: the probe source builder and output parser are
pure, and the client is driven with a faked subprocess runner.
"""
import asyncio

import pytest

from backend.shared import lean4_client
from backend.shared.lean4_client import (
    Lean4Client,
    LeanHypothesisProbe,
    _build_hypothesis_probe_source,
    _parse_hypothesis_probe_output,
)

MARKER = "MOTO_HYPOTHESIS_PROBE_test"


def _report(*results: str, end: bool = True) -> str:
    lines = [f"{MARKER} BEGIN", *(f"{MARKER} RESULT {r}" for r in results)]
    if end:
        lines.append(f"{MARKER} END")
    return "\n".join(lines)


# --- probe source -----------------------------------------------------------


def test_probe_source_prefixes_import_lean_and_substitutes_marker_and_target():
    source = _build_hypothesis_probe_source(
        "import Mathlib\n\ntheorem t (h : 1 = 2) : False := by omega\n", "t", MARKER
    )
    assert source.startswith("import Lean\nimport Mathlib\n\ntheorem t (h : 1 = 2)")
    assert f'IO.println "{MARKER} BEGIN"' in source
    assert f'IO.println "{MARKER} END"' in source
    assert 'let target := "t"' in source
    assert "__MARKER__" not in source
    assert "__TARGET__" not in source
    assert "forallTelescope" in source
    assert "addDecl" in source


def test_probe_source_prefers_the_exact_name_and_never_guesses_between_suffix_matches():
    # A vacuous helper `A.t` beside the real theorem `t` (or beside a second
    # `B.t`) must never decide the result: only an exact match, or a single
    # `.t` suffix match, is checked. Verified against real Lean during review.
    source = _build_hypothesis_probe_source("theorem t (h : 1 = 1) : True := trivial\n", "t", MARKER)
    assert "let exact := names.filter fun n => n.toString == target" in source
    assert 'n.toString.endsWith ("." ++ target)' in source
    assert (
        "let targets := if !exact.isEmpty then exact "
        "else if suffixed.size == 1 then suffixed else #[]"
    ) in source


@pytest.mark.parametrize("header", ["module", "prelude"])
def test_probe_source_leaves_a_module_or_prelude_header_first(header):
    source = _build_hypothesis_probe_source(f"-- note\n{header}\nimport Mathlib\n", "t", MARKER)
    assert source.startswith(f"-- note\n{header}\n")
    assert not source.startswith("import Lean")


def test_probe_source_keeps_the_accepted_code_unchanged():
    code = "theorem foo.bar (n : Nat) (h : n > 3) : n > 2 := by omega\n"
    source = _build_hypothesis_probe_source(code, "foo.bar", MARKER)
    assert code in source
    assert source.index(code) < source.index("#eval")


def test_probe_source_counts_assumptions_bundled_in_the_files_own_structures():
    # `theorem t (C : Ctx)` hides its assumptions in `Ctx`: that is not "no
    # hypotheses", which would discard a reviewer's contradiction finding.
    source = _build_hypothesis_probe_source("theorem t : True := trivial\n", "t", MARKER)
    assert "if props.isEmpty && !bundled then return none" in source
    assert "if !inFile s || !isStructure (← getEnv) s then return false" in source


def test_probe_source_reads_contradictions_only_under_the_theorems_own_hypotheses():
    # A `False` below a further assumption is a proof by contradiction.
    source = _build_hypothesis_probe_source("theorem t : True := trivial\n", "t", MARKER)
    guard = source.index("if e.hasLooseBVars then continue")
    assert guard < source.index("isConstOf ``False then\n              return some")


def test_probe_source_gives_every_attempt_its_own_step_limit():
    # One tactic running out of steps used to abort the check ("unavailable").
    source = _build_hypothesis_probe_source("theorem t : True := trivial\n", "t", MARKER)
    assert "set_option maxHeartbeats 0 in" in source
    assert "tryCatchRuntimeEx" in source
    assert "attempt 100000 do" in source
    assert "attempt 400000 (vacuous nm 32 memo)" in source


# --- output parsing ---------------------------------------------------------


def test_parse_contradictory_wins_over_other_results():
    probe = _parse_hypothesis_probe_output(
        0, _report("not_shown", "contradictory", "not_applicable"), MARKER
    )
    assert probe == LeanHypothesisProbe(status="contradictory")


def test_parse_not_shown_wins_over_not_applicable():
    assert _parse_hypothesis_probe_output(
        0, _report("not_applicable", "not_shown"), MARKER
    ).status == "not_shown"


def test_parse_not_applicable():
    assert _parse_hypothesis_probe_output(0, _report("not_applicable"), MARKER).status == (
        "not_applicable"
    )


def test_parse_theorem_not_found_is_unavailable():
    probe = _parse_hypothesis_probe_output(0, _report(), MARKER)
    assert probe.status == "unavailable"
    assert "not found" in probe.detail


def test_parse_unreadable_result_is_unavailable():
    assert _parse_hypothesis_probe_output(0, _report("garbled"), MARKER).status == "unavailable"


@pytest.mark.asserts_law("proof_novelty.collapsed_hypotheses_stored_not_novel")
@pytest.mark.parametrize(
    ("returncode", "output"),
    [
        (1, _report("contradictory")),
        (-1, "Lean 4 process timed out after 600 seconds."),
        (0, "Probe.lean:9:2: error: unknown identifier\n" + _report("contradictory")),
    ],
)
def test_parse_errors_are_unavailable(returncode, output):
    assert _parse_hypothesis_probe_output(returncode, output, MARKER).status == "unavailable"


def test_parse_missing_end_is_unavailable():
    assert _parse_hypothesis_probe_output(
        0, _report("contradictory", end=False), MARKER
    ).status == "unavailable"


def test_parse_ignores_another_runs_marker():
    other = _report("contradictory").replace(MARKER, "OTHER_MARKER")
    assert _parse_hypothesis_probe_output(0, other, MARKER).status == "unavailable"


# --- client guards ----------------------------------------------------------


def _ready_client(tmp_path) -> Lean4Client:
    client = Lean4Client(lean_path="", workspace_dir=str(tmp_path))
    client._workspace_ready = True
    client._workspace_bootstrap_state = "ready"
    return client


async def _must_not_run(**_kwargs):
    raise AssertionError("Lean must not run")


def test_probe_is_unavailable_when_lean_is_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(lean4_client.system_config, "lean4_enabled", False)
    client = _ready_client(tmp_path)
    monkeypatch.setattr(client, "_run_lean_file_once", _must_not_run)
    probe = asyncio.run(client.probe_hypothesis_vacuity("theorem t : True := trivial", "t"))
    assert probe.status == "unavailable"


@pytest.mark.parametrize("name", ["", "   ", "has space", 'quo"te', "back\\slash", None])
def test_probe_rejects_unusable_theorem_names(tmp_path, monkeypatch, name):
    monkeypatch.setattr(lean4_client.system_config, "lean4_enabled", True)
    client = _ready_client(tmp_path)
    monkeypatch.setattr(client, "_run_lean_file_once", _must_not_run)
    probe = asyncio.run(client.probe_hypothesis_vacuity("theorem t : True := trivial", name))
    assert probe == LeanHypothesisProbe(status="unavailable", detail="No usable theorem name.")


def test_probe_never_starts_workspace_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(lean4_client.system_config, "lean4_enabled", True)
    client = Lean4Client(lean_path="", workspace_dir=str(tmp_path))
    monkeypatch.setattr(client, "_run_lean_file_once", _must_not_run)
    monkeypatch.setattr(client, "ensure_workspace", _must_not_run)
    probe = asyncio.run(client.probe_hypothesis_vacuity("theorem t : True := trivial", "t"))
    assert probe.status == "unavailable"
    assert "not ready" in probe.detail


def test_probe_runs_once_and_reuses_a_definitive_result(tmp_path, monkeypatch):
    monkeypatch.setattr(lean4_client.system_config, "lean4_enabled", True)
    client = _ready_client(tmp_path)
    runs: list[str] = []
    outputs = iter([(1, "error: timeout", ""), None, None])

    async def fake_run(*, temp_filename: str, prepared_code: str, timeout: int):
        runs.append(prepared_code)
        result = next(outputs)
        if result is not None:
            return result
        marker = prepared_code.split('IO.println "', 1)[1].split(" BEGIN", 1)[0]
        return 0, f"{marker} BEGIN\n{marker} RESULT contradictory\n{marker} END", ""

    monkeypatch.setattr(client, "_run_lean_file_once", fake_run)
    code = "theorem t (h : 1 = 2) : 3 = 4 := by omega"

    # An unavailable probe is not cached, so the next probe runs Lean again.
    assert asyncio.run(client.probe_hypothesis_vacuity(code, "t")).status == "unavailable"
    first = asyncio.run(client.probe_hypothesis_vacuity(code, "t"))
    again = asyncio.run(client.probe_hypothesis_vacuity(code, "t"))

    assert first == again == LeanHypothesisProbe(status="contradictory")
    assert len(runs) == 2
    assert 'let target := "t"' in runs[1]
    assert code in runs[1]


def test_probe_cache_is_keyed_by_theorem_name(tmp_path, monkeypatch):
    monkeypatch.setattr(lean4_client.system_config, "lean4_enabled", True)
    client = _ready_client(tmp_path)
    runs: list[str] = []

    async def fake_run(*, temp_filename: str, prepared_code: str, timeout: int):
        runs.append(prepared_code)
        marker = prepared_code.split('IO.println "', 1)[1].split(" BEGIN", 1)[0]
        return 0, f"{marker} BEGIN\n{marker} RESULT not_shown\n{marker} END", ""

    monkeypatch.setattr(client, "_run_lean_file_once", fake_run)
    code = "theorem a : True := trivial\ntheorem b : True := trivial"
    asyncio.run(client.probe_hypothesis_vacuity(code, "a"))
    asyncio.run(client.probe_hypothesis_vacuity(code, "b"))
    assert len(runs) == 2
