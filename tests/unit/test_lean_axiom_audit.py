"""Kernel-level axiom audit of Lean-accepted proofs."""
import asyncio
from types import SimpleNamespace

import pytest

from backend.shared import lean4_client, lean_proof_integrity
from backend.shared.lean4_client import (
    Lean4Client,
    LeanAxiomAudit,
    _build_axiom_audit_source,
    _parse_axiom_audit_output,
)
from backend.shared.lean_proof_integrity import (
    audit_lean_proof_axioms,
    classify_audited_axioms,
    validate_full_lean_proof_integrity,
)

MARKER = "MOTO_AXIOM_AUDIT_test"


def _report(*axioms: str) -> str:
    lines = [f"{MARKER} BEGIN", *(f"{MARKER} AXIOM {name}" for name in axioms), f"{MARKER} END"]
    return "\n".join(lines)


def test_audit_source_keeps_the_proof_and_appends_the_report_command() -> None:
    source = _build_axiom_audit_source("import Mathlib\n\ntheorem t : True := trivial\n", MARKER)

    assert source.startswith("import Lean\nimport Mathlib\n\ntheorem t : True := trivial\n")
    assert f'IO.println "{MARKER} BEGIN"' in source
    assert "collectAxioms" in source
    assert "__MARKER__" not in source


def test_audit_source_leaves_a_module_header_first() -> None:
    source = _build_axiom_audit_source("-- note\nmodule\nimport Mathlib\n", MARKER)

    assert source.startswith("-- note\nmodule\n")


def test_parse_reports_sorted_unique_axioms() -> None:
    audit = _parse_axiom_audit_output(
        0,
        "warning: unused variable\n" + _report("propext", "Classical.choice", "propext"),
        MARKER,
    )

    assert audit == LeanAxiomAudit(status="reported", axioms=("Classical.choice", "propext"))


def test_parse_reports_no_axioms_for_an_axiom_free_file() -> None:
    assert _parse_axiom_audit_output(0, _report(), MARKER) == LeanAxiomAudit(status="reported")


def test_parse_is_blocked_when_lean_finishes_without_the_report() -> None:
    assert _parse_axiom_audit_output(0, "", MARKER).status == "blocked"
    # A report under another marker is not this run's report.
    assert _parse_axiom_audit_output(0, _report().replace(MARKER, "OTHER"), MARKER).status == "blocked"
    assert _parse_axiom_audit_output(0, f"{MARKER} BEGIN", MARKER).status == "blocked"


@pytest.mark.parametrize(
    ("returncode", "output"),
    [
        (1, _report("propext")),
        (-1, "Lean 4 process timed out after 600 seconds."),
        (0, "Audit.lean:9:2: error: unknown identifier\n" + _report()),
    ],
)
def test_parse_is_unavailable_when_lean_did_not_complete(returncode: int, output: str) -> None:
    assert _parse_axiom_audit_output(returncode, output, MARKER).status == "unavailable"


def _ready_client(tmp_path) -> Lean4Client:
    client = Lean4Client(lean_path="", workspace_dir=str(tmp_path))
    client._workspace_ready = True
    client._workspace_bootstrap_state = "ready"
    return client


def test_client_audit_runs_the_audit_copy_once(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(lean4_client.system_config, "lean4_enabled", True)
    client = _ready_client(tmp_path)
    runs: list[str] = []

    async def fake_run(*, temp_filename: str, prepared_code: str, timeout: int):
        runs.append(prepared_code)
        marker = prepared_code.split('IO.println "', 1)[1].split(" BEGIN", 1)[0]
        return 0, f"{marker} BEGIN\n{marker} AXIOM myFake\n{marker} END", ""

    monkeypatch.setattr(client, "_run_lean_file_once", fake_run)

    audit = asyncio.run(client.audit_axioms("theorem t : 1 = 2 := myFake"))

    assert audit == LeanAxiomAudit(status="reported", axioms=("myFake",))
    assert len(runs) == 1
    assert "theorem t : 1 = 2 := myFake" in runs[0]


def test_client_reuses_a_definitive_audit_of_the_same_source(tmp_path, monkeypatch) -> None:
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
        return 0, f"{marker} BEGIN\n{marker} AXIOM propext\n{marker} END", ""

    monkeypatch.setattr(client, "_run_lean_file_once", fake_run)
    code = "theorem t : True := trivial"

    # An unavailable audit is not kept, so the next audit of the source runs Lean.
    assert asyncio.run(client.audit_axioms(code)).status == "unavailable"
    first = asyncio.run(client.audit_axioms(code))
    again = asyncio.run(client.audit_axioms(code))

    assert first == again == LeanAxiomAudit(status="reported", axioms=("propext",))
    assert len(runs) == 2


def test_client_audit_never_starts_workspace_setup(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(lean4_client.system_config, "lean4_enabled", True)
    client = Lean4Client(lean_path="", workspace_dir=str(tmp_path))

    async def must_not_run(**_kwargs):
        raise AssertionError("Lean must not run before the workspace is ready")

    monkeypatch.setattr(client, "_run_lean_file_once", must_not_run)
    monkeypatch.setattr(client, "ensure_workspace", must_not_run)

    assert asyncio.run(client.audit_axioms("theorem t : True := trivial")).status == "unavailable"


def test_client_audit_is_unavailable_when_lean_is_disabled(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(lean4_client.system_config, "lean4_enabled", False)

    assert asyncio.run(_ready_client(tmp_path).audit_axioms("theorem t : True := trivial")).status == "unavailable"


def test_standard_axioms_pass() -> None:
    assert classify_audited_axioms(("propext", "Classical.choice", "Quot.sound")).valid
    assert classify_audited_axioms(()).valid


def test_custom_axiom_is_rejected_by_name() -> None:
    result = classify_audited_axioms(("propext", "Foo.hidden_assumption"))

    assert not result.valid
    assert result.category == "forbidden_axiom_dependency"
    assert result.introduced_devices == ["axiom Foo.hidden_assumption"]
    assert "Foo.hidden_assumption" in result.reason


@pytest.mark.parametrize(
    "axiom",
    ["Lean.ofReduceBool", "Lean.trustCompiler", "Foo.nd._native.native_decide.ax_1_1"],
)
def test_native_decide_is_rejected(axiom: str) -> None:
    result = classify_audited_axioms(("propext", axiom))

    assert not result.valid
    assert "native_decide" in result.reason


def test_sorry_axiom_is_rejected() -> None:
    result = classify_audited_axioms(("sorryAx",))

    assert not result.valid
    assert "sorry" in result.reason


def test_axioms_declared_by_the_allowed_baseline_pass() -> None:
    template = "namespace P\naxiom given_fact : 1 = 1\nend P\n"

    assert classify_audited_axioms(("P.given_fact",), allowed_baseline=template).valid
    assert classify_audited_axioms(("given_fact",), allowed_baseline=template).valid
    assert not classify_audited_axioms(("P.other_fact",), allowed_baseline=template).valid


def _use_client(monkeypatch, client) -> None:
    monkeypatch.setattr(lean_proof_integrity, "get_lean4_client", lambda: client)


def _client_returning(audit) -> SimpleNamespace:
    async def audit_axioms(_code: str, timeout: int = 600):
        return audit

    return SimpleNamespace(audit_axioms=audit_axioms)


def test_unavailable_audit_keeps_the_lean_accepted_proof(monkeypatch) -> None:
    _use_client(monkeypatch, _client_returning(LeanAxiomAudit(status="unavailable", detail="timed out")))

    result = asyncio.run(audit_lean_proof_axioms(lean_code="theorem t : True := trivial"))

    assert result.valid
    assert result.category == "axiom_audit_unavailable"


def test_client_without_an_audit_keeps_the_lean_accepted_proof(monkeypatch) -> None:
    _use_client(monkeypatch, SimpleNamespace())

    assert asyncio.run(audit_lean_proof_axioms(lean_code="theorem t : True := trivial")).valid


def test_blocked_audit_rejects(monkeypatch) -> None:
    _use_client(monkeypatch, _client_returning(LeanAxiomAudit(status="blocked")))

    result = asyncio.run(audit_lean_proof_axioms(lean_code="theorem t : True := trivial\n#exit"))

    assert not result.valid
    assert result.category == "axiom_audit_blocked"


def test_full_integrity_rejects_a_forbidden_axiom_before_any_model_call(monkeypatch) -> None:
    _use_client(
        monkeypatch,
        _client_returning(LeanAxiomAudit(status="reported", axioms=("Imported.fake_axiom",))),
    )

    async def must_not_call(**_kwargs):
        raise AssertionError("statement alignment must not run for a rejected proof")

    monkeypatch.setattr(lean_proof_integrity, "validate_lean_statement_alignment", must_not_call)

    result = asyncio.run(
        validate_full_lean_proof_integrity(
            user_prompt="p",
            theorem_statement="1 = 2",
            formal_sketch="",
            lean_code="theorem t : 1 = 2 := Imported.fake_axiom",
            source_excerpt="",
            allowed_baseline="",
            validator_model="m",
            validator_context=1000,
            validator_max_tokens=100,
        )
    )

    assert not result.valid
    assert result.category == "forbidden_axiom_dependency"


def test_full_integrity_passes_standard_axioms_through(monkeypatch) -> None:
    _use_client(monkeypatch, _client_returning(LeanAxiomAudit(status="reported", axioms=("propext",))))

    result = asyncio.run(
        validate_full_lean_proof_integrity(
            user_prompt="p",
            theorem_statement="True",
            formal_sketch="",
            lean_code="theorem t : True := trivial",
            source_excerpt="",
            allowed_baseline="",
            require_statement_alignment=False,
        )
    )

    assert result.valid
    assert result.category == "ok"
