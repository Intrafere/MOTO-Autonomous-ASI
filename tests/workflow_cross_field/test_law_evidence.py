from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.workflow_harness.law_evidence import (
    REPO_ROOT,
    EvidenceClaim,
    LawBinding,
    SelectorRun,
    binding_problems,
    bindings_from_call,
    fold_phase_outcomes,
    ledger_payload,
    merge_bindings,
    record_evidence_binding,
    registered_claims,
    selector_for_nodeid,
    static_law_bindings,
    verify_run,
)

CHECKER_SELECTOR = (
    "tests/workflow_real_adapters/test_route_conflicts.py::"
    "test_real_route_start_conflicts_preserve_single_workflow_invariant"
)
CHECKER_LAW = "runtime.single_active_workflow"
UNMARKED_SELECTOR = "tests/workflow_cross_field/test_law_evidence.py::test_fold_phase_outcomes"
CLAIM = EvidenceClaim("scenario", "real_route", (CHECKER_SELECTOR,), (CHECKER_LAW,))


def _run(outcome: str, *, checker_laws=(CHECKER_LAW,), bindings=None) -> dict[str, SelectorRun]:
    run = SelectorRun(CHECKER_SELECTOR)
    run.add_instance(
        outcome,
        static_law_bindings(CHECKER_SELECTOR) if bindings is None else bindings,
        checker_laws,
    )
    return {CHECKER_SELECTOR: run}


def test_registered_records_and_law_markers_agree():
    assert binding_problems(registered_claims()) == []


def test_claimed_law_without_a_marked_test_is_reported():
    claim = EvidenceClaim("scenario", "real_route", (UNMARKED_SELECTOR,), (CHECKER_LAW,))

    assert binding_problems((claim,), marked={}) == [
        f"scenario: no selected test is marked as asserting {CHECKER_LAW!r}."
    ]


def test_marker_without_a_record_or_with_an_unknown_law_is_reported():
    problems = binding_problems(
        (),
        marked={"tests/x.py::test_a": (LawBinding(CHECKER_LAW), LawBinding("no.such_law"))},
    )

    assert len(problems) == 2
    assert "no passed pytest coverage record claims that" in problems[0]
    assert "unknown product law 'no.such_law'" in problems[1]


def test_marker_arguments_are_validated():
    assert bindings_from_call(("a.b", "c.d"), {"checker": True}, where="t") == (
        LawBinding("a.b", True),
        LawBinding("c.d", True),
    )
    for args, kwargs in (((), {}), ((1,), {}), (("a.b",), {"checker": "yes"}), (("a.b",), {"via": 1})):
        with pytest.raises(AssertionError):
            bindings_from_call(args, kwargs, where="t")
    with pytest.raises(AssertionError, match="more than once"):
        merge_bindings((LawBinding("a.b"), LawBinding("a.b", True)), where="t")


def test_fold_phase_outcomes():
    passed = [("setup", "passed", False), ("call", "passed", False), ("teardown", "passed", False)]

    assert fold_phase_outcomes(passed) == "passed"
    assert fold_phase_outcomes([("setup", "skipped", False)]) == "skipped"
    assert fold_phase_outcomes([("setup", "passed", False), ("call", "skipped", True)]) == "xfailed"
    assert fold_phase_outcomes([("setup", "passed", False), ("call", "passed", True)]) == "xpassed"
    assert fold_phase_outcomes([("setup", "passed", False), ("call", "failed", False)]) == "failed"
    assert fold_phase_outcomes([("setup", "failed", False)]) == "error"
    assert fold_phase_outcomes(passed[:2] + [("teardown", "failed", False)]) == "error"
    assert fold_phase_outcomes([]) == "not_run"
    assert selector_for_nodeid("tests/x.py::test_a[one[1]]") == "tests/x.py::test_a"


def test_clean_pass_that_reached_its_checker_backs_the_claim():
    assert verify_run(_run("passed"), (CLAIM,), strict=True) == []


@pytest.mark.parametrize("outcome", ["skipped", "xfailed", "xpassed", "failed", "error"])
def test_claimed_selector_must_pass_cleanly(outcome):
    violations = verify_run(_run(outcome), (CLAIM,), strict=False)

    assert len(violations) == 1
    assert f"finished as {outcome}" in violations[0]


def test_parametrized_selector_takes_its_worst_instance():
    runs = _run("passed")
    runs[CHECKER_SELECTOR].add_instance("skipped", static_law_bindings(CHECKER_SELECTOR), (CHECKER_LAW,))

    assert "finished as skipped" in verify_run(runs, (CLAIM,), strict=False)[0]


def test_selector_that_did_not_run_fails_only_in_strict_mode():
    assert verify_run({}, (CLAIM,), strict=False) == []
    assert "did not run" in verify_run({}, (CLAIM,), strict=True)[0]


def test_checker_marker_requires_a_checker_call_in_every_instance():
    assert "never passed a production observation" in verify_run(
        _run("passed", checker_laws=()), (CLAIM,), strict=False
    )[0]
    runs = _run("passed")
    runs[CHECKER_SELECTOR].add_instance("passed", static_law_bindings(CHECKER_SELECTOR), ())

    assert "never passed a production observation" in verify_run(runs, (CLAIM,), strict=False)[0]


def test_run_time_markers_must_match_the_function_decorators():
    violations = verify_run(
        _run("passed", bindings=(LawBinding(CHECKER_LAW),)), (CLAIM,), strict=False
    )

    assert len(violations) == 1
    assert "differ from the function's own decorators" in violations[0]


def test_run_of_a_claimed_selector_whose_law_marker_is_gone_fails():
    claim = EvidenceClaim("scenario", "real_route", (UNMARKED_SELECTOR,), (CHECKER_LAW,))
    run = SelectorRun(UNMARKED_SELECTOR)
    run.add_instance("passed", (), ())

    assert verify_run({UNMARKED_SELECTOR: run}, (claim,), strict=False) == [
        f"scenario: no selected test is marked as asserting {CHECKER_LAW!r}."
    ]
    assert verify_run({}, (claim,), strict=False) == []


def test_ledger_reports_binding_kind_and_supporting_selectors():
    payload = ledger_payload(_run("passed"), (CLAIM,), (), strict=True)

    assert payload["summary"]["claimed_selectors_clean_pass"] == 1
    assert payload["summary"]["laws_with_checker_evidence"] == [CHECKER_LAW]
    assert payload["selectors"][0]["laws"] == [
        {"invariant_id": CHECKER_LAW, "binding": "checker", "checker_observed": True}
    ]


def test_record_binding_distinguishes_checker_direct_model_and_frontend():
    def record(**overrides):
        return SimpleNamespace(
            **{
                "scenario_id": "scenario",
                "result": "passed",
                "adapter": "real_route",
                "runner": "pytest",
                "test_selectors": (CHECKER_SELECTOR,),
                **overrides,
            }
        )

    assert record_evidence_binding(record(), CHECKER_LAW) == "checker"
    assert record_evidence_binding(record(adapter="model"), CHECKER_LAW) == "model"
    assert record_evidence_binding(record(runner="vitest"), CHECKER_LAW) == "selector_only"
    assert record_evidence_binding(record(result="blocked"), CHECKER_LAW) is None
    with pytest.raises(AssertionError, match="no selected test is marked"):
        record_evidence_binding(record(test_selectors=(UNMARKED_SELECTOR,)), CHECKER_LAW)


_CONFTEST = """
from tests.workflow_harness import evidence_ledger_plugin


def pytest_addoption(parser):
    evidence_ledger_plugin.add_options(parser)


def pytest_configure(config):
    evidence_ledger_plugin.register(config)
"""

_SAMPLE_TESTS = """
import pytest

from tests.workflow_harness.invariants import assert_single_active_workflow
from tests.workflow_harness.model import WorkflowModel
from tests.workflow_harness.real_adapters.observed_state import RealWorkflowObservation

LAW = "runtime.single_active_workflow"


@pytest.mark.asserts_law(LAW, checker=True)
def test_routes_a_production_observation(tmp_path):
    assert_single_active_workflow(RealWorkflowObservation(runtime_root=tmp_path))


@pytest.mark.asserts_law(LAW, checker=True)
def test_only_checks_the_model(tmp_path):
    assert_single_active_workflow(WorkflowModel(runtime_root=tmp_path))
"""


def test_plugin_records_checker_calls_and_fails_an_unbacked_checker_claim(tmp_path):
    (tmp_path / "conftest.py").write_text(_CONFTEST, encoding="utf-8")
    (tmp_path / "test_sample.py").write_text(_SAMPLE_TESTS, encoding="utf-8")
    ledger = tmp_path / "ledger.json"

    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--evidence-ledger", str(ledger)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert "2 passed" in completed.stdout
    assert "test_only_checks_the_model: marked checker=True" in completed.stdout
    by_selector = {
        entry["selector"]: entry
        for entry in json.loads(ledger.read_text(encoding="utf-8"))["selectors"]
        if entry["selector"].startswith("test_sample.py::")
    }
    assert by_selector["test_sample.py::test_routes_a_production_observation"]["laws"] == [
        {"invariant_id": "runtime.single_active_workflow", "binding": "checker", "checker_observed": True}
    ]
    assert not by_selector["test_sample.py::test_only_checks_the_model"]["laws"][0]["checker_observed"]
