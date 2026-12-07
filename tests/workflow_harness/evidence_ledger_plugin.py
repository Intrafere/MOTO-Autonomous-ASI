"""Pytest hooks for the run-bound evidence ledger (see ``law_evidence``).

Registered by ``tests/conftest.py``. Standard library and pytest only, so it also
loads in the dependency-free release-evidence run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from .law_evidence import (
    MARKER_NAME,
    LawBinding,
    SelectorRun,
    begin_test,
    bindings_from_call,
    end_test,
    fold_phase_outcomes,
    ledger_payload,
    merge_bindings,
    registered_claims,
    selector_for_nodeid,
    verify_run,
)

PLUGIN_NAME = "moto-evidence-ledger"


def add_options(parser: pytest.Parser) -> None:
    group = parser.getgroup("moto evidence ledger")
    group.addoption(
        "--evidence-ledger",
        metavar="PATH",
        default=None,
        help="Write this run's product-law evidence ledger (JSON) to PATH.",
    )
    group.addoption(
        "--evidence-strict",
        action="store_true",
        default=False,
        help="Also fail when a selector claimed by a coverage record was not part of this run.",
    )


def register(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        f"{MARKER_NAME}(*invariant_ids, checker=False): this test asserts the named product "
        "laws on production behaviour; checker=True means through the catalog checker.",
    )
    config.pluginmanager.register(EvidenceLedgerPlugin(config), PLUGIN_NAME)


class EvidenceLedgerPlugin:
    def __init__(self, config: pytest.Config) -> None:
        self._ledger_path = config.getoption("evidence_ledger")
        self._strict = bool(config.getoption("evidence_strict"))
        self._marker_bindings: dict[str, tuple[LawBinding, ...]] = {}
        self._checker_laws: dict[str, frozenset[str]] = {}
        self._phases: dict[str, list[tuple[str, str, bool]]] = {}
        self._problems: list[str] = []

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        for item in session.items:
            marks = list(item.iter_markers(MARKER_NAME))
            if not marks:
                continue
            try:
                self._marker_bindings[item.nodeid] = merge_bindings(
                    (
                        binding
                        for mark in marks
                        for binding in bindings_from_call(mark.args, mark.kwargs, where=item.nodeid)
                    ),
                    where=item.nodeid,
                )
            except AssertionError as exc:
                self._problems.append(str(exc))

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item: pytest.Item, nextitem: pytest.Item | None):
        begin_test()
        try:
            yield
        finally:
            self._checker_laws[item.nodeid] = end_test()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        self._phases.setdefault(report.nodeid, []).append(
            (report.when, report.outcome, hasattr(report, "wasxfail"))
        )

    def _selector_runs(self) -> dict[str, SelectorRun]:
        runs: dict[str, SelectorRun] = {}
        for nodeid, phases in self._phases.items():
            selector = selector_for_nodeid(nodeid)
            runs.setdefault(selector, SelectorRun(selector)).add_instance(
                fold_phase_outcomes(phases),
                self._marker_bindings.get(nodeid, ()),
                self._checker_laws.get(nodeid, ()),
            )
        return runs

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        if exitstatus not in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED):
            return  # interrupted, usage error, or nothing collected: no verdict
        runs = self._selector_runs()
        claims = registered_claims()
        violations = [*self._problems, *verify_run(runs, claims, strict=self._strict)]
        if self._ledger_path:
            path = Path(self._ledger_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = ledger_payload(runs, claims, violations, strict=self._strict)
            path.write_bytes((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())
        if not violations:
            return
        lines = [
            "Product-law coverage claims are not backed by this run "
            "(tests/workflow_harness/law_evidence.py):",
            *(f"  {violation}" for violation in violations),
        ]
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_sep("=", "product-law evidence", red=True)
            for line in lines:
                reporter.write_line(line)
        else:
            print("\n".join(lines), file=sys.stderr)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
