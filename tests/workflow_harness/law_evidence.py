"""Binds product-law coverage claims to the tests that carry them and to real runs.

Test-only and standard-library-only (the pytest hooks live in
``evidence_ledger_plugin``).

A coverage record may claim that a pytest selector proves a product law. That
claim is bound in two ways:

* Statically: the test function carries ``@pytest.mark.asserts_law("law.id")``.
  ``checker=True`` says the test passes a production observation through the
  catalog checker for those laws; without it the test asserts the law directly
  on production behaviour. Records and markers must agree in both directions.
* Per run: the plugin records each test's outcome and each catalog checker call
  made with a production observation. A claimed selector that ran must have
  passed cleanly (not skipped, xfailed, or xpassed), and a ``checker=True`` law
  must really have reached its checker.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
MARKER_NAME = "asserts_law"
LEDGER_SCHEMA_VERSION = 1
PRODUCTION_OBSERVATION = "production_observation"
PRODUCTION_ADAPTERS = frozenset({"focused_production", "real_route", "real_coordinator"})
# Worst first: the outcome of a parametrized selector is its worst instance.
_OUTCOME_SEVERITY = ("error", "failed", "xpassed", "xfailed", "skipped", "passed")


@dataclass(frozen=True)
class LawBinding:
    invariant_id: str
    checker: bool = False

    @property
    def kind(self) -> str:
        return "checker" if self.checker else "direct"


@dataclass(frozen=True)
class EvidenceClaim:
    """One passed pytest production coverage record, reduced to what a run can verify."""

    scenario_id: str
    adapter: str
    selectors: tuple[str, ...]
    invariants: tuple[str, ...]


@dataclass
class SelectorRun:
    """What one run observed for a selector (all parametrized instances folded)."""

    selector: str
    outcomes: list[str] = field(default_factory=list)
    marker_bindings: tuple[LawBinding, ...] = ()
    checker_laws: frozenset[str] | None = None

    @property
    def outcome(self) -> str:
        for outcome in _OUTCOME_SEVERITY:
            if outcome in self.outcomes:
                return outcome
        return "not_run"

    def add_instance(
        self,
        outcome: str,
        marker_bindings: tuple[LawBinding, ...],
        checker_laws: Iterable[str],
    ) -> None:
        self.outcomes.append(outcome)
        self.marker_bindings = marker_bindings
        observed = frozenset(checker_laws)
        # Every instance must reach the checker for the law to count.
        self.checker_laws = observed if self.checker_laws is None else self.checker_laws & observed


# --- marker parsing -------------------------------------------------------------


def bindings_from_call(
    args: Sequence[object], kwargs: Mapping[str, object], *, where: str
) -> tuple[LawBinding, ...]:
    if not args or any(not isinstance(arg, str) or not arg for arg in args):
        raise AssertionError(f"{where}: {MARKER_NAME} needs one or more product-law IDs.")
    unknown = sorted(set(kwargs) - {"checker"})
    if unknown:
        raise AssertionError(f"{where}: {MARKER_NAME} does not accept {unknown}.")
    checker = kwargs.get("checker", False)
    if not isinstance(checker, bool):
        raise AssertionError(f"{where}: {MARKER_NAME} checker must be True or False.")
    return tuple(LawBinding(str(arg), checker) for arg in args)


def merge_bindings(bindings: Iterable[LawBinding], *, where: str) -> tuple[LawBinding, ...]:
    merged: dict[str, LawBinding] = {}
    for binding in bindings:
        if binding.invariant_id in merged:
            raise AssertionError(f"{where}: {binding.invariant_id!r} is bound more than once.")
        merged[binding.invariant_id] = binding
    return tuple(sorted(merged.values(), key=lambda item: item.invariant_id))


def selector_for_nodeid(nodeid: str) -> str:
    """Drop the parametrization suffix so a node matches its coverage selector."""
    return nodeid.split("[", 1)[0]


# --- static bindings (read from test source, no test execution) ------------------


def _literal(node: ast.expr, *, where: str) -> object:
    if not isinstance(node, ast.Constant):
        raise AssertionError(f"{where}: {MARKER_NAME} arguments must be literals.")
    return node.value


def _decorator_bindings(node: ast.FunctionDef | ast.AsyncFunctionDef, *, where: str) -> tuple[LawBinding, ...]:
    bindings: list[LawBinding] = []
    for decorator in node.decorator_list:
        if not (
            isinstance(decorator, ast.Call)
            and isinstance(decorator.func, ast.Attribute)
            and decorator.func.attr == MARKER_NAME
        ):
            continue
        if any(keyword.arg is None for keyword in decorator.keywords):
            raise AssertionError(f"{where}: {MARKER_NAME} arguments must be literals.")
        bindings.extend(
            bindings_from_call(
                [_literal(arg, where=where) for arg in decorator.args],
                {keyword.arg: _literal(keyword.value, where=where) for keyword in decorator.keywords},
                where=where,
            )
        )
    return merge_bindings(bindings, where=where)


@lru_cache(maxsize=None)
def _file_bindings(test_file: str) -> Mapping[str, tuple[LawBinding, ...]]:
    module = ast.parse((REPO_ROOT / test_file).read_text(encoding="utf-8-sig"), filename=test_file)
    found: dict[str, tuple[LawBinding, ...]] = {}

    def visit(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                visit(node.body, f"{prefix}{node.name}::")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}{node.name}"
                bindings = _decorator_bindings(node, where=f"{test_file}::{name}")
                if bindings:
                    found[name] = bindings

    visit(module.body, "")
    return found


def static_law_bindings(selector: str) -> tuple[LawBinding, ...]:
    """Law markers written on the selected test function, read from source."""
    test_file, _, name = selector.partition("::")
    return _file_bindings(test_file).get(name, ())


def marked_selectors() -> dict[str, tuple[LawBinding, ...]]:
    """Every test in ``tests/`` that carries a law marker."""
    marked: dict[str, tuple[LawBinding, ...]] = {}
    for path in sorted((REPO_ROOT / "tests").rglob("*.py")):
        if MARKER_NAME not in path.read_text(encoding="utf-8-sig", errors="replace"):
            continue
        test_file = path.relative_to(REPO_ROOT).as_posix()
        for name, bindings in _file_bindings(test_file).items():
            marked[f"{test_file}::{name}"] = bindings
    return marked


# --- claims ---------------------------------------------------------------------


def pytest_claims(records: Iterable[object]) -> tuple[EvidenceClaim, ...]:
    return tuple(
        EvidenceClaim(
            scenario_id=record.scenario_id,
            adapter=record.adapter,
            selectors=tuple(record.test_selectors),
            invariants=tuple(record.invariants),
        )
        for record in records
        if record.result == "passed"
        and record.runner == "pytest"
        and record.adapter in PRODUCTION_ADAPTERS
    )


def registered_claims() -> tuple[EvidenceClaim, ...]:
    from tests.workflow_real_adapters.coverage_records import REAL_ADAPTER_COVERAGE

    return pytest_claims(REAL_ADAPTER_COVERAGE)


def binding_problems(
    claims: Iterable[EvidenceClaim],
    marked: Mapping[str, tuple[LawBinding, ...]] | None = None,
) -> list[str]:
    """Static disagreements between coverage records and the markers on tests."""
    from tests.workflow_harness.invariant_catalog import INVARIANTS_BY_ID

    problems: list[str] = []
    claimed_pairs: set[tuple[str, str]] = set()
    for claim in claims:
        bound: set[str] = set()
        for selector in claim.selectors:
            try:
                marked_laws = {binding.invariant_id for binding in static_law_bindings(selector)}
            except FileNotFoundError:
                problems.append(f"{claim.scenario_id}: test file of {selector} does not exist.")
                continue
            # A selector may support the scenario without asserting one of its laws;
            # it then carries no marker for them and only has to pass.
            laws = marked_laws & set(claim.invariants)
            bound |= laws
            claimed_pairs |= {(selector, law) for law in laws}
        for law in sorted(set(claim.invariants) - bound):
            problems.append(f"{claim.scenario_id}: no selected test is marked as asserting {law!r}.")
    for selector, bindings in sorted((marked_selectors() if marked is None else marked).items()):
        for binding in bindings:
            if binding.invariant_id not in INVARIANTS_BY_ID:
                problems.append(f"{selector}: unknown product law {binding.invariant_id!r}.")
            elif (selector, binding.invariant_id) not in claimed_pairs:
                problems.append(
                    f"{selector}: marked as asserting {binding.invariant_id!r}, but no passed "
                    "pytest coverage record claims that."
                )
    return problems


def record_evidence_binding(record: object, invariant_id: str) -> str | None:
    """How a passed record's claim on one law is bound: checker, direct, model, or selector_only."""
    if record.result != "passed":
        return None
    if record.adapter == "model":
        return "model"
    if record.runner != "pytest":
        # Vitest and Playwright claims are checked for selector existence only.
        return "selector_only"
    bindings = [
        binding
        for selector in record.test_selectors
        for binding in static_law_bindings(selector)
        if binding.invariant_id == invariant_id
    ]
    if not bindings:
        raise AssertionError(
            f"{record.scenario_id}: no selected test is marked as asserting {invariant_id!r}."
        )
    return "checker" if any(binding.checker for binding in bindings) else "direct"


def binding_selectors(record: object, invariant_id: str) -> tuple[str, ...]:
    """The record's pytest selectors that carry a marker for this law."""
    if record.result != "passed" or record.runner != "pytest" or record.adapter == "model":
        return ()
    return tuple(
        selector
        for selector in record.test_selectors
        if any(binding.invariant_id == invariant_id for binding in static_law_bindings(selector))
    )


# --- run-time recording ---------------------------------------------------------

_active_checker_laws: set[str] | None = None


def begin_test() -> None:
    global _active_checker_laws
    _active_checker_laws = set()


def end_test() -> frozenset[str]:
    global _active_checker_laws
    observed = frozenset(_active_checker_laws or ())
    _active_checker_laws = None
    return observed


def record_checker_assertion(invariant_id: str, state: object) -> None:
    """Called by the catalog after a checker passed; counts only production observations."""
    if (
        _active_checker_laws is not None
        and getattr(state, "evidence_source", None) == PRODUCTION_OBSERVATION
    ):
        _active_checker_laws.add(invariant_id)


def fold_phase_outcomes(phases: Iterable[tuple[str, str, bool]]) -> str:
    """Reduce one node's (when, outcome, wasxfail) reports to a single outcome."""
    phases = tuple(phases)
    for when, outcome, _ in phases:
        if outcome == "failed":
            return "failed" if when == "call" else "error"
    for _, outcome, wasxfail in phases:
        if wasxfail:
            return "xfailed" if outcome == "skipped" else "xpassed"
    if any(outcome == "skipped" for _, outcome, _ in phases):
        return "skipped"
    if any(when == "call" and outcome == "passed" for when, outcome, _ in phases):
        return "passed"
    return "not_run"


# --- run verification -----------------------------------------------------------


def verify_run(
    runs: Mapping[str, SelectorRun],
    claims: Iterable[EvidenceClaim],
    *,
    strict: bool,
) -> list[str]:
    """Return every way this run fails to back the claims made about it."""
    claims = tuple(claims)
    violations: list[str] = []
    scenarios_by_selector: dict[str, list[str]] = {}
    for claim in claims:
        for selector in claim.selectors:
            scenarios_by_selector.setdefault(selector, []).append(claim.scenario_id)

    for selector in sorted(scenarios_by_selector):
        scenarios = ", ".join(sorted(scenarios_by_selector[selector]))
        run = runs.get(selector)
        if run is None or run.outcome == "not_run":
            if strict:
                violations.append(f"{selector} did not run, but backs: {scenarios}.")
            continue
        if run.outcome != "passed":
            violations.append(
                f"{selector} finished as {run.outcome}; a product-law claim needs a clean pass "
                f"(backs: {scenarios})."
            )
        if run.marker_bindings != static_law_bindings(selector):
            violations.append(
                f"{selector}: run-time {MARKER_NAME} markers differ from the function's own "
                "decorators; write law markers as literal decorators on the test function."
            )

    for claim in claims:
        ran = any(runs[selector].outcome != "not_run" for selector in claim.selectors if selector in runs)
        if not (ran or strict):
            continue
        marked = {
            binding.invariant_id
            for selector in claim.selectors
            if (REPO_ROOT / selector.partition("::")[0]).is_file()
            for binding in static_law_bindings(selector)
        }
        for law in sorted(set(claim.invariants) - marked):
            violations.append(
                f"{claim.scenario_id}: no selected test is marked as asserting {law!r}."
            )

    for selector in sorted(runs):
        run = runs[selector]
        if run.outcome != "passed":
            continue
        for binding in run.marker_bindings:
            if binding.checker and binding.invariant_id not in (run.checker_laws or ()):
                violations.append(
                    f"{selector}: marked checker=True for {binding.invariant_id!r} but never "
                    "passed a production observation through that catalog checker."
                )
    return violations


def ledger_payload(
    runs: Mapping[str, SelectorRun],
    claims: Iterable[EvidenceClaim],
    violations: Sequence[str],
    *,
    strict: bool,
) -> dict[str, object]:
    """The run's evidence, restricted to selectors that claim or checked a law."""
    claims = tuple(claims)
    scenarios_by_selector: dict[str, set[str]] = {}
    for claim in claims:
        for selector in claim.selectors:
            scenarios_by_selector.setdefault(selector, set()).add(claim.scenario_id)

    selectors: list[dict[str, object]] = []
    checker_laws: set[str] = set()
    direct_laws: set[str] = set()
    for selector in sorted(set(runs) | set(scenarios_by_selector)):
        run = runs.get(selector) or SelectorRun(selector)
        observed = run.checker_laws or frozenset()
        marked = {binding.invariant_id for binding in run.marker_bindings}
        if not (run.marker_bindings or observed or selector in scenarios_by_selector):
            continue
        if run.outcome == "passed":
            for binding in run.marker_bindings:
                (checker_laws if binding.checker else direct_laws).add(binding.invariant_id)
        selectors.append(
            {
                "selector": selector,
                "outcome": run.outcome,
                "instances": len(run.outcomes),
                "scenarios": sorted(scenarios_by_selector.get(selector, ())),
                "laws": [
                    {
                        "invariant_id": binding.invariant_id,
                        "binding": binding.kind,
                        "checker_observed": binding.invariant_id in observed,
                    }
                    for binding in run.marker_bindings
                ],
                "unmarked_checker_laws": sorted(observed - marked),
            }
        )
    claimed = sorted(scenarios_by_selector)
    return {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "artifact_type": "evidence_ledger",
        "strict": strict,
        "summary": {
            "claimed_selectors": len(claimed),
            "claimed_selectors_run": sum(
                1 for selector in claimed if selector in runs and runs[selector].outcome != "not_run"
            ),
            "claimed_selectors_clean_pass": sum(
                1 for selector in claimed if selector in runs and runs[selector].outcome == "passed"
            ),
            "laws_with_checker_evidence": sorted(checker_laws),
            "laws_with_direct_evidence_only": sorted(direct_laws - checker_laws),
            "violations": len(violations),
        },
        "selectors": selectors,
        "violations": list(violations),
    }
