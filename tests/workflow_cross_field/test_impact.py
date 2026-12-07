from __future__ import annotations

import json
from types import SimpleNamespace

from tests.workflow_cross_field.impact import (
    analyze_impact,
    main,
    module_name,
    render_text,
)

CHECKER_SELECTOR = (
    "tests/workflow_real_adapters/test_route_conflicts.py::"
    "test_real_route_start_conflicts_preserve_single_workflow_invariant"
)
LAW = "runtime.single_active_workflow"
BLOCKED_LAW = "runtime.parent_action_fences_child_outputs"


def _record(**overrides):
    values = {
        "scenario_id": "scenario",
        "invariants": (LAW,),
        "adapter": "real_route",
        "result": "passed",
        "runner": "pytest",
        "test_file": CHECKER_SELECTOR.partition("::")[0],
        "test_selectors": (CHECKER_SELECTOR,),
        "real_components": ("backend/shared/workflow_start_guard.py",),
        "diagnostics": None,
    }
    return SimpleNamespace(**{**values, **overrides})


BLOCKED = _record(
    scenario_id="blocked",
    invariants=(BLOCKED_LAW,),
    adapter="real_coordinator",
    result="blocked",
    runner=None,
    test_selectors=(),
    real_components=("backend/shared/workflow_start_guard.py",),
    diagnostics={"reason": "no bounded seam"},
)


def _imports(mapping):
    return lambda test_file: frozenset(mapping.get(test_file, ()))


def test_module_name_follows_test_imports():
    assert module_name("backend/shared/cli_control.py") == "backend.shared.cli_control"
    assert module_name("backend/shared/__init__.py") == "backend.shared"
    assert module_name("moto_cli.py") == "moto_cli"
    assert module_name("frontend/src/App.jsx") is None


def test_declared_component_maps_to_law_evidence_and_blocked_law():
    report = analyze_impact(
        ["backend\\shared\\workflow_start_guard.py"],
        (_record(), BLOCKED),
        imports=_imports({}),
        test_files=(),
    )

    covered, uncovered = report.laws
    assert (covered.invariant_id, covered.evidence) == (LAW, "checker")
    assert covered.links == ("backend/shared/workflow_start_guard.py (real component)",)
    assert covered.pytest_selectors == (CHECKER_SELECTOR,)
    assert (uncovered.invariant_id, uncovered.evidence) == (BLOCKED_LAW, "none")
    assert uncovered.blocked_reasons == ("no bounded seam",)
    assert uncovered.pytest_selectors == ()
    assert report.unreached == ()


def test_file_imported_by_an_evidence_test_reaches_its_laws_once_per_file():
    test_file = CHECKER_SELECTOR.partition("::")[0]
    report = analyze_impact(
        ["backend/api/routes/autonomous.py"],
        (_record(real_components=()), _record(scenario_id="other", real_components=("backend/api/routes/autonomous.py",))),
        imports=_imports({test_file: {"backend.api.routes.autonomous"}}),
        test_files=(test_file, "tests/unit/test_other.py"),
    )

    assert report.laws[0].links == ("backend/api/routes/autonomous.py (real component)",)
    assert report.related_tests == {"backend/api/routes/autonomous.py": (test_file,)}
    assert report.pytest_targets == (test_file,)


def test_changed_evidence_test_and_overlay_file_are_reported():
    test_file = CHECKER_SELECTOR.partition("::")[0]
    report = analyze_impact(
        [test_file, "tests/workflow_harness/model.py"],
        (_record(),),
        imports=_imports({}),
        test_files=(test_file,),
    )

    assert report.laws[0].links == (f"{test_file} (evidence test)",)
    assert report.overlay_changed == ("tests/workflow_harness/model.py",)
    assert "npm run test:workflows" in render_text(report, list_limit=3)


def test_code_that_nothing_reaches_is_listed_and_non_code_is_not():
    report = analyze_impact(
        [
            "backend/shared/never_tested.py",
            "README.md",
            "tests/unit/helper.py",
            "frontend/src/components/Some.test.jsx",
        ],
        (_record(),),
        imports=_imports({}),
        test_files=(),
    )

    assert report.laws == ()
    assert report.unreached == ("backend/shared/never_tested.py",)
    assert report.related_tests == {
        "frontend/src/components/Some.test.jsx": ("frontend/src/components/Some.test.jsx",)
    }


def test_real_registry_maps_cli_control_to_checker_backed_laws(capsys):
    assert main(["backend/shared/cli_control.py", "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    laws = {law["invariant_id"]: law for law in payload["laws"]}
    assert laws["cli_control.template_replays_into_valid_start"]["evidence"] == "checker"
    assert "tests/workflow_real_adapters/test_cli_control_routes.py" in payload["pytest_targets"]
    assert "tests/unit/test_moto_cli.py" in payload["related_tests"]["backend/shared/cli_control.py"]
