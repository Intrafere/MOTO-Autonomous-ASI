"""Map changed files to the product laws and tests that cover them.

``python -m tests.workflow_cross_field.impact [FILES...]`` (``npm run test:impact``).
With no files it uses the working tree's changes against ``HEAD`` (or ``--base REF``),
untracked files included. For every changed file it reports:

* the product laws whose coverage records touch it, how strong their production
  evidence is, and the exact selectors that back them;
* laws that touch it only through a blocked record (no executable evidence);
* the other test files that import it directly;
* changed code files that no law evidence and no test reaches.

A record touches a file when it names the file as a real component, when the file is
one of its evidence tests, or when one of its evidence tests imports the file directly.
Imports are read from source and are direct only, so a file reached through another
module is not followed. ``--run`` runs the pytest selectors and related test files.
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Sequence

from tests.workflow_harness.law_evidence import (
    PRODUCTION_ADAPTERS,
    REPO_ROOT,
    record_evidence_binding,
)

CODE_ROOTS = ("backend/", "frontend/src/", "scripts/")
CODE_SUFFIXES = (".py", ".js", ".jsx")
OVERLAY_ROOTS = (
    "tests/workflow_harness/",
    "tests/workflow_cross_field/",
    "tests/workflow_scenarios/",
    "tests/workflow_recombinatory/",
    "tests/conftest.py",
)
# Strongest first. "none" means only the executable model or a blocked record covers the law.
EVIDENCE_ORDER = ("checker", "direct", "selector_only", "none")
LINK_ORDER = ("real component", "evidence test", "imported by evidence test")


@dataclass(frozen=True)
class LawImpact:
    invariant_id: str
    evidence: str
    links: tuple[str, ...]
    pytest_selectors: tuple[str, ...]
    frontend_selectors: tuple[str, ...]
    blocked_reasons: tuple[str, ...]


@dataclass(frozen=True)
class ImpactReport:
    changed: tuple[str, ...]
    laws: tuple[LawImpact, ...]
    related_tests: dict[str, tuple[str, ...]]
    unreached: tuple[str, ...]
    overlay_changed: tuple[str, ...]

    @property
    def pytest_targets(self) -> tuple[str, ...]:
        """Related test files plus law selectors outside those files."""
        files = {test_file for tests in self.related_tests.values() for test_file in tests}
        selectors = {
            selector
            for law in self.laws
            for selector in law.pytest_selectors
            if selector.partition("::")[0] not in files
        }
        return tuple(sorted(files | selectors))


# --- source facts ---------------------------------------------------------------


def module_name(path: str) -> str | None:
    """Dotted module for a repository Python file, as tests import it."""
    if not path.endswith(".py"):
        return None
    parts = path[: -len(".py")].split("/")
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) or None


@lru_cache(maxsize=None)
def imported_modules(test_file: str) -> frozenset[str]:
    """Modules a test file imports by absolute name, anywhere in the file."""
    path = REPO_ROOT / test_file
    if not path.is_file():
        return frozenset()
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"), filename=test_file)):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module)
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
    return frozenset(modules)


@lru_cache(maxsize=None)
def python_test_files() -> tuple[str, ...]:
    return tuple(
        path.relative_to(REPO_ROOT).as_posix()
        for path in sorted((REPO_ROOT / "tests").rglob("test_*.py"))
    )


def frontend_sibling_tests(path: str) -> tuple[str, ...]:
    """``Name.test.js(x)`` next to a changed frontend source file."""
    if not path.startswith("frontend/src/") or ".test." in path:
        return ()
    stem = path.rsplit(".", 1)[0]
    return tuple(
        candidate
        for candidate in (f"{stem}.test.js", f"{stem}.test.jsx")
        if (REPO_ROOT / candidate).is_file()
    )


def registered_records() -> tuple[object, ...]:
    from tests.workflow_browser_smoke.coverage_records import BROWSER_SMOKE_COVERAGE
    from tests.workflow_real_adapters.coverage_records import REAL_ADAPTER_COVERAGE

    return (*REAL_ADAPTER_COVERAGE, *BROWSER_SMOKE_COVERAGE)


# --- analysis -------------------------------------------------------------------


def _record_links(
    record: object, changed: str, imports: Callable[[str], frozenset[str]]
) -> set[str]:
    links: set[str] = set()
    if changed in record.real_components:
        links.add("real component")
    evidence_files = {selector.partition("::")[0] for selector in record.test_selectors}
    if changed in evidence_files or (record.result == "passed" and changed == record.test_file):
        links.add("evidence test")
    module = module_name(changed)
    if module and record.runner == "pytest":
        if any(module in imports(test_file) for test_file in evidence_files):
            links.add("imported by evidence test")
    return links


def _law_evidence(records: Iterable[object], invariant_id: str) -> str:
    """The strongest production or browser binding any passed record gives this law."""
    found = {
        record_evidence_binding(record, invariant_id)
        for record in records
        if invariant_id in record.invariants
        and record.result == "passed"
        and record.adapter in PRODUCTION_ADAPTERS | {"browser_smoke"}
    }
    return next((level for level in EVIDENCE_ORDER if level in found), "none")


def analyze_impact(
    changed: Sequence[str],
    records: Sequence[object] | None = None,
    *,
    imports: Callable[[str], frozenset[str]] = imported_modules,
    test_files: Sequence[str] | None = None,
) -> ImpactReport:
    records = registered_records() if records is None else tuple(records)
    test_files = python_test_files() if test_files is None else tuple(test_files)
    changed = tuple(sorted({path.replace("\\", "/") for path in changed}))

    links_by_law: dict[str, dict[str, int]] = {}
    pytest_by_law: dict[str, set[str]] = {}
    frontend_by_law: dict[str, set[str]] = {}
    blocked_by_law: dict[str, set[str]] = {}
    files_with_law: set[str] = set()
    for record in records:
        for path in changed:
            links = _record_links(record, path, imports)
            if not links:
                continue
            files_with_law.add(path)
            strongest = min(LINK_ORDER.index(link) for link in links)
            for invariant_id in record.invariants:
                law_links = links_by_law.setdefault(invariant_id, {})
                law_links[path] = min(strongest, law_links.get(path, strongest))
                if record.result == "blocked":
                    reason = (record.diagnostics or {}).get("reason") or "blocked"
                    blocked_by_law.setdefault(invariant_id, set()).add(reason)
                elif record.runner == "pytest":
                    pytest_by_law.setdefault(invariant_id, set()).update(record.test_selectors)
                else:
                    frontend_by_law.setdefault(invariant_id, set()).update(record.test_selectors)

    laws = tuple(
        LawImpact(
            invariant_id=invariant_id,
            evidence=_law_evidence(records, invariant_id),
            links=tuple(
                f"{path} ({LINK_ORDER[rank]})"
                for path, rank in sorted(links_by_law[invariant_id].items())
            ),
            pytest_selectors=tuple(sorted(pytest_by_law.get(invariant_id, ()))),
            frontend_selectors=tuple(sorted(frontend_by_law.get(invariant_id, ()))),
            blocked_reasons=tuple(sorted(blocked_by_law.get(invariant_id, ()))),
        )
        for invariant_id in sorted(
            links_by_law, key=lambda item: (EVIDENCE_ORDER.index(_law_evidence(records, item)), item)
        )
    )

    related: dict[str, tuple[str, ...]] = {}
    for path in changed:
        module = module_name(path)
        tests = [
            test_file
            for test_file in test_files
            if test_file != path and module and module in imports(test_file)
        ]
        if path in test_files or (path.startswith("frontend/src/") and ".test." in path):
            tests.append(path)
        tests.extend(frontend_sibling_tests(path))
        if tests:
            related[path] = tuple(sorted(set(tests)))

    return ImpactReport(
        changed=changed,
        laws=laws,
        related_tests=related,
        unreached=tuple(
            path
            for path in changed
            if path not in files_with_law
            and path not in related
            and not path.startswith("tests/")
            and path.endswith(CODE_SUFFIXES)
            and (path.startswith(CODE_ROOTS) or "/" not in path)
        ),
        overlay_changed=tuple(path for path in changed if path.startswith(OVERLAY_ROOTS)),
    )


# --- command line ---------------------------------------------------------------


def changed_files(base: str | None) -> tuple[str, ...]:
    def git(*args: str) -> list[str]:
        output = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout
        return [line.strip() for line in output.splitlines() if line.strip()]

    return tuple(
        sorted(
            {
                *git("diff", "--name-only", base or "HEAD"),
                *git("ls-files", "--others", "--exclude-standard"),
            }
        )
    )


def _repo_relative(path: str) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        candidate = candidate.resolve().relative_to(REPO_ROOT)
    return candidate.as_posix()


def render_text(report: ImpactReport, *, list_limit: int | None) -> str:
    def clipped(items: Sequence[str]) -> list[str]:
        if list_limit is None or len(items) <= list_limit:
            return list(items)
        return [*items[:list_limit], f"... {len(items) - list_limit} more (use --all)"]

    lines = [f"Changed files: {len(report.changed)}"]
    lines += [f"  {path}" for path in clipped(report.changed)]

    covered = [law for law in report.laws if law.evidence != "none"]
    uncovered = [law for law in report.laws if law.evidence == "none"]
    lines += ["", f"Product laws with executable evidence touching these files: {len(covered)}"]
    for law in covered:
        lines.append(f"  {law.invariant_id}  [{law.evidence}]")
        lines += [f"      via {link}" for link in clipped(law.links)]
        lines += [f"      run {selector}" for selector in clipped(law.pytest_selectors)]
        lines += [f"      frontend {selector}" for selector in clipped(law.frontend_selectors)]
        lines += [f"      also blocked: {reason}" for reason in law.blocked_reasons]
    lines += ["", f"Product laws touching these files with no executable evidence: {len(uncovered)}"]
    for law in uncovered:
        lines.append(f"  {law.invariant_id}  [model only]")
        lines += [f"      via {link}" for link in clipped(law.links)]
        lines += [f"      blocked: {reason}" for reason in law.blocked_reasons]

    lines += ["", f"Changed files with tests that import them directly: {len(report.related_tests)}"]
    for path, tests in report.related_tests.items():
        lines.append(f"  {path}  ({len(tests)} test files)")
        lines += [f"      {test_file}" for test_file in clipped(tests)]
    lines += ["", f"Changed code files that no law evidence or test reaches directly: {len(report.unreached)}"]
    lines += [f"  {path}" for path in clipped(report.unreached)]
    if report.overlay_changed:
        lines += ["", "The testing overlay itself changed: also run `npm run test:workflows`."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("files", nargs="*", help="Changed files (default: git changes).")
    parser.add_argument("--base", help="Compare the working tree against this git ref instead of HEAD.")
    parser.add_argument("--json", action="store_true", help="Print the report as JSON.")
    parser.add_argument("--all", action="store_true", help="Do not shorten long lists.")
    parser.add_argument("--run", action="store_true", help="Run the pytest selectors and related test files.")
    args = parser.parse_args(argv)

    changed = [_repo_relative(path) for path in args.files] or changed_files(args.base)
    report = analyze_impact(changed)
    if args.json:
        print(json.dumps({**asdict(report), "pytest_targets": report.pytest_targets}, indent=2, sort_keys=True))
    else:
        print(render_text(report, list_limit=None if args.all else 12))
    if not args.run:
        return 0
    targets = [target for target in report.pytest_targets if target.partition("::")[0].endswith(".py")]
    if not targets:
        print("\nNo pytest targets to run.")
        return 0
    sys.stdout.flush()
    with tempfile.TemporaryDirectory(prefix="moto-impact-") as temp:
        # An arguments file keeps a long target list under the command-line limit.
        arguments = Path(temp) / "pytest-targets.txt"
        arguments.write_text("\n".join(targets) + "\n", encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-m", "pytest", f"@{arguments}", "-q", "-p", "no:cacheprovider"],
            cwd=REPO_ROOT,
            check=False,
        ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
