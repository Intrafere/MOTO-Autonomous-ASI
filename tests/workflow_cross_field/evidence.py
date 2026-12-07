"""Run exactly the tests that coverage records name as product-law evidence.

``python -m tests.workflow_cross_field.evidence`` (``npm run test:evidence``) checks that
records and law markers agree, runs every claimed pytest selector in strict mode, writes
the run's evidence ledger, and prints what the run proved.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.workflow_harness.law_evidence import REPO_ROOT, binding_problems, registered_claims


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path(tempfile.gettempdir()) / "moto-evidence-ledger.json",
        help="Where to write the run's evidence ledger (JSON).",
    )
    args = parser.parse_args(argv)

    claims = registered_claims()
    problems = binding_problems(claims)
    if problems:
        print("Coverage records and law markers disagree:")
        for problem in problems:
            print(f"  {problem}")
        return 1

    ledger = args.ledger.resolve()
    ledger.unlink(missing_ok=True)
    selectors = sorted({selector for claim in claims for selector in claim.selectors})
    exit_code = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *selectors,
            "-q",
            "-p",
            "no:cacheprovider",
            "--evidence-strict",
            "--evidence-ledger",
            str(ledger),
        ],
        cwd=REPO_ROOT,
        check=False,
    ).returncode
    if ledger.is_file():
        summary = json.loads(ledger.read_text(encoding="utf-8"))["summary"]
        print(
            f"Evidence ledger: {ledger}\n"
            f"  claimed selectors: {summary['claimed_selectors']}, "
            f"clean passes: {summary['claimed_selectors_clean_pass']}, "
            f"violations: {summary['violations']}\n"
            f"  laws proven through the catalog checker: {len(summary['laws_with_checker_evidence'])}\n"
            f"  laws proven by direct assertion only: {len(summary['laws_with_direct_evidence_only'])}"
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
