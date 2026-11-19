#!/usr/bin/env python
"""
Executable E2E Test Runner for MLLab 4-Tier Test Suite.
Auto-detects the virtualenv Python interpreter and executes the full suite or specific tiers.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
VENV_PYTHON = WORKSPACE_ROOT / "venv" / "Scripts" / "python.exe"
SUITE_DIR = WORKSPACE_ROOT / "tests" / "e2e_suite"


def auto_detect_and_reexec():
    """Ensure the script runs with the repository virtualenv Python."""
    current_python = Path(sys.executable).resolve()
    target_python = VENV_PYTHON.resolve()

    if target_python.exists() and current_python != target_python:
        print(f"[Runner] Re-executing with virtual environment Python: {target_python}")
        args = [str(target_python)] + sys.argv
        sys.exit(subprocess.call(args))


def run_tier(tier_num: int, verbose: bool = True) -> tuple[int, int, float, list[str]]:
    """
    Run a specific test tier using pytest.
    Returns: (passed_count, failed_count, duration_seconds, failure_details)
    """
    tier_files = {
        1: "test_tier1_features.py",
        2: "test_tier2_boundaries.py",
        3: "test_tier3_pairwise.py",
        4: "test_tier4_scenarios.py",
        5: "test_tier5_adversarial.py",
    }
    target_file = SUITE_DIR / tier_files[tier_num]
    if not target_file.exists():
        print(f"[Error] Test file not found: {target_file}")
        return 0, 1, 0.0, [f"Missing file: {target_file}"]

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        str(target_file),
        "-v" if verbose else "-q",
        "--tb=short",
    ]

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=WORKSPACE_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    duration = time.perf_counter() - t0

    output = proc.stdout + "\n" + proc.stderr
    passed = 0
    failed = 0
    failures = []

    for line in output.splitlines():
        if " PASSED" in line:
            passed += 1
        elif " FAILED" in line:
            failed += 1
            failures.append(line.strip())

    # Fallback parsing from summary line if per-test lines were condensed
    if passed == 0 and failed == 0:
        import re
        pass_match = re.search(r"(\d+)\s+passed", output)
        fail_match = re.search(r"(\d+)\s+failed", output)
        if pass_match:
            passed = int(pass_match.group(1))
        if fail_match:
            failed = int(fail_match.group(1))

    if proc.returncode != 0 and failed == 0 and passed == 0:
        failed = 1
        failures.append(output[-500:])

    return passed, failed, duration, failures


def main():
    auto_detect_and_reexec()

    parser = argparse.ArgumentParser(description="MLLab 5-Tier E2E Test Suite Runner")
    parser.add_argument(
        "--tier",
        type=str,
        default="1,2,3,4,5",
        help="Comma-separated tier numbers to run (default: 1,2,3,4,5)",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default="",
        help="Optional path to output JSON test execution report",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        default=True,
        help="Enable verbose pytest output",
    )
    args = parser.parse_args()

    selected_tiers = [int(t.strip()) for t in args.tier.split(",") if t.strip().isdigit()]
    tier_names = {
        1: "Tier 1: Category-Partition Equivalence (Features F1–F12)",
        2: "Tier 2: Boundary Value Analysis & Edge Cases (Features F1–F12)",
        3: "Tier 3: Pairwise Combinatorial Interactions",
        4: "Tier 4: Real-World Workloads & Scenarios (S1–S5)",
        5: "Tier 5: Adversarial Coverage Hardening & Edge Cases",
    }

    print("=" * 80)
    print("  MLLAB 5-TIER OPAQUE-BOX E2E TEST SUITE")
    print(f"  Python: {sys.executable}")
    print(f"  Workspace: {WORKSPACE_ROOT}")
    print("=" * 80)

    total_passed = 0
    total_failed = 0
    total_time = 0.0
    tier_results = {}

    for tier in selected_tiers:
        if tier not in tier_names:
            print(f"[Warning] Unknown tier {tier}, skipping.")
            continue

        desc = tier_names[tier]
        print(f"\n[Running] {desc}...")
        passed, failed, duration, failures = run_tier(tier, verbose=args.verbose)

        total_passed += passed
        total_failed += failed
        total_time += duration

        tier_results[f"tier_{tier}"] = {
            "name": desc,
            "passed": passed,
            "failed": failed,
            "duration_s": round(duration, 3),
            "failures": failures,
        }

        status_str = "SUCCESS" if failed == 0 and passed > 0 else "FAILURE"
        print(f"  [{status_str}] Passed: {passed} | Failed: {failed} | Time: {duration:.2f}s")
        if failures:
            print("  Failures:")
            for f in failures[:5]:
                print(f"    - {f}")
            if len(failures) > 5:
                print(f"    ... and {len(failures) - 5} more.")

    print("\n" + "=" * 80)
    print(f"  SUMMARY: Total Passed: {total_passed} | Total Failed: {total_failed} | Time: {total_time:.2f}s")
    all_succeeded = (total_failed == 0 and total_passed > 0)
    verdict = "ALL TIERS PASSED" if all_succeeded else "TIER RUN FAILED"
    print(f"  VERDICT: {verdict}")
    print("=" * 80)

    report_payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_passed": total_passed,
        "total_failed": total_failed,
        "total_duration_s": round(total_time, 3),
        "all_succeeded": all_succeeded,
        "tiers": tier_results,
    }

    if args.json_output:
        out_path = Path(args.json_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
        print(f"  Report written to: {out_path}")

    sys.exit(0 if all_succeeded else 1)


if __name__ == "__main__":
    main()
