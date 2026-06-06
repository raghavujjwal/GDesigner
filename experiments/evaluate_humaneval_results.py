import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from GDesigner.tools.coding.python_executor import PyExecutor


def parse_args():
    parser = argparse.ArgumentParser(description="Re-evaluate saved HumanEval results.")
    parser.add_argument("--result_file", required=True)
    parser.add_argument("--output_file", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    result_path = Path(args.result_file)
    output_path = Path(args.output_file)
    rows = json.loads(result_path.read_text(encoding="utf-8-sig"))
    executor = PyExecutor()
    report = []
    summary = {
        "total": 0,
        "stored_correct": 0,
        "fresh_correct": 0,
        "stored_vs_fresh_mismatch": 0,
        "marked_wrong": 0,
    }

    for row in rows:
        answer = row.get("Attempt answer", "")
        tests = row.get("Tests", "")
        entry_point = row.get("Entry point", "")
        stored_solved = bool(row.get("Solved"))
        executor_passed, feedback, state = executor.execute(answer, [tests], timeout=100)
        official_passed = executor.evaluate(entry_point, answer, tests, timeout=100) if entry_point else executor_passed
        mismatch = stored_solved != bool(official_passed)
        summary["total"] += 1
        summary["stored_correct"] += int(stored_solved)
        summary["fresh_correct"] += int(bool(official_passed))
        summary["stored_vs_fresh_mismatch"] += int(mismatch)
        summary["marked_wrong"] += int(not bool(official_passed))
        report.append({
            "Task ID": row.get("Task ID"),
            "Phase": row.get("Phase"),
            "Stored solved": stored_solved,
            "Fresh official passed": bool(official_passed),
            "Executor passed": bool(executor_passed),
            "Stored vs fresh mismatch": mismatch,
            "Review flag": "STORED_LABEL_MISMATCH" if mismatch else ("FAILED_HUMANEVAL_TESTS" if not official_passed else "PASSED"),
            "Feedback": feedback,
            "Test state": list(state),
        })

    output = {
        "summary": summary,
        "items": report,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(output_path)


if __name__ == "__main__":
    main()
