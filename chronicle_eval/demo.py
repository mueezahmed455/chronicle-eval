from __future__ import annotations

from pathlib import Path

from chronicle_eval.gate import evaluate_gate, render_markdown_report
from chronicle_eval.schema import load_golden, load_run

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def main() -> int:
    golden = load_golden(FIXTURES_DIR / "golden.jsonl")
    baseline = load_run(FIXTURES_DIR / "baseline.jsonl")

    scenarios = (
        ("candidate_pass.jsonl", True),
        ("candidate_regress.jsonl", False),
    )
    ok = True
    for filename, expected_pass in scenarios:
        candidate = load_run(FIXTURES_DIR / filename)
        result = evaluate_gate(golden, baseline, candidate, k=5, max_recall_drop=0.02, max_mrr_drop=0.02, max_ndcg_drop=0.02)
        print(f"=== Scenario: {filename} (expected {'PASS' if expected_pass else 'FAIL'}) ===")
        print(render_markdown_report(result))
        if result.passed != expected_pass:
            ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
