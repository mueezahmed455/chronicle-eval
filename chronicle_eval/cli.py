from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

from chronicle_eval.gate import evaluate_gate, render_markdown_report
from chronicle_eval.schema import SchemaError, load_golden, load_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chronicle-eval",
        description="Compare candidate vs baseline retrieval JSONL runs against a golden dataset.",
    )
    parser.add_argument("--golden", required=True, help="Path to golden JSONL file")
    parser.add_argument("--baseline", required=True, help="Path to baseline run JSONL file")
    parser.add_argument("--candidate", required=True, help="Path to candidate run JSONL file")
    parser.add_argument("--k", type=int, default=10, help="Cutoff k for Recall@k (default: 10)")
    parser.add_argument(
        "--max-drop",
        type=float,
        default=0.02,
        help="Default max allowed macro metric drop (default: 0.02)",
    )
    parser.add_argument("--max-recall-drop", type=float, default=None, help="Override Recall@k max drop")
    parser.add_argument("--max-mrr-drop", type=float, default=None, help="Override MRR max drop")
    parser.add_argument("--max-ndcg-drop", type=float, default=None, help="Override NDCG@10 max drop")
    parser.add_argument(
        "--report-out",
        default=None,
        help="Optional path to write the rendered Markdown report",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        golden = load_golden(args.golden)
        baseline = load_run(args.baseline)
        candidate = load_run(args.candidate)
        result = evaluate_gate(
            golden,
            baseline,
            candidate,
            k=args.k,
            max_recall_drop=args.max_drop if args.max_recall_drop is None else args.max_recall_drop,
            max_mrr_drop=args.max_drop if args.max_mrr_drop is None else args.max_mrr_drop,
            max_ndcg_drop=args.max_drop if args.max_ndcg_drop is None else args.max_ndcg_drop,
        )
    except (SchemaError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = render_markdown_report(result)
    if args.report_out is not None:
        try:
            Path(args.report_out).write_text(report, encoding="utf-8")
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    sys.stdout.write(report)
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
