from __future__ import annotations

import io
import math
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from chronicle_eval.cli import main as cli_main
from chronicle_eval.gate import (
    evaluate_gate,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    render_markdown_report,
)
from chronicle_eval.schema import GoldenRecord, RunRecord, SchemaError, load_golden, load_run

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


class SchemaValidationTests(unittest.TestCase):
    def _write_temp(self, content: str) -> Path:
        handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
        self.addCleanup(lambda: Path(handle.name).unlink(missing_ok=True))
        with handle:
            handle.write(content)
        return Path(handle.name)

    def test_bad_json_reports_line_number(self) -> None:
        path = self._write_temp(
            '{"query_id": "q1", "relevant_ids": ["d1"]}\n'
            '{not valid json}\n'
        )
        with self.assertRaises(SchemaError) as ctx:
            load_golden(path)
        self.assertEqual(ctx.exception.line_number, 2)
        self.assertIn(":2:", str(ctx.exception))

    def test_non_object_json_reports_line_number(self) -> None:
        path = self._write_temp('\n["q1", "d1"]\n')
        with self.assertRaises(SchemaError) as ctx:
            load_golden(path)
        self.assertEqual(ctx.exception.line_number, 2)

    def test_missing_fields_reports_line_number(self) -> None:
        path = self._write_temp('{"query_id": "q1"}\n')
        with self.assertRaises(SchemaError) as ctx:
            load_golden(path)
        self.assertEqual(ctx.exception.line_number, 1)
        self.assertIn("relevant_ids", str(ctx.exception))

    def test_duplicate_query_id_reports_line_number(self) -> None:
        path = self._write_temp(
            '{"query_id": "q1", "retrieved_ids": ["d1"]}\n'
            '{"query_id": "q2", "retrieved_ids": ["d2"]}\n'
            '{"query_id": "q1", "retrieved_ids": ["d3"]}\n'
        )
        with self.assertRaises(SchemaError) as ctx:
            load_run(path)
        self.assertEqual(ctx.exception.line_number, 3)
        self.assertIn("duplicate query_id 'q1'", str(ctx.exception))

    def test_duplicate_doc_id_rejected(self) -> None:
        path = self._write_temp('{"query_id": "q1", "relevant_ids": ["d1", "d1"]}\n')
        with self.assertRaises(SchemaError) as ctx:
            load_golden(path)
        self.assertEqual(ctx.exception.line_number, 1)
        self.assertIn("duplicate id 'd1'", str(ctx.exception))

    def test_empty_file_rejected(self) -> None:
        path = self._write_temp("\n   \n")
        with self.assertRaises(SchemaError):
            load_golden(path)

    def test_empty_relevant_rejected_but_empty_retrieved_allowed(self) -> None:
        bad_golden = self._write_temp('{"query_id": "q1", "relevant_ids": []}\n')
        with self.assertRaises(SchemaError):
            load_golden(bad_golden)

        empty_run = self._write_temp('{"query_id": "q1", "retrieved_ids": []}\n')
        records = load_run(empty_run)
        self.assertEqual(records["q1"].retrieved_ids, ())


class GateMetricTests(unittest.TestCase):
    def test_metric_math(self) -> None:
        rel = {"d1", "d3"}
        ret = ["d2", "d1", "d4", "d3"]
        self.assertAlmostEqual(recall_at_k(rel, ret, k=2), 0.5)
        self.assertAlmostEqual(recall_at_k(rel, ret, k=4), 1.0)
        self.assertAlmostEqual(reciprocal_rank(rel, ret), 0.5)
        expected_ndcg = (1 / math.log2(3) + 1 / math.log2(5)) / (1 / math.log2(2) + 1 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k(rel, ret, k=10), expected_ndcg)
        self.assertEqual(reciprocal_rank(rel, []), 0.0)
        self.assertEqual(ndcg_at_k(rel, [], k=10), 0.0)

    def test_query_mismatch_raises_schema_error(self) -> None:
        golden = {"q1": GoldenRecord("q1", ("d1",)), "q2": GoldenRecord("q2", ("d2",))}
        baseline = {"q1": RunRecord("q1", ("d1",)), "q2": RunRecord("q2", ("d2",))}
        candidate = {"q1": RunRecord("q1", ("d1",)), "q3": RunRecord("q3", ("d9",))}
        with self.assertRaises(SchemaError) as ctx:
            evaluate_gate(golden, baseline, candidate)
        self.assertIn("q2", str(ctx.exception))
        self.assertIn("q3", str(ctx.exception))

    def test_threshold_boundary_and_override(self) -> None:
        golden = {"q1": GoldenRecord("q1", ("d1",)), "q2": GoldenRecord("q2", ("d2",))}
        baseline = {"q1": RunRecord("q1", ("d1",)), "q2": RunRecord("q2", ("d2",))}
        candidate = {"q1": RunRecord("q1", ("x", "d1")), "q2": RunRecord("q2", ("d2",))}

        # MRR drops from 1.0 to 0.75 (-0.25); Recall@5 stays 1.0.
        exact_pass = evaluate_gate(
            golden, baseline, candidate, k=5, max_recall_drop=0.0, max_mrr_drop=0.25, max_ndcg_drop=0.25
        )
        self.assertTrue(exact_pass.passed)

        fail_mrr = evaluate_gate(
            golden, baseline, candidate, k=5, max_recall_drop=0.0, max_mrr_drop=0.24, max_ndcg_drop=0.25
        )
        self.assertFalse(fail_mrr.passed)
        by_name = {d.name: d for d in fail_mrr.deltas}
        self.assertTrue(by_name["Recall@5"].passed)
        self.assertFalse(by_name["MRR"].passed)
        self.assertTrue(by_name["NDCG@10"].passed)

    def test_exact_regressed_queries_detected(self) -> None:
        golden = {
            "q_lost": GoldenRecord("q_lost", ("d1",)),
            "q_rank": GoldenRecord("q_rank", ("d2",)),
            "q_recall": GoldenRecord("q_recall", ("d3", "d4")),
            "q_same": GoldenRecord("q_same", ("d5",)),
        }
        baseline = {
            "q_lost": RunRecord("q_lost", ("d1", "x")),
            "q_rank": RunRecord("q_rank", ("d2", "x")),
            "q_recall": RunRecord("q_recall", ("d3", "d4")),
            "q_same": RunRecord("q_same", ("d5",)),
        }
        candidate = {
            "q_lost": RunRecord("q_lost", ("x", "y")),
            "q_rank": RunRecord("q_rank", ("x", "d2")),
            "q_recall": RunRecord("q_recall", ("d3", "x", "y")),
            "q_same": RunRecord("q_same", ("d5",)),
        }
        result = evaluate_gate(golden, baseline, candidate, k=2)
        regs = {r.query_id: r for r in result.regressions}
        self.assertEqual(set(regs), {"q_lost", "q_rank", "q_recall"})
        self.assertIn("lost hit", regs["q_lost"].reasons)
        self.assertIn("rank dropped (1->2)", regs["q_rank"].reasons)
        self.assertIn("recall@2 dropped", regs["q_recall"].reasons)

    def test_fixtures_pass_and_regress_with_markdown(self) -> None:
        golden = load_golden(FIXTURES / "golden.jsonl")
        baseline = load_run(FIXTURES / "baseline.jsonl")

        pass_res = evaluate_gate(golden, baseline, load_run(FIXTURES / "candidate_pass.jsonl"), k=5)
        self.assertTrue(pass_res.passed)
        self.assertEqual(pass_res.regressions, ())
        pass_md = render_markdown_report(pass_res)
        self.assertIn("## Retrieval Eval Gate: PASS", pass_md)
        self.assertIn("_No per-query regressions detected._", pass_md)

        fail_res = evaluate_gate(golden, baseline, load_run(FIXTURES / "candidate_regress.jsonl"), k=5)
        self.assertFalse(fail_res.passed)
        self.assertEqual({r.query_id for r in fail_res.regressions}, {"q1", "q2", "q3"})
        fail_md = render_markdown_report(fail_res)
        self.assertIn("## Retrieval Eval Gate: FAIL", fail_md)
        self.assertIn("### Regressed Queries", fail_md)
        self.assertIn("`q2`", fail_md)
        self.assertIn("lost hit", fail_md)


class CLITests(unittest.TestCase):
    def _run_cli(self, args: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_main(args)
        return code, out.getvalue(), err.getvalue()

    def test_cli_exit_code_0_on_pass_and_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.md"
            code, out, err = self._run_cli(
                [
                    "--golden", str(FIXTURES / "golden.jsonl"),
                    "--baseline", str(FIXTURES / "baseline.jsonl"),
                    "--candidate", str(FIXTURES / "candidate_pass.jsonl"),
                    "--k", "5",
                    "--report-out", str(report_path),
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertIn("PASS", out)
            self.assertEqual(report_path.read_text(encoding="utf-8"), out)

    def test_cli_exit_code_1_on_regression(self) -> None:
        code, out, err = self._run_cli(
            [
                "--golden", str(FIXTURES / "golden.jsonl"),
                "--baseline", str(FIXTURES / "baseline.jsonl"),
                "--candidate", str(FIXTURES / "candidate_regress.jsonl"),
                "--k", "5",
            ]
        )
        self.assertEqual(code, 1)
        self.assertEqual(err, "")
        self.assertIn("FAIL", out)
        self.assertIn("`q2`", out)

    def test_cli_exit_code_2_on_invalid_input(self) -> None:
        code, _, err = self._run_cli(
            [
                "--golden", str(FIXTURES / "golden.jsonl"),
                "--baseline", str(FIXTURES / "baseline.jsonl"),
                "--candidate", str(FIXTURES / "does_not_exist.jsonl"),
            ]
        )
        self.assertEqual(code, 2)
        self.assertTrue(err)

        code_bad_k, _, err_bad_k = self._run_cli(
            [
                "--golden", str(FIXTURES / "golden.jsonl"),
                "--baseline", str(FIXTURES / "baseline.jsonl"),
                "--candidate", str(FIXTURES / "candidate_pass.jsonl"),
                "--k", "0",
            ]
        )
        self.assertEqual(code_bad_k, 2)
        self.assertTrue(err_bad_k)


if __name__ == "__main__":
    unittest.main()
