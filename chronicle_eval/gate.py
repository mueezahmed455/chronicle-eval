from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

from chronicle_eval.schema import GoldenRecord, RunRecord, SchemaError

_EPS = 1e-12


@dataclass(frozen=True)
class QueryMetrics:
    query_id: str
    recall_at_k: float
    mrr: float
    ndcg_at_10: float
    first_hit_rank: int | None


@dataclass(frozen=True)
class MetricDelta:
    name: str
    baseline: float
    candidate: float
    delta: float
    max_drop: float
    passed: bool


@dataclass(frozen=True)
class QueryRegression:
    query_id: str
    baseline_first_rank: int | None
    candidate_first_rank: int | None
    baseline_recall: float
    candidate_recall: float
    baseline_mrr: float
    candidate_mrr: float
    baseline_ndcg: float
    candidate_ndcg: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateResult:
    passed: bool
    k: int
    query_count: int
    deltas: tuple[MetricDelta, ...]
    regressions: tuple[QueryRegression, ...]


def recall_at_k(relevant: set[str], retrieved: Sequence[str], k: int) -> float:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not relevant:
        raise ValueError("relevant set must not be empty")
    return len(relevant.intersection(retrieved[:k])) / len(relevant)


def reciprocal_rank(relevant: set[str], retrieved: Sequence[str]) -> float:
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant: set[str], retrieved: Sequence[str], k: int = 10) -> float:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not relevant:
        raise ValueError("relevant set must not be empty")
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(retrieved[:k], start=1)
        if doc_id in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg


def _first_hit_rank(relevant: set[str], retrieved: Sequence[str]) -> int | None:
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return rank
    return None


def _score_query(golden: GoldenRecord, run: RunRecord, k: int) -> QueryMetrics:
    relevant = set(golden.relevant_ids)
    return QueryMetrics(
        query_id=golden.query_id,
        recall_at_k=recall_at_k(relevant, run.retrieved_ids, k),
        mrr=reciprocal_rank(relevant, run.retrieved_ids),
        ndcg_at_10=ndcg_at_k(relevant, run.retrieved_ids, k=10),
        first_hit_rank=_first_hit_rank(relevant, run.retrieved_ids),
    )


def _check_query_alignment(
    golden: Mapping[str, GoldenRecord],
    baseline: Mapping[str, RunRecord],
    candidate: Mapping[str, RunRecord],
) -> None:
    golden_ids = set(golden)
    for label, run in (("baseline", baseline), ("candidate", candidate)):
        run_ids = set(run)
        missing = sorted(golden_ids - run_ids)
        extra = sorted(run_ids - golden_ids)
        if missing or extra:
            parts: list[str] = []
            if missing:
                parts.append(f"missing: {', '.join(missing)}")
            if extra:
                parts.append(f"unexpected: {', '.join(extra)}")
            raise SchemaError(label, None, f"query_id mismatch vs golden ({'; '.join(parts)})")


def evaluate_gate(
    golden: Mapping[str, GoldenRecord],
    baseline: Mapping[str, RunRecord],
    candidate: Mapping[str, RunRecord],
    *,
    k: int = 10,
    max_recall_drop: float = 0.02,
    max_mrr_drop: float = 0.02,
    max_ndcg_drop: float = 0.02,
) -> GateResult:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    for name, value in (
        ("max_recall_drop", max_recall_drop),
        ("max_mrr_drop", max_mrr_drop),
        ("max_ndcg_drop", max_ndcg_drop),
    ):
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
    if not golden:
        raise SchemaError("golden", None, "golden dataset must not be empty")

    _check_query_alignment(golden, baseline, candidate)

    query_ids = sorted(golden)
    base_scores = [_score_query(golden[qid], baseline[qid], k) for qid in query_ids]
    cand_scores = [_score_query(golden[qid], candidate[qid], k) for qid in query_ids]
    n = len(query_ids)

    deltas: list[MetricDelta] = []
    for name, base_vals, cand_vals, max_drop in (
        (
            f"Recall@{k}",
            [s.recall_at_k for s in base_scores],
            [s.recall_at_k for s in cand_scores],
            max_recall_drop,
        ),
        ("MRR", [s.mrr for s in base_scores], [s.mrr for s in cand_scores], max_mrr_drop),
        (
            "NDCG@10",
            [s.ndcg_at_10 for s in base_scores],
            [s.ndcg_at_10 for s in cand_scores],
            max_ndcg_drop,
        ),
    ):
        base_avg = sum(base_vals) / n
        cand_avg = sum(cand_vals) / n
        delta = cand_avg - base_avg
        deltas.append(
            MetricDelta(
                name=name,
                baseline=base_avg,
                candidate=cand_avg,
                delta=delta,
                max_drop=max_drop,
                passed=delta >= -max_drop - _EPS,
            )
        )

    regressions: list[QueryRegression] = []
    for base, cand in zip(base_scores, cand_scores):
        reasons: list[str] = []
        if base.first_hit_rank is not None and cand.first_hit_rank is None:
            reasons.append("lost hit")
        elif (
            base.first_hit_rank is not None
            and cand.first_hit_rank is not None
            and cand.first_hit_rank > base.first_hit_rank
        ):
            reasons.append(f"rank dropped ({base.first_hit_rank}->{cand.first_hit_rank})")
        if cand.recall_at_k < base.recall_at_k - _EPS:
            reasons.append(f"recall@{k} dropped")
        if not reasons and cand.ndcg_at_10 < base.ndcg_at_10 - _EPS:
            reasons.append("ndcg@10 dropped")

        if reasons:
            regressions.append(
                QueryRegression(
                    query_id=base.query_id,
                    baseline_first_rank=base.first_hit_rank,
                    candidate_first_rank=cand.first_hit_rank,
                    baseline_recall=base.recall_at_k,
                    candidate_recall=cand.recall_at_k,
                    baseline_mrr=base.mrr,
                    candidate_mrr=cand.mrr,
                    baseline_ndcg=base.ndcg_at_10,
                    candidate_ndcg=cand.ndcg_at_10,
                    reasons=tuple(reasons),
                )
            )

    regressions.sort(key=lambda r: (r.candidate_ndcg - r.baseline_ndcg, r.query_id))
    return GateResult(
        passed=all(d.passed for d in deltas),
        k=k,
        query_count=n,
        deltas=tuple(deltas),
        regressions=tuple(regressions),
    )


def _fmt_rank(rank: int | None) -> str:
    return str(rank) if rank is not None else "miss"


def render_markdown_report(result: GateResult) -> str:
    status = "PASS" if result.passed else "FAIL"
    lines = [
        f"## Retrieval Eval Gate: {status}",
        "",
        f"Evaluated **{result.query_count}** queries (k={result.k}); "
        f"regressed queries: **{len(result.regressions)}**.",
        "",
        "| Metric | Baseline | Candidate | Delta | Max Drop | Status |",
        "| --- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for delta in result.deltas:
        row_status = "PASS" if delta.passed else "FAIL"
        lines.append(
            f"| {delta.name} | {delta.baseline:.4f} | {delta.candidate:.4f} | "
            f"{delta.delta:+.4f} | -{delta.max_drop:.4f} | {row_status} |"
        )

    lines.append("")
    if not result.regressions:
        lines.append("_No per-query regressions detected._")
    else:
        lines.extend(
            [
                "### Regressed Queries",
                "",
                f"| Query | Rank (Base -> Cand) | Recall@{result.k} | MRR | NDCG@10 | Reason |",
                "| --- | :---: | ---: | ---: | ---: | --- |",
            ]
        )
        for reg in result.regressions:
            lines.append(
                f"| `{reg.query_id}` | {_fmt_rank(reg.baseline_first_rank)} -> "
                f"{_fmt_rank(reg.candidate_first_rank)} | "
                f"{reg.baseline_recall:.4f} -> {reg.candidate_recall:.4f} | "
                f"{reg.baseline_mrr:.4f} -> {reg.candidate_mrr:.4f} | "
                f"{reg.baseline_ndcg:.4f} -> {reg.candidate_ndcg:.4f} | "
                f"{', '.join(reg.reasons)} |"
            )

    return "\n".join(lines) + "\n"
