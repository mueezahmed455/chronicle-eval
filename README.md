# chronicle-eval

[![eval-gate](https://github.com/mueezahmed455/chronicle-eval/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/mueezahmed455/chronicle-eval/actions/workflows/eval-gate.yml)

Golden-dataset JSONL CI regression gate and Markdown PR diff reporter for retrieval evaluation. Pure Python 3 standard library — zero external dependencies.

## Scope

`chronicle-eval` operates strictly on exported JSONL retrieval results from any backend (Postgres `pgvector`, Qdrant, OpenSearch, or a local index). Live database execution and indexing are external; this package validates the JSONL files, computes macro & per-query IR metrics (`Recall@k`, `MRR`, `NDCG@10`), enforces regression thresholds, and emits a PR-ready Markdown report.

## Quickstart

```bash
python3 -m unittest discover -v
python3 -m chronicle_eval.demo
```

Run the CLI gate directly:

```bash
python3 -m chronicle_eval.cli \
  --golden fixtures/golden.jsonl \
  --baseline fixtures/baseline.jsonl \
  --candidate fixtures/candidate_pass.jsonl \
  --k 5 \
  --max-drop 0.02
```

Optional per-metric overrides: `--max-recall-drop`, `--max-mrr-drop`, `--max-ndcg-drop`, and `--report-out path/to/comment.md`.

## Exit Codes

- `0`: gate passed (all macro metric deltas within `max_drop`)
- `1`: gate failed (one or more macro metrics regressed beyond threshold)
- `2`: invalid input (bad JSON, schema violation, duplicate IDs, query mismatch, invalid flag, or unreadable file)

## JSONL Schema

Golden file (`relevant_ids` must be non-empty, unique strings):

```json
{"query_id": "q1", "relevant_ids": ["d1", "d2"]}
```

Run file (`retrieved_ids` must be unique strings; empty list allowed to represent zero hits):

```json
{"query_id": "q1", "retrieved_ids": ["d1", "d10", "d2"]}
```

All three files (`golden`, `baseline`, `candidate`) must contain the exact same set of `query_id` values.

## CI Workflow

See [.github/workflows/eval-gate.yml](.github/workflows/eval-gate.yml) for a GitHub Actions workflow that runs unit tests and exercises the gate on the sample fixtures.
