from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


class SchemaError(ValueError):
    """Raised when a JSONL eval file fails validation."""

    def __init__(self, path: str | Path, line_number: int | None, message: str) -> None:
        self.path = str(path)
        self.line_number = line_number
        self.message = message
        location = f"{self.path}:{line_number}" if line_number is not None else self.path
        super().__init__(f"{location}: {message}")


@dataclass(frozen=True)
class GoldenRecord:
    query_id: str
    relevant_ids: tuple[str, ...]


@dataclass(frozen=True)
class RunRecord:
    query_id: str
    retrieved_ids: tuple[str, ...]


def _parse_jsonl(
    path: str | Path,
    list_field: str,
    *,
    allow_empty_list: bool,
) -> dict[str, tuple[str, ...]]:
    file_path = Path(path)
    records: dict[str, tuple[str, ...]] = {}
    first_seen_line: dict[str, int] = {}

    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaError(file_path, line_number, f"invalid JSON: {exc.msg}") from exc

            if not isinstance(payload, dict):
                raise SchemaError(file_path, line_number, "expected JSON object")

            missing = [field for field in ("query_id", list_field) if field not in payload]
            if missing:
                raise SchemaError(
                    file_path,
                    line_number,
                    f"missing required field(s): {', '.join(missing)}",
                )

            query_id = payload["query_id"]
            if not isinstance(query_id, str) or not query_id.strip():
                raise SchemaError(file_path, line_number, "query_id must be a non-empty string")

            if query_id in records:
                prev = first_seen_line[query_id]
                raise SchemaError(
                    file_path,
                    line_number,
                    f"duplicate query_id '{query_id}' (first seen on line {prev})",
                )

            raw_ids = payload[list_field]
            if not isinstance(raw_ids, list):
                raise SchemaError(file_path, line_number, f"{list_field} must be a list of strings")

            if not allow_empty_list and not raw_ids:
                raise SchemaError(file_path, line_number, f"{list_field} must not be empty")

            seen_docs: set[str] = set()
            doc_ids: list[str] = []
            for doc_id in raw_ids:
                if not isinstance(doc_id, str) or not doc_id.strip():
                    raise SchemaError(
                        file_path,
                        line_number,
                        f"{list_field} entries must be non-empty strings",
                    )
                if doc_id in seen_docs:
                    raise SchemaError(
                        file_path,
                        line_number,
                        f"duplicate id '{doc_id}' in {list_field}",
                    )
                seen_docs.add(doc_id)
                doc_ids.append(doc_id)

            records[query_id] = tuple(doc_ids)
            first_seen_line[query_id] = line_number

    if not records:
        raise SchemaError(file_path, 0, "JSONL file contains no records")

    return records


def load_golden(path: str | Path) -> dict[str, GoldenRecord]:
    parsed = _parse_jsonl(path, "relevant_ids", allow_empty_list=False)
    return {qid: GoldenRecord(qid, doc_ids) for qid, doc_ids in parsed.items()}


def load_run(path: str | Path) -> dict[str, RunRecord]:
    parsed = _parse_jsonl(path, "retrieved_ids", allow_empty_list=True)
    return {qid: RunRecord(qid, doc_ids) for qid, doc_ids in parsed.items()}
