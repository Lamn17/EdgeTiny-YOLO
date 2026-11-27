"""JSONL / Parquet round trips for the validated record types."""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def write_jsonl(path: Path, records: Iterable[BaseModel]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
            n += 1
    return n


def read_jsonl(path: Path, model: type[M]) -> list[M]:
    out: list[M] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                out.append(model.model_validate_json(line))
            except Exception as e:  # re-raise with location for actionable errors
                raise ValueError(f"{path}:{lineno}: invalid {model.__name__}: {e}") from e
    return out


def _require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as e:  # pragma: no cover - depends on environment
        raise RuntimeError("Parquet I/O requires pyarrow: pip install 'dysod[parquet]'") from e
    return pa, pq


def write_parquet(path: Path, records: Iterable[BaseModel]) -> int:
    """Nested fields are stored as JSON strings so every schema round-trips losslessly."""
    pa, pq = _require_pyarrow()
    rows = []
    for r in records:
        d = r.model_dump(mode="json")
        rows.append({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in d.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return len(rows)


def read_parquet(path: Path, model: type[M]) -> list[M]:
    _, pq = _require_pyarrow()
    out: list[M] = []
    for row in pq.read_table(path).to_pylist():
        fixed = {}
        for k, v in row.items():
            if isinstance(v, str) and v[:1] in "[{":
                with contextlib.suppress(json.JSONDecodeError):
                    v = json.loads(v)
            fixed[k] = v
        out.append(model.model_validate(fixed))
    return out


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()
