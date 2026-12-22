"""Arrow IPC transport. Envelopes travel as schema metadata, so data and provenance cannot drift apart."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd
import pyarrow as pa

ENVELOPE_KEY = b"qsp.envelope"
ARROW_MEDIA_TYPE = "application/vnd.apache.arrow.stream"


def table_to_ipc(table: pa.Table, envelope: dict[str, Any] | None = None) -> bytes:
    if envelope is not None:
        meta = dict(table.schema.metadata or {})
        meta[ENVELOPE_KEY] = json.dumps(envelope, default=str, sort_keys=True).encode()
        table = table.replace_schema_metadata(meta)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


def ipc_to_table(data: bytes) -> tuple[pa.Table, dict[str, Any] | None]:
    with pa.ipc.open_stream(pa.py_buffer(data)) as reader:
        table = reader.read_all()
    meta = table.schema.metadata or {}
    env = json.loads(meta[ENVELOPE_KEY]) if ENVELOPE_KEY in meta else None
    return table.replace_schema_metadata(None), env


def frame_to_table(df: pd.DataFrame, schema: pa.Schema) -> pa.Table:
    return pa.Table.from_pandas(df[[f.name for f in schema]], schema=schema, preserve_index=False)


def content_hash(table: pa.Table) -> str:
    """Deterministic SHA-256 over the canonical IPC encoding of a table.

    Canonical = schema metadata stripped and every column in one contiguous chunk, so the hash depends on
    content only – not on how a reader happened to split the table into record batches.
    """
    return hashlib.sha256(table_to_ipc(table.replace_schema_metadata(None).combine_chunks())).hexdigest()
