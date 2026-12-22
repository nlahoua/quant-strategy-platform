"""Ingest-edge validation: the rules live in ``qsp_core.quality`` (Data Contract v1), so a source module can
run exactly the same checks offline against its fixtures before it ever talks to the data-hub."""

from qsp_core.quality import SchemaError, canonical, storage_schema, to_storage, validate

__all__ = ["SchemaError", "canonical", "storage_schema", "to_storage", "validate"]
