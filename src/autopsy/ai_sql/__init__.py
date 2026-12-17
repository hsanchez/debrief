"""Autopsy's SQLite-backed AI-SQL execution interface."""

from .contracts import (
    ExplainSummary,
    InferenceError,
    InferenceUnavailableError,
    InvalidModelOutputError,
    MapHandler,
    SQLiteQueryError,
)
from .inference import ProviderExecutor
from .multimodal import encode_blob_rows
from .sqlite import is_ai_sql

__all__ = [
    "ExplainSummary",
    "InferenceError",
    "InferenceUnavailableError",
    "InvalidModelOutputError",
    "MapHandler",
    "ProviderExecutor",
    "SQLiteQueryError",
    "encode_blob_rows",
    "is_ai_sql",
]
