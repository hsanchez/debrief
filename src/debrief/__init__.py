"""Debrief: command-line tool, local web viewer, and Claude Code plugin for trace error analysis."""

from .ai_sql.contracts import InferenceError, SQLiteQueryError
from .ai_sql.postgres import Postgres, PostgresSourceError
from .ai_sql.session import Query, QueryPlan, Session
from .config import Settings

__all__ = [
  "InferenceError",
  "Postgres",
  "PostgresSourceError",
  "Query",
  "QueryPlan",
  "SQLiteQueryError",
  "Session",
  "Settings",
  "__version__",
]

__version__ = "0.1.0"
