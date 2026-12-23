"""Run AI-SQL against PostgreSQL attachments from Python."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self
from uuid import uuid4

import pyarrow as pa

from debrief.ai_sql.contracts import SQLiteQueryError
from debrief.ai_sql.inference import ProviderExecutor
from debrief.ai_sql.postgres import POSTGRES_INPUT_TABLE, Postgres, read_attached_postgres
from debrief.ai_sql.sqlite import strip_table_prefixes
from debrief.config import Settings, get_settings


class Session:
  """A registry of named sources whose queries use independent transactions."""

  def __init__(self, config: Settings | None = None) -> None:
    self._config = config if config is not None else get_settings()
    self._sources: dict[str, Postgres] = {}
    self._closed = False

  def _require_open(self) -> None:
    if self._closed:
      raise RuntimeError("This Debrief session is closed.")

  def __enter__(self) -> Self:
    self._require_open()
    return self

  def __exit__(
    self,
    exc_type: type[BaseException] | None,
    exc_value: BaseException | None,
    traceback: TracebackType | None,
  ) -> None:
    self.close()

  def close(self) -> None:
    """Detach every source. Closing twice has no effect."""
    self._sources.clear()
    self._closed = True

  def attach(self, name: str, source: Postgres) -> None:
    """Register a PostgreSQL source under a case-insensitive ASCII SQL name.

    Raises:
      RuntimeError: The session is closed.
      ValueError: The name is invalid or already in use.
      TypeError: The source is not a PostgreSQL attachment.
    """
    self._require_open()
    if not isinstance(source, Postgres):
      raise TypeError("Attach a debrief.Postgres source.")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
      raise ValueError("An attachment name must be an ASCII SQL identifier.")
    key = name.lower()
    if key in self._sources:
      raise ValueError(f"A source is already attached as {name!r}.")
    self._sources[key] = source

  def sql(self, statement: str) -> Query:
    """Create a query that executes on collection.

    Raises:
      RuntimeError: The session is closed.
      ValueError: The statement is empty.
    """
    self._require_open()
    if not statement.strip():
      raise ValueError("Provide a nonempty AI-SQL statement.")
    return Query(self, statement)

  def _explain(self, statement: str) -> QueryPlan:
    self._require_open()
    source = read_attached_postgres(self._sources.copy(), statement, explain=True)
    plan = ProviderExecutor(self._config).explain(
      source.analysis_sql, {POSTGRES_INPUT_TABLE: source.table}
    )
    return QueryPlan(source_sql=source.source_sql, plan_text=plan.plan_text)

  async def _collect(self, statement: str) -> pa.Table:
    self._require_open()
    source = await asyncio.to_thread(read_attached_postgres, self._sources.copy(), statement)
    executor = ProviderExecutor(self._config)
    rows: list[dict[str, Any]] = []
    columns: list[str] = []
    async for batch, metrics in executor.execute_stream(
      query_id=f"session-{uuid4().hex}",
      sql=source.analysis_sql,
      tables={POSTGRES_INPUT_TABLE: source.table},
    ):
      rows.extend(batch)
      columns = metrics["columns"]
    try:
      if rows:
        return pa.Table.from_pylist(rows)
      return pa.table({name: pa.nulls(0) for name in strip_table_prefixes(dict.fromkeys(columns))})
    except (pa.ArrowInvalid, pa.ArrowTypeError):
      raise SQLiteQueryError("Use an explicit cast for result columns with mixed types.") from None


@dataclass(frozen=True, kw_only=True)
class QueryPlan:
  """The bounded PostgreSQL scan and the SQLite plan that consumes its rows."""

  source_sql: str
  plan_text: str


@dataclass(frozen=True)
class Query:
  """A lazy AI-SQL statement bound to its session."""

  _session: Session
  _statement: str

  def explain(self) -> QueryPlan:
    """Plan the query without reading source rows or running inference.

    Reads the source column catalog, so it blocks on PostgreSQL. Use `explain_async()` in async code.

    Raises:
      RuntimeError: The session is closed.
      PostgresSourceError: The source query cannot be planned.
      SQLiteQueryError: The analysis statement is invalid.
    """
    return self._session._explain(self._statement)

  async def explain_async(self) -> QueryPlan:
    """Plan the query without blocking the caller's event loop.

    Raises:
      RuntimeError: The session is closed.
      PostgresSourceError: The source query cannot be planned.
      SQLiteQueryError: The analysis statement is invalid.
    """
    return await asyncio.to_thread(self._session._explain, self._statement)

  def collect(self) -> pa.Table:
    """Execute the query and return one Arrow table.

    Raises:
      RuntimeError: The session is closed or an event loop is already running.
      PostgresSourceError: The source query cannot be planned or read.
      SQLiteQueryError: The analysis fails or its result cannot be represented.
      InferenceError: A model evaluation fails.
    """
    try:
      asyncio.get_running_loop()
    except RuntimeError:
      pass
    else:
      raise RuntimeError("Use await query.collect_async() inside an async function.")
    return asyncio.run(self.collect_async())

  async def collect_async(self) -> pa.Table:
    """Execute the query without blocking the caller's event loop.

    Raises:
      RuntimeError: The session is closed.
      PostgresSourceError: The source query cannot be planned or read.
      SQLiteQueryError: The analysis fails or its result cannot be represented.
      InferenceError: A model evaluation fails.
    """
    return await self._session._collect(self._statement)
