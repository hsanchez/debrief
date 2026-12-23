"""Read bounded AI-SQL candidates from PostgreSQL via Arrow ADBC."""

from collections.abc import Generator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs

import pyarrow as pa

from debrief.ai_sql.sqlite import MAX_SQL_INPUT_BYTES

if TYPE_CHECKING:
  from debrief.ai_sql.postgres_plan import JoinedPostgresQuery, NamedPostgresQuery


POSTGRES_INPUT_TABLE = "__debrief_postgres"


class PostgresSourceError(ValueError):
  """A PostgreSQL source could not supply candidates."""


@dataclass(frozen=True, kw_only=True)
class Postgres:
  """A PostgreSQL attachment with per-query source limits."""

  uri: str = field(repr=False)
  max_rows: int = 1000
  max_bytes: int = 16 * 1024 * 1024
  statement_timeout_ms: int = 30_000

  def __post_init__(self) -> None:
    if not isinstance(self.uri, str) or not self.uri.strip():
      raise PostgresSourceError("Provide a PostgreSQL connection URI.")
    _validate_source_limits(self.max_rows, self.max_bytes, self.statement_timeout_ms)
    if self.max_bytes > MAX_SQL_INPUT_BYTES:
      raise PostgresSourceError(
        f"PostgreSQL attachments accept up to {MAX_SQL_INPUT_BYTES} input bytes."
      )


@dataclass(frozen=True)
class NamedPostgresInput:
  """A bounded scan and the SQLite statement that consumes it."""

  source_sql: str
  analysis_sql: str
  table: pa.Table


def _validate_source_limits(max_rows: int, max_bytes: int, statement_timeout_ms: int) -> None:
  if any(
    type(limit) is not int or limit < 1 for limit in (max_rows, max_bytes, statement_timeout_ms)
  ):
    raise PostgresSourceError("PostgreSQL source limits must be positive integers.")


_POSTGRES_EXTRA_PACKAGES = {"adbc_driver_manager", "adbc_driver_postgresql", "sqlglot"}


def _import_postgres_extra(name: str) -> ModuleType:
  try:
    return import_module(name)
  except ModuleNotFoundError as error:
    # Only a missing optional package means the extra is absent; other import failures are bugs.
    if (error.name or "").partition(".")[0] not in _POSTGRES_EXTRA_PACKAGES:
      raise
    raise PostgresSourceError(
      "Install the PostgreSQL extra with uv sync --extra postgres."
    ) from None


def _source_statement(sql: str) -> str:
  statement = sql.strip()
  if ";" in statement:
    # Token offsets distinguish statement terminators from comments and quoted text.
    sqlglot = _import_postgres_extra("sqlglot")
    try:
      tokens = sqlglot.Dialect.get_or_raise("postgres").tokenize(statement)
    except sqlglot.errors.TokenError:
      raise PostgresSourceError("Could not tokenize the PostgreSQL source query.") from None
    while tokens and tokens[-1].token_type is sqlglot.TokenType.SEMICOLON:
      statement = statement[: tokens.pop().start].rstrip()
  if not statement:
    raise PostgresSourceError("Provide a PostgreSQL SELECT query.")
  return statement


def _bounded_select(sql: str, max_rows: int) -> str:
  return f"SELECT * FROM (\n{sql}\n) AS debrief_source LIMIT {max_rows + 1}"


@contextmanager
def _source_cursor(
  uri: str, max_bytes: int, statement_timeout_ms: int
) -> Generator[Any, None, None]:
  uri = uri.strip()
  if not uri.startswith(("postgresql://", "postgres://")) or "#" in uri:
    raise PostgresSourceError("Provide a PostgreSQL connection URI without a fragment.")
  if "connect_timeout" not in parse_qs(uri.partition("?")[2], keep_blank_values=True):
    separator = "&" if "?" in uri else "?"
    uri += separator + "connect_timeout=5"

  driver = _import_postgres_extra("adbc_driver_postgresql.dbapi")

  options = {"adbc.postgresql.batch_size_hint_bytes": str(min(max_bytes, 1024 * 1024))}
  try:
    with (
      driver.connect(uri, autocommit=False) as connection,
      connection.cursor(adbc_stmt_kwargs=options) as cursor,
    ):
      cursor.execute("SET TRANSACTION READ ONLY")
      cursor.execute(f"SET LOCAL statement_timeout = {statement_timeout_ms}")
      yield cursor
  except driver.Error as error:
    state = getattr(error, "sqlstate", None)
    if state == "57014":
      raise PostgresSourceError("PostgreSQL cancelled the source query.") from None
    # Driver diagnostics can include connection details or source data.
    status = f" (SQLSTATE {state})" if state else ""
    raise PostgresSourceError(f"PostgreSQL source query failed{status}.") from None
  except (OSError, pa.ArrowException):
    raise PostgresSourceError(
      "Could not read PostgreSQL results. Check the source column types and statement timeout."
    ) from None


def _read_table(cursor: Any, sql: str, *, max_rows: int, max_bytes: int) -> pa.Table:
  cursor.execute(sql)
  # fetch_record_batch() returns PyArrow's reader, which drops the SQLSTATE of errors raised
  # while streaming, such as timeouts and read-only violations (apache/arrow-adbc#1523).
  # The driver's own reader streams the same batches and raises driver errors.
  # test_adbc_exposes_the_driver_reader fails if an upgrade removes it.
  results = getattr(cursor, "_results", None)
  reader: pa.RecordBatchReader = getattr(results, "reader", None) or cursor.fetch_record_batch()
  with closing(reader):
    batches: list[pa.RecordBatch] = []
    total_rows = total_bytes = 0
    for batch in reader:
      total_rows += batch.num_rows
      total_bytes += batch.nbytes
      if total_rows > max_rows:
        raise PostgresSourceError(
          f"PostgreSQL results exceed {max_rows} rows. Narrow the source query."
        )
      if total_bytes > max_bytes:
        raise PostgresSourceError(
          f"PostgreSQL results exceed {max_bytes} Arrow bytes. Select fewer or smaller columns."
        )
      batches.append(batch)
    return pa.Table.from_batches(batches, schema=reader.schema)


def read_postgres(
  uri: str,
  sql: str,
  *,
  max_rows: int,
  max_bytes: int,
  statement_timeout_ms: int,
) -> pa.Table:
  """Run a read-only source query and retain its schema even when it returns no rows.

  Raises:
    PostgresSourceError: The query fails or exceeds the source limits.
  """
  statement = _source_statement(sql)
  _validate_source_limits(max_rows, max_bytes, statement_timeout_ms)
  with _source_cursor(uri, max_bytes, statement_timeout_ms) as cursor:
    return _read_table(
      cursor, _bounded_select(statement, max_rows), max_rows=max_rows, max_bytes=max_bytes
    )


def read_named_postgres(
  uri: str,
  sql: str,
  *,
  max_rows: int,
  max_bytes: int,
  statement_timeout_ms: int,
  explain: bool = False,
) -> NamedPostgresInput:
  """Plan and read the named scan, or read its schema for EXPLAIN.

  Raises:
    PostgresSourceError: The source cannot be planned or read within the limits.
    SQLiteQueryError: The statement references an unsupported AI operator.
  """
  source = Postgres(
    uri=uri, max_rows=max_rows, max_bytes=max_bytes, statement_timeout_ms=statement_timeout_ms
  )
  return read_attached_postgres({"pg": source}, sql, explain=explain)


def read_attached_postgres(
  sources: Mapping[str, Postgres],
  sql: str,
  *,
  explain: bool = False,
) -> NamedPostgresInput:
  """Read one bounded query from the attachment identified in its SQL.

  Raises:
    PostgresSourceError: The source cannot be planned or read within the limits.
    SQLiteQueryError: The statement references an unsupported AI operator.
  """
  planner = _import_postgres_extra("debrief.ai_sql.postgres_plan")
  query: NamedPostgresQuery | JoinedPostgresQuery = planner.parse_named_postgres(
    sql, sources=sources
  )
  source = sources[query.source_name]
  with _source_cursor(source.uri, source.max_bytes, source.statement_timeout_ms) as cursor:
    cursor.execute("SET LOCAL search_path = pg_catalog")
    schemas: dict[str, dict[str, bool]] = {}
    for relation in query.relations:
      # Acquire the relation's read lock before checking its column types.
      cursor.execute(f"SELECT 1 FROM {relation} LIMIT 0")
      cursor.execute(
        "SELECT attname, atttypid IN ('int2'::regtype, 'int4'::regtype, 'int8'::regtype) "
        "FROM pg_catalog.pg_attribute "
        "WHERE attrelid = CAST(CAST($1 AS text) AS pg_catalog.regclass) AND attnum > 0 AND NOT attisdropped "
        "ORDER BY attnum",
        (relation,),
      )
      schemas[relation] = dict(cursor.fetchall())
    statement, analysis_sql = query.plan(schemas)
    source_sql = _bounded_select(statement, source.max_rows)
    scan_sql = (
      f"SELECT * FROM (\n{source_sql}\n) AS debrief_schema LIMIT 0" if explain else source_sql
    )
    table = _read_table(cursor, scan_sql, max_rows=source.max_rows, max_bytes=source.max_bytes)
  return NamedPostgresInput(source_sql, analysis_sql, table)
