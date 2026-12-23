"""Tests for bounded PostgreSQL reads and the AI-SQL CLI handoff."""

import asyncio
import inspect
import json
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock, call

import duckdb
import pyarrow as pa
import pytest
from adbc_driver_manager import dbapi as adbc_dbapi
from pydantic import SecretStr
from typer.testing import CliRunner

import debrief
from debrief import Postgres, Session, cli
from debrief.ai_sql import postgres
from debrief.ai_sql.contracts import InferenceError
from debrief.ai_sql.postgres import PostgresSourceError, read_postgres
from debrief.ai_sql.sqlite import MAX_SQL_INPUT_BYTES, SQLiteQueryError
from debrief.config import Settings


class DriverError(Exception):
  """Represent a PostgreSQL driver error with diagnostic metadata."""

  sqlstate = "08001"


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
  module = MagicMock(Error=DriverError)
  import_module = postgres.import_module
  monkeypatch.setattr(
    postgres,
    "import_module",
    lambda name: module if name == "adbc_driver_postgresql.dbapi" else import_module(name),
  )
  return module


@pytest.mark.parametrize(
  ("missing_module", "expected_error", "message"),
  [
    ("adbc_driver_postgresql", PostgresSourceError, "uv sync --extra postgres"),
    ("debrief.missing", ModuleNotFoundError, "debrief.missing"),
  ],
)
def test_postgres_reports_only_missing_extras_as_install_errors(
  monkeypatch: pytest.MonkeyPatch,
  missing_module: str,
  expected_error: type[Exception],
  message: str,
) -> None:
  def missing(name: str) -> None:
    raise ModuleNotFoundError(f"No module named {missing_module!r}", name=missing_module)

  monkeypatch.setattr(postgres, "import_module", missing)
  with pytest.raises(expected_error, match=message):
    read_postgres(
      "postgresql://localhost/traces",
      "SELECT 1",
      max_rows=1,
      max_bytes=1024,
      statement_timeout_ms=1000,
    )


def test_query_postgres_names_the_empty_source_file(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  settings = Settings(postgres_uri=SecretStr("postgresql://localhost/traces"))
  monkeypatch.setattr(cli, "get_settings", lambda: settings)
  sql_file = tmp_path / "named.sql"
  sql_file.write_text("  \n", encoding="utf-8")

  result = CliRunner().invoke(cli.app, ["query-postgres", str(sql_file)])

  assert result.exit_code == 2
  assert "Invalid value for source_sql" in result.output


def stream_each_read(cursor: MagicMock, schema: pa.Schema, batches: list[pa.RecordBatch]) -> None:
  type(cursor._results).reader = PropertyMock(
    side_effect=lambda: pa.RecordBatchReader.from_batches(schema, batches)
  )


def open_cursor(driver: MagicMock) -> MagicMock:
  return (
    driver.connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
  )


def test_postgres_preserves_empty_schema_in_read_only_transaction(driver: MagicMock) -> None:
  cursor = open_cursor(driver)
  schema = pa.schema([("run_id", pa.string())])
  cursor._results.reader = pa.RecordBatchReader.from_batches(schema, [])

  table = read_postgres(
    "postgresql://localhost/traces",
    "SELECT run_id FROM spans;",
    max_rows=3,
    max_bytes=1024,
    statement_timeout_ms=1000,
  )

  assert table.schema == schema
  assert table.num_rows == 0
  driver.connect.assert_called_once_with(
    "postgresql://localhost/traces?connect_timeout=5", autocommit=False
  )
  assert cursor.execute.call_args_list == [
    call("SET TRANSACTION READ ONLY"),
    call("SET LOCAL statement_timeout = 1000"),
    call("SELECT * FROM (\nSELECT run_id FROM spans\n) AS debrief_source LIMIT 4"),
  ]


@pytest.mark.parametrize(
  ("max_rows", "max_bytes", "message"),
  [(3, 1024, "exceed 3 rows"), (4, 24, "exceed 24 Arrow bytes")],
)
def test_postgres_checks_cumulative_limits(
  driver: MagicMock, max_rows: int, max_bytes: int, message: str
) -> None:
  cursor = open_cursor(driver)
  batch = pa.record_batch({"attempts": [1, 2]})
  cursor._results.reader = pa.RecordBatchReader.from_batches(batch.schema, [batch, batch])

  with pytest.raises(PostgresSourceError, match=message):
    read_postgres(
      "postgresql://localhost/traces",
      "SELECT attempts FROM spans",
      max_rows=max_rows,
      max_bytes=max_bytes,
      statement_timeout_ms=1000,
    )

  driver.connect.return_value.__exit__.assert_called_once()


def test_postgres_rejects_uri_fragment_before_connecting(driver: MagicMock) -> None:
  with pytest.raises(PostgresSourceError, match="without a fragment"):
    read_postgres(
      "postgresql://localhost/traces#",
      "SELECT 1",
      max_rows=10,
      max_bytes=1024,
      statement_timeout_ms=1000,
    )

  driver.connect.assert_not_called()


def test_postgres_error_omits_driver_details(driver: MagicMock) -> None:
  driver.connect.side_effect = DriverError("user:credential in driver diagnostics")

  with pytest.raises(
    PostgresSourceError, match=r"^PostgreSQL source query failed \(SQLSTATE 08001\)\.$"
  ):
    read_postgres(
      "postgresql://user:credential@localhost/traces",
      "SELECT 1",
      max_rows=10,
      max_bytes=1024,
      statement_timeout_ms=1000,
    )


def test_adbc_exposes_the_driver_reader() -> None:
  # _read_table reads cursor._results.reader. This is the path the pinned driver uses for it.
  assert "self._results.reader" in inspect.getsource(adbc_dbapi.Cursor.fetch_record_batch)
  assert isinstance(inspect.getattr_static(adbc_dbapi._RowIterator, "reader"), property)


def test_postgres_falls_back_to_the_public_reader(driver: MagicMock) -> None:
  cursor = open_cursor(driver)
  cursor._results = None
  schema = pa.schema([("id", pa.int64())])
  cursor.fetch_record_batch.return_value = pa.RecordBatchReader.from_batches(schema, [])

  table = read_postgres(
    "postgresql://localhost/traces",
    "SELECT id FROM spans",
    max_rows=10,
    max_bytes=1024,
    statement_timeout_ms=1000,
  )

  assert table.schema == schema


def test_postgres_reports_sqlstate_of_stream_errors(driver: MagicMock) -> None:
  cursor = open_cursor(driver)
  timeout = DriverError("canceling statement due to statement timeout")
  timeout.sqlstate = "57014"
  cursor._results.reader.__iter__.side_effect = timeout

  with pytest.raises(PostgresSourceError, match="cancelled the source query"):
    read_postgres(
      "postgresql://localhost/traces",
      "SELECT pg_sleep(2)",
      max_rows=10,
      max_bytes=1024,
      statement_timeout_ms=1000,
    )


def test_postgres_closes_reader_on_stream_error(driver: MagicMock) -> None:
  cursor = open_cursor(driver)
  reader = cursor._results.reader
  reader.__iter__.side_effect = OSError("driver diagnostics may contain source data")

  with pytest.raises(PostgresSourceError, match="Could not read PostgreSQL results"):
    read_postgres(
      "postgresql://localhost/traces",
      "SELECT 1",
      max_rows=10,
      max_bytes=1024,
      statement_timeout_ms=1000,
    )

  reader.close.assert_called_once()
  driver.connect.return_value.__exit__.assert_called_once()


def test_query_postgres_cli_runs_ai_sql(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocked_provider_settings: Settings
) -> None:
  settings = mocked_provider_settings.model_copy(
    update={"postgres_uri": SecretStr("postgresql://localhost/traces")}
  )
  source_file = tmp_path / "source.sql"
  source_file.write_text("SELECT run_id, attempts FROM retry_candidates")
  analysis_file = tmp_path / "analysis.sql"
  analysis_file.write_text(
    "SELECT run_id, AI.IF('Evaluate the trace') AS matched FROM candidates WHERE attempts >= 3"
  )
  table = pa.table({"run_id": ["r1", "r2"], "attempts": [3, 1]})
  load = MagicMock(return_value=table)
  monkeypatch.setattr(cli, "get_settings", lambda: settings)
  monkeypatch.setattr(cli, "read_postgres", load)

  result = CliRunner().invoke(
    cli.app, ["query-postgres", str(source_file), str(analysis_file), "--max-rows", "10"]
  )

  assert result.exit_code == 0, result.output
  payload = json.loads(result.output)
  assert payload["rows"] == [{"run_id": "r1", "matched": 1}]
  assert payload["source"]["rows"] == 2
  assert payload["source"]["arrow_bytes"] == table.nbytes
  assert payload["analysis"]["model_calls"] == 1
  load.assert_called_once_with(
    "postgresql://localhost/traces",
    source_file.read_text(),
    max_rows=10,
    max_bytes=16 * 1024 * 1024,
    statement_timeout_ms=30_000,
  )


def test_query_postgres_handles_non_finite_json_result(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  settings = Settings(
    storage_uri=str(tmp_path), postgres_uri=SecretStr("postgresql://localhost/traces")
  )
  source_file = tmp_path / "source.sql"
  source_file.write_text("SELECT 1 AS run_id")
  analysis_file = tmp_path / "analysis.sql"
  analysis_file.write_text("SELECT 1e999 AS score FROM candidates")
  monkeypatch.setattr(cli, "get_settings", lambda: settings)
  monkeypatch.setattr(cli, "read_postgres", lambda *args, **kwargs: pa.table({"run_id": [1]}))

  result = CliRunner().invoke(cli.app, ["query-postgres", str(source_file), str(analysis_file)])

  assert result.exit_code == 1
  assert result.stdout == ""
  assert "non-finite number" in result.stderr


@pytest.mark.parametrize("explain", [False, True])
def test_query_postgres_named_cli(
  driver: MagicMock,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  mocked_provider_settings: Settings,
  explain: bool,
) -> None:
  cursor = open_cursor(driver)
  cursor.fetchall.return_value = [
    ("run_id", False),
    ("exit_code", True),
    ("error_text", False),
    ("unused", False),
  ]
  batch = pa.record_batch(
    {
      "run_id": ["matched", "filtered", "no_evidence"],
      "exit_code": [1, 0, 1],
      "error_text": ["timeout", "completed", None],
    }
  )
  cursor._results.reader = pa.RecordBatchReader.from_batches(
    batch.schema, [] if explain else [batch]
  )
  settings = mocked_provider_settings.model_copy(
    update={
      "postgres_uri": SecretStr("postgresql://localhost/traces"),
      "inference_provider": None if explain else "openai",
    }
  )
  monkeypatch.setattr(cli, "get_settings", lambda: settings)
  sql_file = tmp_path / "analysis.sql"
  sql_file.write_text(
    "SELECT run_id, AI.IF(PROMPT('Is this a timeout? {0}', error_text)) AS matched "
    "FROM pg.public.trace_spans WHERE exit_code <> 0 AND error_text IS NOT NULL",
    encoding="utf-8",
  )
  arguments = ["query-postgres", str(sql_file), "--max-rows", "3"]
  if explain:
    arguments.append("--explain")

  result = CliRunner().invoke(cli.app, arguments)

  assert result.exit_code == 0, result.output
  data = json.loads(result.output)
  source_sql = (
    'SELECT * FROM (\nSELECT "run_id", "exit_code", "error_text" '
    'FROM "public"."trace_spans" WHERE "exit_code" <> 0\n) AS debrief_source LIMIT 4'
  )
  assert cursor.execute.call_args_list[0] == call("SET TRANSACTION READ ONLY")
  assert call('SELECT 1 FROM "public"."trace_spans" LIMIT 0') in cursor.execute.call_args_list
  if explain:
    assert cursor.execute.call_args == call(
      f"SELECT * FROM (\n{source_sql}\n) AS debrief_schema LIMIT 0"
    )
    assert data["explain"]["source_sql"] == source_sql
    assert "trace_spans" in data["explain"]["plan_text"]
  else:
    assert cursor.execute.call_args == call(source_sql)
    assert data["rows"] == [{"run_id": "matched", "matched": 1}]
    assert data["analysis"]["model_calls"] == 1


@pytest.mark.parametrize(
  ("statement", "expected"),
  [
    ("SELECT ';' AS value; -- note;", "SELECT ';' AS value"),
    ("SELECT $$;$$ AS value; /* note */", "SELECT $$;$$ AS value"),
    ("SELECT $$;$$ AS value -- note;", "SELECT $$;$$ AS value -- note;"),
    ("SELECT 42 AS value;; -- note", "SELECT 42 AS value"),
  ],
)
def test_postgres_wraps_source_files_with_trailing_comments(
  driver: MagicMock, statement: str, expected: str
) -> None:
  cursor = open_cursor(driver)
  cursor._results.reader = pa.RecordBatchReader.from_batches(
    pa.schema([("value", pa.string())]), []
  )

  read_postgres(
    "postgresql://localhost/traces",
    statement,
    max_rows=10,
    max_bytes=1024,
    statement_timeout_ms=1000,
  )

  assert cursor.execute.call_args == call(
    f"SELECT * FROM (\n{expected}\n) AS debrief_source LIMIT 11"
  )


def test_retry_example_groups_missing_arguments() -> None:
  example = Path(__file__).resolve().parents[1] / "examples" / "postgres" / "retry-candidates.sql"
  with duckdb.connect() as connection:
    connection.execute(
      "CREATE TABLE trace_spans (run_id INTEGER, seq INTEGER, kind TEXT, tool_name TEXT, "
      "args_json JSON, exit_code INTEGER, error_text TEXT)"
    )
    connection.execute(
      "INSERT INTO trace_spans SELECT 10, seq, 'tool_result', 'lookup', NULL, 1, 'timeout' "
      "FROM range(1, 4) AS attempts(seq)"
    )
    assert connection.execute(example.read_text(encoding="utf-8")).fetchall() == [
      (10, "lookup", 1, 3, 3, "timeout")
    ]


def test_postgres_python_session_collects_join_and_inference(
  driver: MagicMock, mocked_provider_settings: Settings
) -> None:
  cursor = open_cursor(driver)
  cursor.fetchall.side_effect = [
    [("id", True), ("product_id", True), ("rating", True), ("body", False)],
    [("id", True), ("name", False), ("unused", False)],
  ]
  batch = pa.record_batch(
    {
      "debrief_col_0": [9, 10],
      "debrief_col_1": ["Travel bag", "Notebook"],
      "debrief_col_2": [2, 4],
      "debrief_col_3": ["Please refund my purchase.", "I liked it."],
    }
  )
  cursor._results.reader = pa.RecordBatchReader.from_batches(batch.schema, [batch])

  with Session(config=mocked_provider_settings) as session:
    session.attach("shop", Postgres(uri="postgresql://localhost/shop", max_rows=10))
    session.attach("unrelated", Postgres(uri="postgresql://localhost/unrelated"))
    query = session.sql(
      """
      SELECT r.id, p.name
      FROM shop.reviews r
      JOIN shop.products p ON r.product_id = p.id
      WHERE r.rating <= 2
        AND AI.IF(PROMPT('Does the reviewer ask for a refund? {0}', r.body))
      """
    )
    driver.connect.assert_not_called()
    refunds = query.collect()

  assert refunds.to_pylist() == [{"id": 9, "name": "Travel bag"}]
  driver.connect.assert_called_once_with(
    "postgresql://localhost/shop?connect_timeout=5", autocommit=False
  )
  sent = cursor.execute.call_args.args[0]
  assert 'INNER JOIN "public"."products" AS "p" ON "r"."product_id" = "p"."id"' in sent
  assert 'WHERE "r"."rating" <= 2' in sent
  assert "AI.IF" not in sent and "unused" not in sent
  assert sent.endswith("LIMIT 11")
  with pytest.raises(RuntimeError, match="session is closed"):
    query.collect()


async def test_postgres_python_session_preserves_empty_result_columns(
  driver: MagicMock, mocked_provider_settings: Settings
) -> None:
  cursor = open_cursor(driver)
  cursor.fetchall.return_value = [("id", True)]
  cursor._results.reader = pa.RecordBatchReader.from_batches(pa.schema([("id", pa.int32())]), [])
  with Session(config=mocked_provider_settings) as session:
    session.attach("shop", Postgres(uri="postgresql://localhost/shop"))
    query = session.sql("SELECT id FROM shop.reviews")
    result = await query.collect_async()
  assert result.column_names == ["id"]
  assert result.num_rows == 0


async def test_postgres_python_session_explains_without_reading_rows(
  driver: MagicMock, mocked_provider_settings: Settings
) -> None:
  cursor = open_cursor(driver)
  cursor.fetchall.return_value = [("id", True), ("body", False)]
  stream_each_read(cursor, pa.schema([("id", pa.int64()), ("body", pa.string())]), [])
  session = Session(config=mocked_provider_settings)
  session.attach("shop", Postgres(uri="postgresql://localhost/shop", max_rows=5))
  query = session.sql(
    "SELECT id FROM shop.reviews WHERE id > 3 AND AI.IF(PROMPT('Refund? {0}', body))"
  )

  plans = [query.explain(), await query.explain_async()]

  assert plans[0] == plans[1]
  assert plans[0].source_sql.endswith("LIMIT 6")
  assert 'WHERE "id" > 3' in plans[0].source_sql
  assert plans[0].plan_text
  assert cursor.execute.call_args.args[0].endswith("AS debrief_schema LIMIT 0")
  session.close()
  session.close()
  with pytest.raises(RuntimeError, match="session is closed"):
    query.explain()


async def test_postgres_python_session_runs_concurrent_queries(
  driver: MagicMock, mocked_provider_settings: Settings
) -> None:
  cursor = open_cursor(driver)
  cursor.fetchall.return_value = [("id", True)]
  batch = pa.record_batch({"id": [1, 2]})
  stream_each_read(cursor, batch.schema, [batch])
  with Session(config=mocked_provider_settings) as session:
    session.attach("shop", Postgres(uri="postgresql://localhost/shop"))
    query = session.sql("SELECT id FROM shop.reviews")
    results = await asyncio.gather(query.collect_async(), query.collect_async())
  assert [result.to_pylist() for result in results] == [[{"id": 1}, {"id": 2}]] * 2


def test_debrief_exports_the_documented_query_errors() -> None:
  assert debrief.PostgresSourceError is PostgresSourceError
  assert debrief.SQLiteQueryError is SQLiteQueryError
  assert debrief.InferenceError is InferenceError
  assert {"Query", "QueryPlan"} <= set(debrief.__all__)


def test_postgres_attachment_limit_matches_sqlite_input_ceiling() -> None:
  with pytest.raises(PostgresSourceError, match="input bytes"):
    Postgres(uri="postgresql://localhost/traces", max_bytes=MAX_SQL_INPUT_BYTES + 1)
