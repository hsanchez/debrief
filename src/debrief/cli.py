"""Debrief command-line entry point."""

import asyncio
import io
import json
import time
import zipfile
from importlib import import_module
from pathlib import Path
from typing import Annotated, Any, Optional

import httpx
import pyarrow as pa
import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from debrief import dtap, resolvebench, taubench, wildclaw
from debrief.ai_sql.contracts import InferenceError, SQLiteQueryError
from debrief.ai_sql.inference import ProviderExecutor
from debrief.ai_sql.multimodal import encode_blob_rows
from debrief.ai_sql.postgres import (
  POSTGRES_INPUT_TABLE,
  PostgresSourceError,
  read_named_postgres,
  read_postgres,
)
from debrief.ai_sql.sqlite import MAX_SQL_INPUT_BYTES
from debrief.config import get_settings
from debrief.demo_data import seed_demo_dataset
from debrief.importers import import_path_into_store
from debrief.server import create_app
from debrief.store import StoreRegistry

app = typer.Typer(
  name="debrief",
  help="Debrief helps find failure patterns in LLM and agent traces.",
)
console = Console()


@app.command()
def serve(
  host: str = typer.Option("127.0.0.1", help="Bind host"),
  port: int = typer.Option(8420, help="Bind port"),
  storage: Optional[str] = typer.Option(None, help="LanceDB storage root (local path or s3://...)"),
  model: Optional[str] = typer.Option(None, help="Override DEBRIEF_INFERENCE_MODEL"),
) -> None:
  """Start the Debrief web UI and Datasette-style API server."""
  settings = get_settings()
  if storage:
    settings.storage_uri = storage
  if model:
    settings.inference_model = model

  console.print(f"[bold #2456b8]Debrief[/bold #2456b8] serving on http://{host}:{port}")
  console.print(f"  LanceDB storage : {settings.storage_uri}")
  if settings.inference_provider:
    console.print(
      f"  Model inference  {settings.inference_provider} / {settings.inference_model or 'model unset'}"
    )
  else:
    console.print(
      "  Model inference  configure DEBRIEF_INFERENCE_PROVIDER and DEBRIEF_INFERENCE_MODEL"
    )

  settings.host, settings.port = host, port
  fastapi_app = create_app(settings)
  uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


@app.command("import")
def import_cmd(
  path: Path = typer.Argument(
    ..., help="File or directory of dumped traces (JSONL, OTLP, Claude Code, Langfuse, Braintrust)"
  ),
  dataset: str = typer.Option(..., "--dataset", "-d", help="Target dataset slug"),
  fmt: str = typer.Option(
    "auto", "--format", "-f", help="Format: auto|claude_code|otlp|langfuse|braintrust|jsonl"
  ),
  storage: Optional[str] = typer.Option(None, help="LanceDB storage root"),
  no_scrub: bool = typer.Option(False, "--no-scrub", help="Disable secret redaction on import"),
) -> None:
  """Batch-import dumped trace files into a LanceDB dataset."""
  settings = get_settings()
  if storage:
    settings.storage_uri = storage
  reg = StoreRegistry(settings.storage_uri)
  ds = reg.create_dataset(dataset)
  result = import_path_into_store(ds, path, fmt=fmt, scrub_secrets=not no_scrub)
  console.print(f"Imported into [bold]{dataset}[/bold]: {result}")


@app.command()
def demo(
  dataset: str = typer.Option("tau2bench", help="Demo dataset slug"),
  source: str = typer.Option(
    "tau2bench",
    help="Demo source: 'tau2bench' (τ²-bench Airline/Retail/Telecom), 'taubench' (τ-bench v1), 'dtap', 'resolvebench', or 'wildclawbench'",
  ),
  runs: str = typer.Option(
    "gpt-5,claude-4.5-sonnet-thinking-off,gemini-2.5-pro-thinking-on",
    help="Comma-separated models/runs (or 'all')",
  ),
  tasks: int = typer.Option(0, help="Max tasks per domain (0 = all shared tasks)"),
  offline_synthetic: bool = typer.Option(
    False, help="Seed offline synthetic traces instead of downloading from HF"
  ),
  host: str = typer.Option("127.0.0.1", help="Bind host"),
  port: int = typer.Option(8420, help="Bind port"),
  storage: Optional[str] = typer.Option(None, help="LanceDB storage root"),
  model: Optional[str] = typer.Option(None, help="Override DEBRIEF_INFERENCE_MODEL"),
  seed_only: bool = typer.Option(False, help="Import demo data and exit without starting server"),
) -> None:
  """Load real multi-domain customer-service agent trajectories (τ²-bench) and launch Debrief."""
  settings = get_settings()
  if storage:
    settings.storage_uri = storage
  reg = StoreRegistry(settings.storage_uri)
  ds = reg.create_dataset(dataset)
  src = source.strip().lower()
  if offline_synthetic:
    result = asyncio.run(seed_demo_dataset(ds))
    console.print(
      f"Seeded offline demo dataset [bold]{dataset}[/bold]: {result['imported_traces']} traces, {result['imported_spans']} spans."
    )
  elif src in ("tau2bench", "tau2-bench", "tau2", "taubench", "tau-bench", "tau"):
    bench = "tau-bench" if src in ("taubench", "tau-bench", "tau") else "tau2-bench"
    chosen_models = (
      list(taubench.MODEL_DISPLAY_NAMES.keys())
      if runs.strip().lower() == "all"
      else (
        [r.strip() for r in runs.split(",") if r.strip()]
        if runs.strip()
        else taubench.DEFAULT_MODELS
      )
    )
    console.print(
      f"Downloading real multi-turn agent trajectories from [bold]AgentSuite/{bench}-trajectories[/bold] "
      f"({len(chosen_models)} models: {', '.join(chosen_models)})…"
    )
    result = asyncio.run(
      taubench.import_taubench(
        ds,
        models=chosen_models,
        benchmark=bench,
        max_tasks_per_domain=tasks if tasks > 0 else None,
      )
    )
    console.print(
      f"Imported into [bold]{dataset}[/bold]: {result['imported_traces']} traces "
      f"({result['shared_tasks']} shared tasks), {result['imported_spans']} spans "
      f"(skipped {result['skipped_duplicates']} duplicates)."
    )
  elif src == "dtap":
    chosen_models = (
      list(dtap.MODEL_DISPLAY_NAMES.keys())
      if runs.strip().lower() == "all"
      else (
        [r.strip() for r in runs.split(",") if r.strip() in dtap.MODEL_DISPLAY_NAMES]
        or dtap.DEFAULT_MODELS
      )
    )
    console.print(
      f"Downloading real red-teaming & safety trajectories from [bold]AI-Secure/DTap-Bench-Agent-Trajectories[/bold] "
      f"({len(chosen_models)} models across Finance, Medical, Legal, Workflow, CRM)…"
    )
    result = asyncio.run(dtap.import_dtap(ds, models=chosen_models))
    console.print(
      f"Imported into [bold]{dataset}[/bold]: {result['imported_traces']} traces, "
      f"{result['imported_spans']} spans (skipped {result['skipped_duplicates']} duplicates)."
    )
  elif src == "wildclawbench":
    chosen = (
      wildclaw.AVAILABLE_RUNS
      if runs.strip().lower() == "all"
      else (
        [r.strip() for r in runs.split(",") if r.strip()]
        if "openclaw-" in runs
        else wildclaw.DEFAULT_RUNS
      )
    )
    max_t = tasks if tasks > 0 else 100
    console.print(
      f"Downloading real trajectories from [bold]internlm/WildClawBench-Trajectories[/bold] "
      f"({len(chosen)} models × {max_t} tasks)…"
    )
    result = asyncio.run(wildclaw.import_wildclawbench(ds, runs=chosen, max_tasks_per_run=max_t))
    console.print(
      f"Imported into [bold]{dataset}[/bold]: {result['imported_traces']} traces, "
      f"{result['imported_spans']} spans (skipped {result['skipped_duplicates']} duplicates)."
    )
  else:
    chosen_models = (
      list(resolvebench.MODEL_DISPLAY_NAMES.keys())
      if runs.strip().lower() == "all"
      else (
        [r.strip() for r in runs.split(",") if r.strip() in resolvebench.MODEL_DISPLAY_NAMES]
        or list(resolvebench.MODEL_DISPLAY_NAMES.keys())
      )
    )
    max_t = tasks if tasks > 0 else 100
    console.print(
      f"Downloading real customer-support trajectories from [bold]Hubble42/ResolveBench[/bold] "
      f"({len(chosen_models)} models × {max_t} tasks)…"
    )
    result = asyncio.run(
      resolvebench.import_resolvebench(ds, models=chosen_models, trials=[1], max_tasks=max_t)
    )
    console.print(
      f"Imported into [bold]{dataset}[/bold]: {result['imported_traces']} traces, "
      f"{result['imported_spans']} spans (skipped {result['skipped_duplicates']} duplicates)."
    )
  if not seed_only:
    serve(host=host, port=port, storage=settings.storage_uri, model=model)


def _read_analysis_sql(path: Path, param_hint: str = "analysis_sql") -> str:
  sql = path.read_text(encoding="utf-8")
  if not sql.strip():
    raise typer.BadParameter("Provide a SQLite AI-SQL query.", param_hint=param_hint)
  return sql


async def _collect_sql(
  executor: ProviderExecutor,
  sql: str,
  tables: dict[str, pa.Table],
  *,
  sqlite_source: Path | None = None,
) -> dict[str, Any]:
  rows: list[dict[str, Any]] = []
  metrics: dict[str, Any] = {}
  async for batch, metrics in executor.execute_stream(
    query_id="cli-sql", sql=sql, tables=tables, sqlite_source=sqlite_source
  ):
    rows.extend(encode_blob_rows(batch))
  return {"analysis": metrics, "rows": rows}


def _echo_sql_result(result: dict[str, Any]) -> None:
  try:
    output = json.dumps(result, allow_nan=False)
  except ValueError:
    raise SQLiteQueryError(
      "Analysis returned a non-finite number. Cast it to text or return SQL NULL."
    ) from None
  typer.echo(output)


@app.command("query-sqlite")
def query_sqlite(
  database: Annotated[
    Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="Existing SQLite file.")
  ],
  analysis_sql: Annotated[
    Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="SQLite AI-SQL file.")
  ],
  explain: Annotated[
    bool, typer.Option(help="Show the SQLite plan without running inference.")
  ] = False,
) -> None:
  """Query an existing SQLite file through the read-only local schema."""
  try:
    analysis = _read_analysis_sql(analysis_sql)
    executor = ProviderExecutor(get_settings())
    if explain:
      plan = executor.explain(analysis, {}, sqlite_source=database)
      _echo_sql_result({"engine": "sqlite", "explain": {"plan_text": plan.plan_text}})
      return
    result = asyncio.run(_collect_sql(executor, analysis, {}, sqlite_source=database))
    _echo_sql_result(result)
  except (OSError, UnicodeError, InferenceError, SQLiteQueryError) as error:
    typer.echo(str(error), err=True)
    raise typer.Exit(code=1) from None


@app.command("query-postgres")
def query_postgres(
  source_sql: Annotated[
    Path,
    typer.Argument(
      exists=True, dir_okay=False, readable=True, help="Named AI-SQL or PostgreSQL SELECT file."
    ),
  ],
  analysis_sql: Annotated[
    Path | None,
    typer.Argument(
      exists=True,
      dir_okay=False,
      readable=True,
      help="SQLite AI-SQL file for a separate PostgreSQL SELECT.",
    ),
  ] = None,
  max_rows: Annotated[
    int, typer.Option(min=1, max=10_000, help="Maximum PostgreSQL result rows.")
  ] = 1000,
  max_input_mib: Annotated[
    int,
    typer.Option(min=1, max=MAX_SQL_INPUT_BYTES // (1024 * 1024), help="Maximum Arrow input MiB."),
  ] = 16,
  source_timeout: Annotated[
    int, typer.Option(min=1, max=600, help="PostgreSQL statement timeout in seconds.")
  ] = 30,
  explain: Annotated[
    bool, typer.Option(help="Show the source SQL and SQLite plan for a one-file query.")
  ] = False,
) -> None:
  """Run AI-SQL against PostgreSQL using a named table or a separate source SELECT."""
  settings = get_settings()
  if settings.postgres_uri is None:
    raise typer.BadParameter("Set DEBRIEF_POSTGRES_URI to a read-only PostgreSQL connection URI.")

  if explain and analysis_sql is not None:
    raise typer.BadParameter("--explain takes a single AI-SQL file with a named PostgreSQL table.")

  try:
    executor = ProviderExecutor(settings)
    uri = settings.postgres_uri.get_secret_value()
    max_bytes = max_input_mib * 1024 * 1024
    timeout_ms = source_timeout * 1000
    started = time.monotonic()
    if analysis_sql is None:
      scan = read_named_postgres(
        uri,
        _read_analysis_sql(source_sql, param_hint="source_sql"),
        max_rows=max_rows,
        max_bytes=max_bytes,
        statement_timeout_ms=timeout_ms,
        explain=explain,
      )
      analysis, candidates = scan.analysis_sql, scan.table
      tables = {POSTGRES_INPUT_TABLE: candidates}
      if explain:
        plan = executor.explain(analysis, tables)
        _echo_sql_result({"explain": {"source_sql": scan.source_sql, "plan_text": plan.plan_text}})
        return
    else:
      analysis = _read_analysis_sql(analysis_sql)
      candidates = read_postgres(
        uri,
        source_sql.read_text(encoding="utf-8"),
        max_rows=max_rows,
        max_bytes=max_bytes,
        statement_timeout_ms=timeout_ms,
      )
      tables = {"candidates": candidates}
    source_metrics = {
      "rows": candidates.num_rows,
      "arrow_bytes": candidates.nbytes,
      "wall_s": round(time.monotonic() - started, 3),
    }

    result = asyncio.run(_collect_sql(executor, analysis, tables))
    _echo_sql_result({"source": source_metrics, **result})
  except (OSError, UnicodeError, PostgresSourceError, InferenceError, SQLiteQueryError) as error:
    typer.echo(str(error), err=True)
    raise typer.Exit(code=1) from None


@app.command("datasets")
def list_datasets_cmd(
  storage: Optional[str] = typer.Option(None, help="LanceDB storage root"),
) -> None:
  """List LanceDB datasets in the storage root."""
  settings = get_settings()
  if storage:
    settings.storage_uri = storage
  reg = StoreRegistry(settings.storage_uri)
  tbl = Table(title="Debrief Datasets")
  tbl.add_column("Dataset")
  tbl.add_column("Traces", justify="right")
  tbl.add_column("Notes", justify="right")
  tbl.add_column("Axial Codes", justify="right")
  for item in reg.list_datasets():
    tbl.add_row(
      item["slug"], str(item["trace_count"]), str(item["note_count"]), str(item["axial_code_count"])
    )
  console.print(tbl)


@app.command("push")
def push_cmd(
  path: Path = typer.Argument(
    ...,
    help="Local file or folder (~/.claude/projects/..., ~/.codex/sessions/..., ~/.cursor/..., ~/.gemini/antigravity/...)",
  ),
  url: str = typer.Option(..., "--url", "-u", help="Target Debrief app URL"),
  dataset: str = typer.Option(..., "--dataset", "-d", help="Target dataset slug"),
  no_scrub: bool = typer.Option(False, "--no-scrub", help="Disable secret redaction"),
) -> None:
  """Package local agent trace files/folders and upload them to a live Debrief web viewer."""
  p = path.expanduser()
  if not p.exists():
    console.print(f"[red]Path not found:[/red] {p}")
    raise typer.Exit(code=1)

  token = get_settings().api_token
  headers = {"Authorization": f"Bearer {token}"} if token else {}
  endpoint = (
    f"{url.rstrip('/')}/api/v1/datasets/{dataset}/import?scrub_secrets={str(not no_scrub).lower()}"
  )
  if p.is_dir():
    buf = io.BytesIO()
    count = 0
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
      for f in sorted(p.rglob("*")):
        if f.is_file() and f.suffix.lower() in (".jsonl", ".json", ".txt"):
          zf.write(f, arcname=str(f.relative_to(p)))
          count += 1
    if count == 0:
      console.print("[yellow]No .jsonl/.json/.txt trace files found.[/yellow]")
      raise typer.Exit(code=1)
    resp = httpx.post(
      endpoint,
      files={"files": (f"{p.name}.zip", buf.getvalue(), "application/zip")},
      headers=headers,
      timeout=120,
    )
  else:
    resp = httpx.post(
      endpoint, files={"files": (p.name, p.read_bytes())}, headers=headers, timeout=120
    )

  resp.raise_for_status()
  console.print(f"Uploaded to [bold]{dataset}[/bold] at {url}: {resp.json()}")


@app.command()
def mcp() -> None:
  """Run the Debrief MCP server over stdio (used by the Claude Code plugin)."""
  # The MCP server initializes storage when it loads.
  import_module("debrief.mcp_server").main()


if __name__ == "__main__":
  app()
