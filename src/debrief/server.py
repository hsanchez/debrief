"""FastAPI server for Debrief: Datasette-style .json/.csv/.jsonl/.parquet URLs + SSE + SPA."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import secrets
from collections.abc import AsyncIterator, Callable, Coroutine
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from filelock import Timeout as FileLockTimeout
from sse_starlette.sse import EventSourceResponse
from starlette.middleware.base import RequestResponseEndpoint

from debrief.agent import (
  ClaudeCodeAgentRunner,
  build_charts_payload,
  propose_axial_codes_with_agent,
)
from debrief.ai_sql.contracts import InferenceError, InferenceUnavailableError, SQLiteQueryError
from debrief.ai_sql.inference import ProviderExecutor
from debrief.ai_sql.multimodal import encode_blob_rows
from debrief.ai_sql.sqlite import is_ai_sql
from debrief.config import Settings, get_settings
from debrief.demo_data import seed_demo_dataset
from debrief.importers import import_text_into_store, import_zip_bytes_into_store
from debrief.loop import ErrorAnalysisLoop, EventBus, compute_structural_divergence
from debrief.mosaic import MosaicDuckDBPool
from debrief.schemas import (
  AgentChatRequest,
  ClassificationRequest,
  CreateAnnotationRequest,
  CreateAxialCodeRequest,
  CreateDatasetRequest,
  ImportWildClawRequest,
  MergeAxialCodesRequest,
  PinChartRequest,
  ReviewCodesRequest,
  SqlRequest,
  StartRunRequest,
  UiFocusRequest,
  UpdateAnnotationRequest,
  UpdateAxialCodeRequest,
)
from debrief.store import DatasetStore, StoreRegistry
from debrief.wildclaw import import_wildclawbench

logger = logging.getLogger(__name__)


async def _run_limited[Result](
  limit: asyncio.Lock | asyncio.Semaphore,
  operation: Callable[[], Coroutine[Any, Any, Result]],
) -> Result:
  async with limit:
    task = asyncio.create_task(operation())
    try:
      return await asyncio.shield(task)
    except asyncio.CancelledError:
      # A cancelled request can still have an active worker or an upload file in use.
      while not task.done():
        try:
          await asyncio.wait((task,))
        except asyncio.CancelledError:
          continue
      if not task.cancelled() and (error := task.exception()) is not None:
        logger.warning("Operation failed after its request was cancelled", exc_info=error)
      raise


def _serialize_rows(
  rows: list[dict[str, Any]], fmt: str, envelope: dict[str, Any] | None = None
) -> Response:
  if fmt == "json":
    return JSONResponse(envelope if envelope is not None else {"rows": rows})

  if fmt == "jsonl":
    body = "\n".join(json.dumps(r, default=str) for r in rows)
    return Response(content=body, media_type="application/x-ndjson")

  if fmt == "csv":
    buf = io.StringIO()
    if rows:
      flat_rows = []
      for r in rows:
        flat = {}
        for k, v in r.items():
          if isinstance(v, (dict, list)):
            flat[k] = json.dumps(v, default=str)
          else:
            flat[k] = v
        flat_rows.append(flat)
      writer = csv.DictWriter(buf, fieldnames=list(flat_rows[0].keys()))
      writer.writeheader()
      writer.writerows(flat_rows)
    return Response(
      content=buf.getvalue(),
      media_type="text/csv; charset=utf-8",
      headers={"Content-Disposition": "inline; filename=export.csv"},
    )

  if fmt == "parquet":
    flat_rows = [
      {k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for k, v in r.items()}
      for r in rows
    ]
    tbl = pa.Table.from_pylist(flat_rows) if flat_rows else pa.table({})
    sink = io.BytesIO()
    pq.write_table(tbl, sink)
    return Response(
      content=sink.getvalue(),
      media_type="application/vnd.apache.parquet",
      headers={"Content-Disposition": "attachment; filename=export.parquet"},
    )

  raise HTTPException(status_code=400, detail=f"Unsupported format: {fmt}")


def _split_suffix(segment: str) -> tuple[str, str | None]:
  for ext in (".json", ".csv", ".jsonl", ".parquet"):
    if segment.endswith(ext):
      return segment[: -len(ext)], ext[1:]
  return segment, None


def create_app(settings: Settings | None = None) -> FastAPI:
  active_settings = settings or get_settings()
  registry = StoreRegistry(active_settings.storage_uri)
  bus = EventBus()
  inference = ProviderExecutor(active_settings)
  loop = ErrorAnalysisLoop(active_settings, inference, bus)
  agent = ClaudeCodeAgentRunner(active_settings, loop)
  mosaic_pool = MosaicDuckDBPool()
  query_slot = asyncio.Lock()
  import_slots = asyncio.Semaphore(2)

  app = FastAPI(title="Debrief", version="0.1.0")
  app.state.settings = active_settings
  app.state.registry = registry
  app.state.bus = bus
  app.state.executor = inference
  app.state.loop = loop
  app.state.agent = agent

  app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
  )

  loopback_hosts = {"localhost", "127.0.0.1", "::1"}
  local_bind = active_settings.host in loopback_hosts

  def api_rejection(request: Request) -> Response | None:
    origin = request.headers.get("origin")
    fetch_site = request.headers.get("sec-fetch-site")
    own_origin = f"{request.url.scheme}://{request.url.netloc}"
    if (
      fetch_site in {"cross-site", "same-site"}
      or (origin is not None and origin != own_origin)
      or ((origin or fetch_site) and local_bind and request.url.hostname not in loopback_hosts)
    ):
      return JSONResponse(status_code=403, content={"detail": "Cross-origin Debrief API request."})
    if not local_bind or active_settings.api_token:
      supplied = request.headers.get("authorization", "")
      if not active_settings.api_token or not secrets.compare_digest(
        supplied.encode(), f"Bearer {active_settings.api_token}".encode()
      ):
        return JSONResponse(
          status_code=401, content={"detail": "Valid Debrief API token required."}
        )
    return None

  if active_settings.inference_provider:

    @app.middleware("http")
    async def protect_provider_api(
      request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
      path = request.url.path
      if path == "/d" or path.startswith(("/api/", "/d/", "/d.")):
        rejection = api_rejection(request)
        if rejection is not None:
          return rejection
      return await call_next(request)

  @app.exception_handler(InferenceUnavailableError)
  async def inference_unavailable_handler(
    _request: Request, exc: InferenceUnavailableError
  ) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})

  @app.exception_handler(InferenceError)
  async def inference_error_handler(_request: Request, exc: InferenceError) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": str(exc)})

  @app.exception_handler(SQLiteQueryError)
  async def sqlite_error_handler(_request: Request, exc: SQLiteQueryError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})

  @app.exception_handler(FileLockTimeout)
  async def import_lock_timeout(_request: Request, _exc: FileLockTimeout) -> JSONResponse:
    return JSONResponse(
      status_code=503, content={"detail": "The dataset is busy importing traces."}
    )

  @app.get("/api/health")
  async def health() -> dict[str, Any]:
    return {
      "status": "ok",
      "storage_uri": active_settings.storage_uri,
      "backend": "sqlite" if active_settings.inference_provider else "datafusion",
      "inference_ready": inference.is_available,
      "inference_provider": active_settings.inference_provider,
      "inference_model": active_settings.inference_model,
    }

  # Store calls block on disk I/O. FastAPI runs plain `def` handlers in a worker thread, and
  # async handlers open datasets through this helper, so one slow read cannot stall the event loop.
  async def open_dataset(slug: str) -> DatasetStore:
    return await asyncio.to_thread(registry.get_dataset, slug)

  # -----------------------------------------------------------------------
  # Datasette-style Read URLs (/d, /d/{dataset}/traces[.json|.csv|.jsonl|.parquet], ...)
  # -----------------------------------------------------------------------

  @app.get("/d")
  @app.get("/d.{fmt}")
  def list_datasets_view(fmt: str = "json") -> Response:
    datasets = registry.list_datasets()
    return _serialize_rows(datasets, fmt, {"datasets": datasets})

  @app.get("/d/{dataset}/traces")
  @app.get("/d/{dataset}/traces.{fmt}")
  def traces_view(
    dataset: str,
    fmt: str = "json",
    outcome: str | None = None,
    model: str | None = None,
    axial_code: str | None = None,
    open_code_state: str | None = None,
    review_status: str | None = None,
    q: str | None = None,
    sort: str = "ingested_at_desc",
    limit: int = Query(default=100, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
  ) -> Response:
    ds = registry.get_dataset(dataset)
    result = ds.query_traces(
      outcome=outcome,
      model=model,
      axial_code=axial_code,
      open_code_state=open_code_state,
      review_status=review_status,
      q=q,
      sort=sort,
      limit=limit,
      offset=offset,
    )
    base = f"/d/{dataset}/traces"
    result["formats"] = {
      "json": f"{base}.json",
      "csv": f"{base}.csv",
      "jsonl": f"{base}.jsonl",
      "parquet": f"{base}.parquet",
    }
    return _serialize_rows(result["rows"], fmt, result)

  @app.get("/d/{dataset}/traces/{trace_id_maybe_ext}")
  def trace_detail_view(dataset: str, trace_id_maybe_ext: str) -> Response:
    trace_id, ext = _split_suffix(trace_id_maybe_ext)
    ds = registry.get_dataset(dataset)
    detail = ds.get_trace_detail(trace_id)
    if detail is None:
      raise HTTPException(status_code=404, detail=f"Trace not found: {trace_id}")
    return _serialize_rows([detail], ext or "json", detail)

  @app.get("/d/{dataset}/compare/{left_id}/{right_id_maybe_ext}")
  def compare_traces_view(dataset: str, left_id: str, right_id_maybe_ext: str) -> Response:
    right_id, ext = _split_suffix(right_id_maybe_ext)
    ds = registry.get_dataset(dataset)
    left = ds.get_trace_detail(left_id)
    right = ds.get_trace_detail(right_id)
    if not left or not right:
      raise HTTPException(status_code=404, detail="One or both traces not found")
    div_turn = compute_structural_divergence(left, right)
    saved_cmp = ds.get_comparison(left_id, right_id)
    payload = {
      "dataset": dataset,
      "left": left,
      "right": right,
      "structural_div_turn": div_turn,
      "semantic_divergence": saved_cmp["divergence_summary"] if saved_cmp else None,
      "semantic_div_turn": saved_cmp["semantic_div_turn"] if saved_cmp else div_turn,
    }
    return _serialize_rows([payload], ext or "json", payload)

  @app.get("/d/{dataset}/axial-codes")
  @app.get("/d/{dataset}/axial-codes.{fmt}")
  def axial_codes_view(dataset: str, fmt: str = "json") -> Response:
    ds = registry.get_dataset(dataset)
    items = ds.list_axial_codes()
    return _serialize_rows(items, fmt, {"dataset": dataset, "axial_codes": items})

  @app.get("/d/{dataset}/open-codes")
  @app.get("/d/{dataset}/open-codes.{fmt}")
  def open_codes_view(dataset: str, fmt: str = "json") -> Response:
    ds = registry.get_dataset(dataset)
    items = ds.list_active_open_codes()
    return _serialize_rows(items, fmt, {"dataset": dataset, "open_codes": items})

  @app.get("/d/{dataset}/annotations")
  @app.get("/d/{dataset}/annotations.{fmt}")
  def annotations_view(dataset: str, fmt: str = "json", trace_id: str | None = None) -> Response:
    ds = registry.get_dataset(dataset)
    items = ds.list_annotations(trace_id=trace_id)
    return _serialize_rows(items, fmt, {"dataset": dataset, "annotations": items})

  @app.get("/d/{dataset}/runs")
  @app.get("/d/{dataset}/runs.{fmt}")
  def runs_view(dataset: str, fmt: str = "json") -> Response:
    ds = registry.get_dataset(dataset)
    items = ds.list_runs()
    return _serialize_rows(items, fmt, {"dataset": dataset, "runs": items})

  @app.get("/d/{dataset}/charts")
  @app.get("/d/{dataset}/charts.{fmt}")
  def charts_view(dataset: str, fmt: str = "json") -> Response:
    ds = registry.get_dataset(dataset)
    payload = build_charts_payload(ds)
    return _serialize_rows(list(payload["charts"].values()), fmt, payload)

  @app.get("/d/{dataset}/sql")
  @app.get("/d/{dataset}/sql.{fmt}")
  async def sql_get_view(
    dataset: str, sql: str, request: Request, fmt: str = "json", dry_run: bool = False
  ) -> Response:
    ai_sql = is_ai_sql(sql)
    if ai_sql and not active_settings.inference_provider:
      rejection = api_rejection(request)
      if rejection is not None:
        return rejection
    if active_settings.inference_provider or ai_sql:
      ds = await open_dataset(dataset)
      tables = await asyncio.to_thread(inference.query_tables, ds, sql)
      if dry_run:
        explain = inference.explain(sql, tables)
        return JSONResponse({"engine": "sqlite", "explain": explain.__dict__, "rows": []})
      rows: list[dict[str, Any]] = []
      metrics: dict[str, Any] = {}
      async for batch, metrics in inference.execute_stream(
        query_id=f"{dataset}:sql:{secrets.token_hex(8)}",
        sql=sql,
        tables=tables,
      ):
        rows.extend(batch)
      if fmt in {"json", "jsonl", "csv"}:
        rows = encode_blob_rows(rows)
      return _serialize_rows(
        rows,
        fmt,
        {
          "engine": "sqlite",
          "columns": metrics.get("columns", list(rows[0]) if rows else []),
          "metrics": metrics,
          "rows": rows,
        },
      )

    def execute_datafusion_query() -> Response:
      ds = registry.get_dataset(dataset)
      try:
        cols, rows = ds.execute_datafusion_sql(
          sql, inference_labels=inference.labels_for_sql(dataset, sql)
        )
      except Exception as exc:
        raise HTTPException(status_code=400, detail=f"SQL error: {exc}") from exc
      return _serialize_rows(rows, fmt, {"engine": "datafusion", "columns": cols, "rows": rows})

    return await _run_limited(query_slot, lambda: asyncio.to_thread(execute_datafusion_query))

  @app.post("/api/v1/datasets/{dataset}/sql")
  async def sql_post_view(dataset: str, body: SqlRequest, request: Request) -> Response:
    return await sql_get_view(
      dataset=dataset, sql=body.sql, request=request, fmt="json", dry_run=body.dry_run
    )

  @app.post("/api/v1/datasets/{dataset}/classify")
  async def classify(dataset: str, body: ClassificationRequest) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    try:
      return await inference.classify(ds, body)
    except ValueError as exc:
      raise HTTPException(status_code=400, detail=str(exc)) from exc

  # -----------------------------------------------------------------------
  # Mutations & Streaming API (/api/v1/...)
  # -----------------------------------------------------------------------

  @app.post("/api/v1/datasets")
  def create_dataset(body: CreateDatasetRequest) -> dict[str, Any]:
    ds = registry.create_dataset(body.slug)
    return {"slug": ds.slug, "url": f"/d/{ds.slug}/traces"}

  @app.post("/api/v1/datasets/{dataset}/seed-demo")
  async def seed_demo(dataset: str) -> dict[str, Any]:
    async def seed() -> dict[str, Any]:
      ds = await asyncio.to_thread(registry.create_dataset, dataset)
      return await seed_demo_dataset(ds)

    return await _run_limited(import_slots, seed)

  @app.post("/api/v1/datasets/{dataset}/import-wildclaw")
  async def import_wildclaw(
    dataset: str, body: ImportWildClawRequest | None = None
  ) -> dict[str, Any]:
    req_body = body or ImportWildClawRequest()

    async def import_benchmark() -> dict[str, Any]:
      ds = await asyncio.to_thread(registry.create_dataset, dataset)
      result = await import_wildclawbench(
        ds, runs=req_body.runs, max_tasks_per_run=req_body.max_tasks_per_run
      )
      bus.publish(dataset, "traces_imported", result)
      return result

    return await _run_limited(import_slots, import_benchmark)

  @app.post("/api/v1/datasets/{dataset}/import")
  async def import_traces(
    dataset: str,
    request: Request,
    file: UploadFile | None = File(default=None),
    files: list[UploadFile] | None = File(default=None),
    fmt: str = Query(default="auto"),
    scrub_secrets: bool = Query(default=True),
  ) -> dict[str, Any]:
    async def import_uploads() -> dict[str, Any]:
      ds = await asyncio.to_thread(registry.create_dataset, dataset)

      def import_payload(payload: bytes, filename: str) -> dict[str, Any]:
        if filename.lower().endswith(".zip"):
          return import_zip_bytes_into_store(ds, payload, fmt=fmt, scrub_secrets=scrub_secrets)
        return import_text_into_store(
          ds,
          payload.decode("utf-8", errors="replace"),
          fmt=fmt,
          source_name=filename,
          scrub_secrets=scrub_secrets,
        )

      uploads = list(files or ())
      if file is not None:
        uploads.append(file)
      if not uploads:
        payload = await request.body()
        result = await asyncio.to_thread(import_payload, payload, "payload.jsonl")
        bus.publish(dataset, "traces_imported", result)
        return result

      summary: dict[str, Any] = {
        "files_processed": 0,
        "formats": [],
        "imported_traces": 0,
        "skipped_duplicates": 0,
        "imported_spans": 0,
      }
      formats_seen: set[str] = set()
      try:
        for upload in uploads:
          payload = await upload.read()
          result = await asyncio.to_thread(
            import_payload, payload, upload.filename or "upload.jsonl"
          )
          if "formats" in result:
            formats_seen.update(result["formats"])
          elif result["imported_traces"] or result["skipped_duplicates"]:
            formats_seen.add(result["format"])
          summary["files_processed"] += 1
          summary["imported_traces"] += result["imported_traces"]
          summary["skipped_duplicates"] += result["skipped_duplicates"]
          summary["imported_spans"] += result["imported_spans"]
      finally:
        if summary["files_processed"]:
          summary["formats"] = sorted(formats_seen)
          bus.publish(dataset, "traces_imported", summary)
      return summary

    return await _run_limited(import_slots, import_uploads)

  @app.post("/api/v1/datasets/{dataset}/traces/{trace_id}/view")
  async def record_trace_view(dataset: str, trace_id: str) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    return await ds.record_human_view(trace_id)

  @app.post("/api/v1/datasets/{dataset}/codes/review")
  async def review_open_codes(dataset: str, body: ReviewCodesRequest) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    result = await ds.review_open_codes(
      trace_ids=body.trace_ids, raw_code=body.raw_code, status=body.status
    )
    bus.publish(dataset, "codes_reviewed", result)
    return result

  @app.delete("/api/v1/datasets/{dataset}/open-codes")
  async def clear_open_codes(dataset: str, only_ai_drafts: bool = False) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    result = await ds.clear_open_codes(only_ai_drafts=only_ai_drafts)
    bus.publish(dataset, "codes_reviewed", result)
    return result

  @app.post("/api/v1/datasets/{dataset}/annotations")
  async def create_annotation(dataset: str, body: CreateAnnotationRequest) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    ann = await ds.add_annotation(body.model_dump())
    bus.publish(dataset, "annotation_added", ann)
    if body.trigger_rerun and body.is_exemplar:
      loop.schedule_open_coding_after_note_change(ds)
    return ann

  @app.patch("/api/v1/datasets/{dataset}/annotations/{annotation_id}")
  async def update_annotation(
    dataset: str, annotation_id: str, body: UpdateAnnotationRequest
  ) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    updated = await ds.update_annotation(annotation_id, body.model_dump(exclude_none=True))
    if not updated:
      raise HTTPException(status_code=404, detail="Annotation not found")
    bus.publish(dataset, "annotation_updated", updated)
    loop.schedule_open_coding_after_note_change(ds)
    return updated

  @app.delete("/api/v1/datasets/{dataset}/annotations/{annotation_id}")
  async def delete_annotation(dataset: str, annotation_id: str) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    ok = await ds.delete_annotation(annotation_id)
    if not ok:
      raise HTTPException(status_code=404, detail="Annotation not found")
    bus.publish(dataset, "annotation_deleted", {"annotation_id": annotation_id})
    loop.schedule_open_coding_after_note_change(ds)
    return {"deleted": True, "annotation_id": annotation_id}

  @app.get("/api/v1/datasets/{dataset}/prompt-preview")
  def prompt_preview(dataset: str, include_explain: bool = False) -> dict[str, Any]:
    ds = registry.get_dataset(dataset)
    return loop.preview_open_coding(ds, include_explain=include_explain)

  @app.post("/api/v1/datasets/{dataset}/runs")
  async def start_run(dataset: str, body: StartRunRequest) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    if body.run_type in ("open_code_uncoded", "open_code_refresh"):
      mode = "uncoded_first" if body.run_type == "open_code_uncoded" else "refresh_all"
      return await loop.start_open_coding_run(ds, mode=mode, limit=body.limit, dry_run=body.dry_run)
    if body.run_type == "axial_apply":
      return await loop.apply_axial_codes(ds)
    if body.run_type == "divergence":
      return await loop.run_semantic_divergence(ds)
    raise HTTPException(status_code=400, detail=f"Unsupported run_type: {body.run_type}")

  @app.get("/api/v1/datasets/{dataset}/runs/active")
  async def get_active_run(dataset: str) -> dict[str, Any]:
    return {"active_run": loop.get_active_run(dataset)}

  @app.post("/api/v1/datasets/{dataset}/runs/cancel")
  async def cancel_run(dataset: str) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    cancelled = await loop.cancel_active_run(ds)
    return {"cancelled_query_id": cancelled}

  @app.get("/api/v1/datasets/{dataset}/events")
  async def dataset_events(dataset: str, request: Request) -> EventSourceResponse:
    queue = bus.subscribe(dataset)

    async def _gen() -> AsyncIterator[dict[str, str]]:
      try:
        yield {"event": "connected", "data": json.dumps({"dataset": dataset})}
        while True:
          if await request.is_disconnected():
            break
          try:
            msg = await asyncio.wait_for(queue.get(), timeout=15.0)
            yield {"event": msg["event"], "data": json.dumps(msg["data"], default=str)}
          except asyncio.TimeoutError:
            yield {"event": "ping", "data": "{}"}
      finally:
        bus.unsubscribe(dataset, queue)

    return EventSourceResponse(_gen())

  @app.post("/api/v1/datasets/{dataset}/axial-codes")
  async def create_axial_code(dataset: str, body: CreateAxialCodeRequest) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    return await ds.upsert_axial_code(body.model_dump())

  @app.patch("/api/v1/datasets/{dataset}/axial-codes/{axial_id}")
  async def update_axial_code(
    dataset: str, axial_id: str, body: UpdateAxialCodeRequest
  ) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    updated = await ds.update_axial_code(axial_id, body.model_dump(exclude_none=True))
    if not updated:
      raise HTTPException(status_code=404, detail="Axial code not found")
    return updated

  @app.post("/api/v1/datasets/{dataset}/axial-codes/merge")
  async def merge_axial_codes(dataset: str, body: MergeAxialCodesRequest) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    try:
      return await ds.merge_axial_codes(
        body.source_ids,
        target_name=body.target_name,
        target_definition=body.target_definition,
      )
    except ValueError as exc:
      raise HTTPException(status_code=400, detail=str(exc)) from exc

  @app.post("/api/v1/datasets/{dataset}/axial-codes/propose")
  async def propose_axial_codes(dataset: str) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    items = await propose_axial_codes_with_agent(ds)
    return {"dataset": dataset, "axial_codes": items}

  @app.post("/api/v1/datasets/{dataset}/axial-codes/apply")
  async def apply_axial_codes(dataset: str) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    return await loop.apply_axial_codes(ds)

  @app.delete("/api/v1/datasets/{dataset}/axial-codes")
  async def clear_axial_codes(dataset: str) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    result = await ds.clear_axial_codes()
    bus.publish(dataset, "axial_applied", result)
    return result

  @app.delete("/api/v1/datasets/{dataset}/axial-codes/{axial_id}")
  async def delete_axial_code(dataset: str, axial_id: str) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    ok = await ds.delete_axial_code(axial_id)
    if not ok:
      raise HTTPException(status_code=404, detail="Axial code not found")
    bus.publish(dataset, "axial_applied", {"deleted_axial_code_id": axial_id})
    return {"deleted": True, "axial_code_id": axial_id}

  @app.post("/api/v1/datasets/{dataset}/compare/divergence")
  async def run_divergence(
    dataset: str,
    left_id: str | None = None,
    right_id: str | None = None,
  ) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    return await loop.run_semantic_divergence(ds, left_id=left_id, right_id=right_id)

  @app.get("/d/{dataset}/dashboard")
  @app.get("/d/{dataset}/dashboard.{fmt}")
  def dashboard_view(dataset: str, fmt: str = "json") -> Response:
    ds = registry.get_dataset(dataset)
    pinned = ds.list_pinned_charts()
    return _serialize_rows(pinned, fmt, {"dataset": dataset, "pinned_charts": pinned})

  @app.post("/api/v1/datasets/{dataset}/charts/pin")
  async def pin_chart(dataset: str, body: PinChartRequest) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    saved = await ds.save_pinned_chart(
      title=body.title,
      sql=body.sql,
      mosaic_spec=body.mosaic_spec,
      description=body.description,
      slug=body.slug,
    )
    bus.publish(dataset, "chart_pinned", saved)
    return saved

  @app.delete("/api/v1/datasets/{dataset}/charts/{slug}")
  async def unpin_chart(dataset: str, slug: str) -> dict[str, Any]:
    ds = await open_dataset(dataset)
    ok = await ds.delete_pinned_chart(slug)
    if not ok:
      raise HTTPException(status_code=404, detail="Pinned chart not found")
    bus.publish(dataset, "chart_unpinned", {"slug": slug})
    return {"deleted": True, "slug": slug}

  @app.post("/api/v1/datasets/{dataset}/ui/focus")
  async def focus_ui(dataset: str, body: UiFocusRequest) -> dict[str, Any]:
    """Push a live navigation / preview-chart command over SSE from Claude Code to open browsers."""
    payload = body.model_dump(exclude_none=True)
    bus.publish(dataset, "ui_focus", payload)
    return {"pushed": True, "focus": payload}

  @app.post("/api/v1/datasets/{dataset}/ui/sql-progress")
  async def push_sql_progress(dataset: str, request: Request) -> dict[str, Any]:
    """Broadcast live SQLite AI-SQL query progress & streaming row batches over SSE."""
    payload = await request.json()
    bus.publish(dataset, "sql_progress", payload)
    return {"pushed": True}

  @app.get("/api/v1/agent/status")
  async def agent_status() -> dict[str, Any]:
    return agent.status()

  @app.post("/api/v1/datasets/{dataset}/agent/chat/stream")
  async def agent_chat_stream(
    dataset: str, request: Request, body: AgentChatRequest
  ) -> StreamingResponse:
    ds = await open_dataset(dataset)
    origin = str(request.base_url).rstrip("/")

    async def _ndjson() -> AsyncIterator[str]:
      try:
        async for ev in agent.chat_stream(
          ds,
          message=body.message,
          session_id=body.session_id,
          panel_path=body.panel_path,
          server_origin=origin,
        ):
          yield json.dumps(ev, default=str) + "\n"
      except Exception as exc:
        yield json.dumps({"type": "error", "error": str(exc)}) + "\n"

    return StreamingResponse(
      _ndjson(),
      media_type="application/x-ndjson",
      headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

  @app.post("/api/v1/datasets/{dataset}/mosaic")
  async def mosaic_query(dataset: str, request: Request) -> Response:
    """Mosaic RestConnector endpoint returning Arrow IPC streams over LanceDB tables."""
    payload = await request.json()
    qtype = str(payload.get("type") or "arrow")
    sql = str(payload.get("sql") or "")
    if not sql:
      raise HTTPException(status_code=400, detail="Missing sql")

    def execute_mosaic_query() -> bytes | None:
      ds = registry.get_dataset(dataset)
      try:
        return mosaic_pool.execute(ds, query_type=qtype, sql=sql)
      except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Mosaic SQL error: {exc}") from exc

    ipc_bytes = await _run_limited(query_slot, lambda: asyncio.to_thread(execute_mosaic_query))
    if ipc_bytes is None:
      return Response(status_code=200)
    return Response(content=ipc_bytes, media_type="application/vnd.apache.arrow.stream")

  # -----------------------------------------------------------------------
  # Serve built React/Vite SPA when web/dist exists
  # -----------------------------------------------------------------------
  dist_dir = (
    Path(active_settings.web_dist_dir)
    if active_settings.web_dist_dir
    else Path(__file__).resolve().parents[2] / "web" / "dist"
  )
  if dist_dir.exists() and (dist_dir / "index.html").exists():
    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
      app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/")
    @app.get("/ui/{rest:path}")
    async def serve_spa(rest: str = "") -> FileResponse:
      return FileResponse(str(dist_dir / "index.html"))

  return app
