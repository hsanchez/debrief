"""FastAPI server for autopsy: Datasette-style .json/.csv/.jsonl/.parquet URLs + SSE + SPA."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import re
import secrets
import shutil
import sys
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse
from starlette.middleware.base import RequestResponseEndpoint

from autopsy.agent import (
    ClaudeCodeAgentRunner,
    build_charts_payload,
    propose_axial_codes_with_agent,
)
from autopsy.config import (
    Settings,
    clear_connection,
    get_settings,
    load_saved_connection,
    save_connection,
)
from autopsy.demo_data import seed_demo_dataset
from autopsy.importers import import_text_into_store, import_zip_bytes_into_store
from autopsy.inference import InferenceError, ProviderExecutor
from autopsy.loop import ErrorAnalysisLoop, EventBus, compute_structural_divergence
from autopsy.mosaic import MosaicDuckDBPool
from autopsy.quail_exec import QuailExecutor
from autopsy.query_execution import InferenceUnavailableError, QueryExecutor, is_ai_sql
from autopsy.schemas import (
    AgentChatRequest,
    ClassificationRequest,
    CreateAnnotationRequest,
    CreateAxialCodeRequest,
    CreateDatasetRequest,
    ImportWildClawRequest,
    MergeAxialCodesRequest,
    PinChartRequest,
    QuailConnectRequest,
    ReviewCodesRequest,
    SqlRequest,
    StartRunRequest,
    UiFocusRequest,
    UpdateAnnotationRequest,
    UpdateAxialCodeRequest,
)
from autopsy.sqlite_engine import SQLiteQueryError
from autopsy.store import StoreRegistry


def _serialize_rows(rows: list[dict[str, Any]], fmt: str, envelope: dict[str, Any] | None = None) -> Response:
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
    cfg = settings or get_settings()
    load_saved_connection(cfg)
    registry = StoreRegistry(cfg.storage_uri)
    bus = EventBus()
    executor = QuailExecutor(cfg)
    inference = ProviderExecutor(cfg)
    loop = ErrorAnalysisLoop(cfg, inference if cfg.inference_provider else executor, bus)
    agent = ClaudeCodeAgentRunner(cfg, loop)
    mosaic_pool = MosaicDuckDBPool()

    app = FastAPI(title="autopsy", version="0.1.0")
    app.state.settings = cfg
    app.state.registry = registry
    app.state.bus = bus
    app.state.executor = executor
    app.state.loop = loop
    app.state.agent = agent

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if cfg.inference_provider:
        loopback_hosts = {"localhost", "127.0.0.1", "::1"}
        local_bind = cfg.host in loopback_hosts

        @app.middleware("http")
        async def protect_provider_api(request: Request, call_next: RequestResponseEndpoint) -> Response:
            path = request.url.path
            if path == "/d" or path.startswith(("/api/", "/d/", "/d.")):
                origin = request.headers.get("origin")
                fetch_site = request.headers.get("sec-fetch-site")
                own_origin = f"{request.url.scheme}://{request.url.netloc}"
                if (
                    fetch_site in {"cross-site", "same-site"}
                    or (origin is not None and origin != own_origin)
                    or ((origin or fetch_site) and local_bind and request.url.hostname not in loopback_hosts)
                ):
                    return JSONResponse(status_code=403, content={"detail": "Cross-origin provider API request."})
                if not local_bind or cfg.api_token:
                    supplied = request.headers.get("authorization", "")
                    if not cfg.api_token or not secrets.compare_digest(
                        supplied.encode(), f"Bearer {cfg.api_token}".encode()
                    ):
                        return JSONResponse(status_code=401, content={"detail": "Valid Autopsy API token required."})
            return await call_next(request)

    @app.exception_handler(InferenceUnavailableError)
    async def inference_unavailable_handler(_request: Request, exc: InferenceUnavailableError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(InferenceError)
    async def inference_error_handler(_request: Request, exc: InferenceError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.exception_handler(SQLiteQueryError)
    async def sqlite_error_handler(_request: Request, exc: SQLiteQueryError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "storage_uri": cfg.storage_uri,
            "backend": executor.backend_mode,
            "quail_endpoint": cfg.quail_endpoint or "",
            "quail_model": cfg.quail_model,
            "quail_device": cfg.quail_device,
            "inference_provider": cfg.inference_provider,
            "inference_model": cfg.inference_model,
        }

    # -----------------------------------------------------------------------
    # Datasette-style Read URLs (/d, /d/{dataset}/traces[.json|.csv|.jsonl|.parquet], ...)
    # -----------------------------------------------------------------------

    @app.get("/d")
    @app.get("/d.{fmt}")
    async def list_datasets_view(fmt: str = "json") -> Response:
        datasets = registry.list_datasets()
        return _serialize_rows(datasets, fmt, {"datasets": datasets})

    @app.get("/d/{dataset}/traces")
    @app.get("/d/{dataset}/traces.{fmt}")
    async def traces_view(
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
    async def trace_detail_view(dataset: str, trace_id_maybe_ext: str) -> Response:
        trace_id, ext = _split_suffix(trace_id_maybe_ext)
        ds = registry.get_dataset(dataset)
        detail = ds.get_trace_detail(trace_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Trace not found: {trace_id}")
        return _serialize_rows([detail], ext or "json", detail)

    @app.get("/d/{dataset}/compare/{left_id}/{right_id_maybe_ext}")
    async def compare_traces_view(dataset: str, left_id: str, right_id_maybe_ext: str) -> Response:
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
    async def axial_codes_view(dataset: str, fmt: str = "json") -> Response:
        ds = registry.get_dataset(dataset)
        items = ds.list_axial_codes()
        return _serialize_rows(items, fmt, {"dataset": dataset, "axial_codes": items})

    @app.get("/d/{dataset}/open-codes")
    @app.get("/d/{dataset}/open-codes.{fmt}")
    async def open_codes_view(dataset: str, fmt: str = "json") -> Response:
        ds = registry.get_dataset(dataset)
        items = ds.list_active_open_codes()
        return _serialize_rows(items, fmt, {"dataset": dataset, "open_codes": items})

    @app.get("/d/{dataset}/annotations")
    @app.get("/d/{dataset}/annotations.{fmt}")
    async def annotations_view(dataset: str, fmt: str = "json", trace_id: str | None = None) -> Response:
        ds = registry.get_dataset(dataset)
        items = ds.list_annotations(trace_id=trace_id)
        return _serialize_rows(items, fmt, {"dataset": dataset, "annotations": items})

    @app.get("/d/{dataset}/runs")
    @app.get("/d/{dataset}/runs.{fmt}")
    async def runs_view(dataset: str, fmt: str = "json") -> Response:
        ds = registry.get_dataset(dataset)
        items = ds.list_runs()
        return _serialize_rows(items, fmt, {"dataset": dataset, "runs": items})

    @app.get("/d/{dataset}/charts")
    @app.get("/d/{dataset}/charts.{fmt}")
    async def charts_view(dataset: str, fmt: str = "json") -> Response:
        ds = registry.get_dataset(dataset)
        payload = build_charts_payload(ds)
        return _serialize_rows(list(payload["charts"].values()), fmt, payload)

    @app.get("/d/{dataset}/sql")
    @app.get("/d/{dataset}/sql.{fmt}")
    async def sql_get_view(dataset: str, sql: str, fmt: str = "json", dry_run: bool = False) -> Response:
        ds = registry.get_dataset(dataset)
        if cfg.inference_provider or is_ai_sql(sql):
            sql_executor: QueryExecutor = inference if cfg.inference_provider else executor
            engine = "sqlite" if cfg.inference_provider else "quail"
            tables = (
                await asyncio.to_thread(inference.query_tables, ds, sql)
                if cfg.inference_provider
                else ds.build_quail_tables(sql)
            )
            if dry_run:
                explain = sql_executor.explain(sql, tables)
                return JSONResponse({"engine": engine, "explain": explain.__dict__, "rows": []})
            rows: list[dict[str, Any]] = []
            metrics: dict[str, Any] = {}
            async for batch, metrics in sql_executor.execute_stream(
                query_id=f"{dataset}:sql:{secrets.token_hex(8)}",
                sql=sql,
                tables=tables,
                task_kind="sql",
            ):
                rows.extend(batch)
            return _serialize_rows(rows, fmt, {
                "engine": engine, "columns": metrics.get("columns", list(rows[0]) if rows else []),
                "metrics": metrics, "rows": rows,
            })

        try:
            cols, rows = ds.execute_datafusion_sql(sql, inference_labels=inference.labels_for_sql(dataset, sql))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"SQL error: {exc}") from exc
        return _serialize_rows(rows, fmt, {"engine": "datafusion", "columns": cols, "rows": rows})

    @app.post("/api/v1/datasets/{dataset}/sql")
    async def sql_post_view(dataset: str, body: SqlRequest) -> Response:
        return await sql_get_view(dataset=dataset, sql=body.sql, fmt="json", dry_run=body.dry_run)

    @app.post("/api/v1/datasets/{dataset}/classify")
    async def classify(dataset: str, body: ClassificationRequest) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        try:
            return await inference.classify(ds, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # -----------------------------------------------------------------------
    # Mutations & Streaming API (/api/v1/...)
    # -----------------------------------------------------------------------

    @app.post("/api/v1/datasets")
    async def create_dataset(body: CreateDatasetRequest) -> dict[str, Any]:
        ds = registry.create_dataset(body.slug)
        return {"slug": ds.slug, "url": f"/d/{ds.slug}/traces"}

    @app.post("/api/v1/datasets/{dataset}/seed-demo")
    async def seed_demo(dataset: str) -> dict[str, Any]:
        ds = registry.create_dataset(dataset)
        return await seed_demo_dataset(ds)

    @app.post("/api/v1/datasets/{dataset}/import-wildclaw")
    async def import_wildclaw(dataset: str, body: ImportWildClawRequest | None = None) -> dict[str, Any]:
        from autopsy.wildclaw import import_wildclawbench

        req_body = body or ImportWildClawRequest()
        ds = registry.create_dataset(dataset)
        res = await import_wildclawbench(
            ds, runs=req_body.runs, max_tasks_per_run=req_body.max_tasks_per_run
        )
        bus.publish(dataset, "traces_imported", res)
        return res

    @app.post("/api/v1/datasets/{dataset}/import")
    async def import_traces(
        dataset: str,
        request: Request,
        file: UploadFile | None = File(default=None),
        files: list[UploadFile] | None = File(default=None),
        fmt: str = Query(default="auto"),
        scrub_secrets: bool = Query(default=True),
    ) -> dict[str, Any]:
        ds = registry.create_dataset(dataset)
        uploads: list[UploadFile] = []
        if files:
            uploads.extend(files)
        if file is not None:
            uploads.append(file)

        if uploads:
            total_traces = 0
            total_skipped = 0
            total_spans = 0
            formats_seen: set[str] = set()
            for up in uploads:
                raw_bytes = await up.read()
                fname = up.filename or "upload.jsonl"
                if fname.lower().endswith(".zip"):
                    res = import_zip_bytes_into_store(ds, raw_bytes, fmt=fmt, scrub_secrets=scrub_secrets)
                    formats_seen.update(res.get("formats", []))
                else:
                    raw_text = raw_bytes.decode("utf-8", errors="replace")
                    res = import_text_into_store(
                        ds, raw_text, fmt=fmt, source_name=fname, scrub_secrets=scrub_secrets
                    )
                    if res["imported_traces"] > 0 or res["skipped_duplicates"] > 0:
                        formats_seen.add(res["format"])
                total_traces += res["imported_traces"]
                total_skipped += res["skipped_duplicates"]
                total_spans += res["imported_spans"]

            summary = {
                "files_processed": len(uploads),
                "formats": sorted(formats_seen),
                "imported_traces": total_traces,
                "skipped_duplicates": total_skipped,
                "imported_spans": total_spans,
            }
            bus.publish(dataset, "traces_imported", summary)
            return summary

        raw_bytes = await request.body()
        raw_text = raw_bytes.decode("utf-8", errors="replace")
        res = import_text_into_store(
            ds, raw_text, fmt=fmt, source_name="payload.jsonl", scrub_secrets=scrub_secrets
        )
        bus.publish(dataset, "traces_imported", res)
        return res

    @app.post("/api/v1/datasets/{dataset}/traces/{trace_id}/view")
    async def record_trace_view(dataset: str, trace_id: str) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        return await ds.record_human_view(trace_id)

    @app.post("/api/v1/datasets/{dataset}/codes/review")
    async def review_open_codes(dataset: str, body: ReviewCodesRequest) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        res = await ds.review_open_codes(
            trace_ids=body.trace_ids, raw_code=body.raw_code, status=body.status
        )
        bus.publish(dataset, "codes_reviewed", res)
        return res

    @app.delete("/api/v1/datasets/{dataset}/open-codes")
    async def clear_open_codes(dataset: str, only_ai_drafts: bool = False) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        res = await ds.clear_open_codes(only_ai_drafts=only_ai_drafts)
        bus.publish(dataset, "codes_reviewed", res)
        return res

    @app.post("/api/v1/datasets/{dataset}/annotations")
    async def create_annotation(dataset: str, body: CreateAnnotationRequest) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        ann = await ds.add_annotation(body.model_dump())
        bus.publish(dataset, "annotation_added", ann)
        if body.trigger_rerun and body.is_exemplar:
            loop.schedule_open_coding_after_note_change(ds)
        return ann

    @app.patch("/api/v1/datasets/{dataset}/annotations/{annotation_id}")
    async def update_annotation(
        dataset: str, annotation_id: str, body: UpdateAnnotationRequest
    ) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        updated = await ds.update_annotation(annotation_id, body.model_dump(exclude_none=True))
        if not updated:
            raise HTTPException(status_code=404, detail="Annotation not found")
        bus.publish(dataset, "annotation_updated", updated)
        loop.schedule_open_coding_after_note_change(ds)
        return updated

    @app.delete("/api/v1/datasets/{dataset}/annotations/{annotation_id}")
    async def delete_annotation(dataset: str, annotation_id: str) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        ok = await ds.delete_annotation(annotation_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Annotation not found")
        bus.publish(dataset, "annotation_deleted", {"annotation_id": annotation_id})
        loop.schedule_open_coding_after_note_change(ds)
        return {"deleted": True, "annotation_id": annotation_id}

    @app.get("/api/v1/datasets/{dataset}/prompt-preview")
    async def prompt_preview(dataset: str, include_explain: bool = False) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        return loop.preview_open_coding(ds, include_explain=include_explain)

    @app.post("/api/v1/datasets/{dataset}/runs")
    async def start_run(dataset: str, body: StartRunRequest) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        if body.run_type in ("open_code_uncoded", "open_code_refresh"):
            mode = "uncoded_first" if body.run_type == "open_code_uncoded" else "refresh_all"
            return await loop.start_open_coding_run(
                ds, mode=mode, limit=body.limit, dry_run=body.dry_run
            )
        if body.run_type == "axial_apply":
            return await loop.apply_axial_codes_with_quail(ds)
        if body.run_type == "divergence":
            return await loop.run_semantic_divergence(ds)
        raise HTTPException(status_code=400, detail=f"Unsupported run_type: {body.run_type}")

    @app.get("/api/v1/datasets/{dataset}/runs/active")
    async def get_active_run(dataset: str) -> dict[str, Any]:
        return {"active_run": loop.get_active_run(dataset)}

    @app.post("/api/v1/datasets/{dataset}/runs/cancel")
    async def cancel_run(dataset: str) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        cancelled = await loop.cancel_active_run(ds)
        return {"cancelled_query_id": cancelled}

    @app.get("/api/v1/datasets/{dataset}/events")
    async def dataset_events(dataset: str, request: Request):
        queue = bus.subscribe(dataset)

        async def _gen():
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

        import asyncio

        return EventSourceResponse(_gen())

    @app.post("/api/v1/datasets/{dataset}/axial-codes")
    async def create_axial_code(dataset: str, body: CreateAxialCodeRequest) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        return await ds.upsert_axial_code(body.model_dump())

    @app.patch("/api/v1/datasets/{dataset}/axial-codes/{axial_id}")
    async def update_axial_code(
        dataset: str, axial_id: str, body: UpdateAxialCodeRequest
    ) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        updated = await ds.update_axial_code(axial_id, body.model_dump(exclude_none=True))
        if not updated:
            raise HTTPException(status_code=404, detail="Axial code not found")
        return updated

    @app.post("/api/v1/datasets/{dataset}/axial-codes/merge")
    async def merge_axial_codes(dataset: str, body: MergeAxialCodesRequest) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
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
        ds = registry.get_dataset(dataset)
        items = await propose_axial_codes_with_agent(ds)
        return {"dataset": dataset, "axial_codes": items}

    @app.post("/api/v1/datasets/{dataset}/axial-codes/apply")
    async def apply_axial_codes(dataset: str) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        return await loop.apply_axial_codes_with_quail(ds)

    @app.delete("/api/v1/datasets/{dataset}/axial-codes")
    async def clear_axial_codes(dataset: str) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
        res = await ds.clear_axial_codes()
        bus.publish(dataset, "axial_applied", res)
        return res

    @app.delete("/api/v1/datasets/{dataset}/axial-codes/{axial_id}")
    async def delete_axial_code(dataset: str, axial_id: str) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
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
        ds = registry.get_dataset(dataset)
        return await loop.run_semantic_divergence(ds, left_id=left_id, right_id=right_id)

    @app.get("/d/{dataset}/dashboard")
    @app.get("/d/{dataset}/dashboard.{fmt}")
    async def dashboard_view(dataset: str, fmt: str = "json") -> Response:
        ds = registry.get_dataset(dataset)
        pinned = ds.list_pinned_charts()
        return _serialize_rows(pinned, fmt, {"dataset": dataset, "pinned_charts": pinned})

    @app.post("/api/v1/datasets/{dataset}/charts/pin")
    async def pin_chart(dataset: str, body: PinChartRequest) -> dict[str, Any]:
        ds = registry.get_dataset(dataset)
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
        ds = registry.get_dataset(dataset)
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
        """Broadcast live Quail AI-SQL query progress & streaming row batches over SSE."""
        payload = await request.json()
        bus.publish(dataset, "sql_progress", payload)
        return {"pushed": True}

    @app.get("/api/v1/agent/status")
    async def agent_status() -> dict[str, Any]:
        return agent.status()

    # -----------------------------------------------------------------------
    # Quail GPU Server lifecycle (connect, probe/warm, deploy & stop Modal H100)
    # -----------------------------------------------------------------------
    modal_state: dict[str, Any] = {
        "status": "idle",  # idle | deploying | warming | ready | failed | stopping
        "logs": [],
        "url": "",
        "error": "",
    }
    repo_root = Path(__file__).resolve().parents[2]
    modal_app_file = repo_root / "modal_worker" / "app.py"

    modal_secret_name = os.environ.get("QUAIL_MODAL_SECRET", "autopsy-gpu-token")

    def _modal_cmd() -> list[str] | None:
        found = shutil.which("modal")
        if found:
            return [found]
        sibling = Path(sys.executable).parent / "modal"
        if sibling.is_file() and os.access(sibling, os.X_OK):
            return [str(sibling)]
        uvx = shutil.which("uvx")
        if uvx:
            return [uvx, "modal"]
        return None

    @app.get("/api/v1/quail/status")
    async def quail_status() -> dict[str, Any]:
        return {
            "backend": executor.backend_mode,
            "endpoint": cfg.quail_endpoint or "",
            "model": cfg.quail_model,
            "device": cfg.quail_device,
            "has_token": bool(cfg.quail_server_token),
            "modal_cli_available": _modal_cmd() is not None,
            "modal_worker_present": modal_app_file.exists(),
            "deploy": {
                "status": modal_state["status"],
                "url": modal_state["url"],
                "error": modal_state["error"],
                "logs": modal_state["logs"][-40:],
            },
        }

    @app.post("/api/v1/quail/connect")
    async def quail_connect(body: QuailConnectRequest) -> dict[str, Any]:
        ep = body.endpoint.strip().rstrip("/")
        if not (ep.startswith("http://") or ep.startswith("https://") or ep.startswith("grpc://") or ep.startswith("grpc+tls://")):
            raise HTTPException(
                status_code=400,
                detail="Endpoint must start with https://, http://, grpc://, or grpc+tls://",
            )
        cfg.quail_endpoint = ep
        if body.token is not None and body.token.strip():
            cfg.quail_server_token = body.token.strip()
        if body.model:
            cfg.quail_model = body.model.strip()
        if body.device:
            cfg.quail_device = body.device.strip()
        save_connection(cfg)

        probe: dict[str, Any] = {"ok": True, "detail": "configured"}
        if body.warm and (ep.startswith("http://") or ep.startswith("https://")):
            try:
                headers = (
                    {"Authorization": f"Bearer {cfg.quail_server_token}"}
                    if cfg.quail_server_token
                    else {}
                )
                async with httpx.AsyncClient(timeout=90.0) as http:
                    r = await http.get(f"{ep}/health")
                    r.raise_for_status()
                    health = r.json()
                    auth_check = await http.post(
                        f"{ep}/v1/explain",
                        json={"sql": "SELECT 1", "tables": {}},
                        headers=headers,
                    )
                    if auth_check.status_code == 401:
                        probe = {
                            "ok": False,
                            "error": "401 Unauthorized — bearer token missing or does not match Modal secret.",
                        }
                    else:
                        probe = {"ok": True, "health": health}
            except Exception as exc:
                probe = {"ok": False, "error": str(exc)}

        return {
            "backend": executor.backend_mode,
            "endpoint": cfg.quail_endpoint,
            "model": cfg.quail_model,
            "device": cfg.quail_device,
            "probe": probe,
        }

    @app.post("/api/v1/quail/disconnect")
    async def quail_disconnect() -> dict[str, Any]:
        cfg.quail_endpoint = None
        clear_connection(cfg)
        return {
            "backend": executor.backend_mode,
            "endpoint": "",
            "model": cfg.quail_model,
            "device": cfg.quail_device,
        }

    @app.post("/api/v1/quail/deploy-modal")
    async def quail_deploy_modal(request: Request) -> dict[str, Any]:
        modal_cmd = _modal_cmd()
        if not modal_cmd:
            raise HTTPException(
                status_code=400,
                detail="Modal CLI not found on PATH. Install it with `uv pip install modal && modal setup`.",
            )
        if not modal_app_file.exists():
            raise HTTPException(status_code=404, detail=f"Modal worker file not found: {modal_app_file}")
        if modal_state["status"] in ("deploying", "warming"):
            return {"status": modal_state["status"], "logs": modal_state["logs"][-40:]}

        body: dict[str, Any] = {}
        try:
            body = await request.json()
        except Exception:
            body = {}
        if body.get("token"):
            cfg.quail_server_token = str(body["token"]).strip()
        elif not cfg.quail_server_token:
            cfg.quail_server_token = secrets.token_urlsafe(24)
        if body.get("model"):
            cfg.quail_model = str(body["model"]).strip()

        token = cfg.quail_server_token
        modal_state["status"] = "deploying"
        modal_state["logs"] = [f"Configuring Modal secret `{modal_secret_name}`…"]
        modal_state["url"] = ""
        modal_state["error"] = ""

        async def _run_deploy() -> None:
            try:
                secret_args = [
                    *modal_cmd,
                    "secret",
                    "create",
                    "--force",
                    modal_secret_name,
                    f"QUAIL_SERVER_TOKEN={token}",
                ]
                if os.environ.get("HF_TOKEN"):
                    secret_args.append(f"HF_TOKEN={os.environ['HF_TOKEN']}")
                sec_proc = await asyncio.create_subprocess_exec(
                    *secret_args,
                    cwd=str(repo_root),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                )
                sec_out, _ = await sec_proc.communicate()
                if sec_proc.returncode != 0:
                    err = sec_out.decode("utf-8", errors="replace").strip()
                    modal_state["status"] = "failed"
                    modal_state["error"] = f"Failed to create Modal secret `{modal_secret_name}`: {err}"
                    modal_state["logs"].append(modal_state["error"])
                    return

                deploy_env = {**os.environ, "QUAIL_MODAL_SECRET": modal_secret_name}
                modal_state["logs"].append(f"$ {' '.join(modal_cmd)} deploy modal_worker/app.py")
                proc = await asyncio.create_subprocess_exec(
                    *modal_cmd,
                    "deploy",
                    str(modal_app_file),
                    cwd=str(repo_root),
                    env=deploy_env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                )
                found_url = ""
                assert proc.stdout is not None
                async for raw_line in proc.stdout:
                    line = raw_line.decode("utf-8", errors="replace").rstrip()
                    if line:
                        modal_state["logs"].append(line)
                        m = re.search(r"(https://[A-Za-z0-9._-]+\.modal\.run)", line)
                        if m:
                            found_url = m.group(1)
                            modal_state["url"] = found_url
                rc = await proc.wait()
                if rc != 0:
                    modal_state["status"] = "failed"
                    modal_state["error"] = f"modal deploy exited with code {rc}"
                    return
                if not found_url:
                    modal_state["status"] = "failed"
                    modal_state["error"] = "Deploy finished but no https://...modal.run URL was found in output."
                    return

                cfg.quail_endpoint = found_url
                cfg.quail_server_token = token
                save_connection(cfg)
                modal_state["status"] = "warming"
                modal_state["logs"].append(f"Connected to {found_url} — warming H100 container & verifying auth…")
                try:
                    async with httpx.AsyncClient(timeout=180.0) as http:
                        r = await http.get(f"{found_url}/health")
                        r.raise_for_status()
                        modal_state["logs"].append(f"GPU ready: {r.text}")
                        # Verify authenticated endpoint works with the newly provisioned token
                        # (briefly retry on 401 while Modal rotates any warm container from a prior deploy)
                        auth_status = 0
                        for _attempt in range(8):
                            auth_r = await http.post(
                                f"{found_url}/v1/explain",
                                json={"sql": "SELECT 1", "tables": {}},
                                headers={"Authorization": f"Bearer {token}"},
                            )
                            auth_status = auth_r.status_code
                            if auth_status == 200:
                                modal_state["logs"].append("Auth verified (/v1/explain -> 200 OK).")
                                break
                            if auth_status != 401:
                                break
                            await asyncio.sleep(2.0)
                        if auth_status != 200:
                            modal_state["logs"].append(f"Auth check returned HTTP {auth_status}.")
                except Exception as exc:
                    modal_state["logs"].append(f"Warmup note (endpoint still connected): {exc}")
                modal_state["status"] = "ready"
            except Exception as exc:
                modal_state["status"] = "failed"
                modal_state["error"] = str(exc)
                modal_state["logs"].append(f"Error: {exc}")

        asyncio.create_task(_run_deploy())
        return {"status": "deploying", "logs": modal_state["logs"]}

    @app.post("/api/v1/quail/stop-modal")
    async def quail_stop_modal() -> dict[str, Any]:
        modal_cmd = _modal_cmd()
        if not modal_cmd:
            raise HTTPException(status_code=400, detail="Modal CLI not found on PATH.")
        modal_state["status"] = "stopping"
        proc = await asyncio.create_subprocess_exec(
            *modal_cmd,
            "app",
            "stop",
            "autopsy-gpu",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        out, _ = await proc.communicate()
        text = out.decode("utf-8", errors="replace").strip()
        cfg.quail_endpoint = None
        clear_connection(cfg)
        modal_state["status"] = "idle"
        modal_state["url"] = ""
        if text:
            modal_state["logs"].append(text)
        return {"stopped": proc.returncode == 0, "output": text, "backend": executor.backend_mode}

    @app.post("/api/v1/datasets/{dataset}/agent/chat/stream")
    async def agent_chat_stream(dataset: str, request: Request, body: AgentChatRequest) -> StreamingResponse:
        ds = registry.get_dataset(dataset)
        origin = str(request.base_url).rstrip("/")

        async def _ndjson():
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
        ds = registry.get_dataset(dataset)
        try:
            ipc_bytes = mosaic_pool.execute(ds, query_type=qtype, sql=sql)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Mosaic SQL error: {exc}") from exc
        if ipc_bytes is None:
            return Response(status_code=200)
        return Response(content=ipc_bytes, media_type="application/vnd.apache.arrow.stream")

    # -----------------------------------------------------------------------
    # Serve built React/Vite SPA when web/dist exists
    # -----------------------------------------------------------------------
    dist_dir = (
        Path(cfg.web_dist_dir)
        if cfg.web_dist_dir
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
