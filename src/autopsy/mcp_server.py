"""FastMCP stdio server for the autopsy Claude Code plugin."""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

import httpx

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore

from autopsy.agent import build_charts_payload, propose_axial_codes_with_agent
from autopsy.config import get_settings, load_saved_connection
from autopsy.importers import import_path_into_store
from autopsy.inference import ProviderExecutor
from autopsy.loop import ErrorAnalysisLoop, EventBus, compute_structural_divergence
from autopsy.quail_exec import QuailExecutor
from autopsy.query_execution import QueryExecutor, is_ai_sql
from autopsy.schemas import ClassificationRequest
from autopsy.store import StoreRegistry

mcp = _MCPServer("autopsy")

_settings = get_settings()
load_saved_connection(_settings)
_registry = StoreRegistry(_settings.storage_uri)
_bus = EventBus()
_executor = QuailExecutor(_settings)
_inference = ProviderExecutor(_settings)
_loop = ErrorAnalysisLoop(_settings, _inference if _settings.inference_provider else _executor, _bus)


def _remote_base() -> str | None:
    url = os.environ.get("AUTOPSY_URL", "").strip().rstrip("/")
    return url or None


def _api_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {_settings.api_token}"} if _settings.api_token else {}


def _ui_link(path: str) -> str:
    base = _remote_base() or f"http://{_settings.host}:{_settings.port}"
    return f"{base}{path}"


@mcp.tool()
def ea_list_datasets() -> str:
    """List all LanceDB datasets available in autopsy."""
    if _remote_base():
        r = httpx.get(f"{_remote_base()}/d.json", headers=_api_headers(), timeout=15)
        r.raise_for_status()
        return r.text
    return json.dumps({"datasets": _registry.list_datasets()}, indent=2)


@mcp.tool()
def ea_import_traces(path: str, dataset: str, fmt: str = "auto", scrub_secrets: bool = True) -> str:
    """Batch-import dumped trace files (Claude Code JSONL, OTLP JSON, Langfuse, Braintrust, generic JSONL) into a LanceDB dataset."""
    ds = _registry.create_dataset(dataset)
    res = import_path_into_store(ds, path, fmt=fmt, scrub_secrets=scrub_secrets)
    res["ui_url"] = _ui_link(f"/ui/?dataset={dataset}")
    res["json_url"] = _ui_link(f"/d/{dataset}/traces.json")
    return json.dumps(res, indent=2)


@mcp.tool()
def ea_list_traces(
    dataset: str,
    outcome: str | None = None,
    axial_code: str | None = None,
    open_code_state: str | None = None,
    model: str | None = None,
    q: str | None = None,
    limit: int = 25,
) -> str:
    """List traces with optional filters for outcome, axial_code, open_code_state (coded|uncoded|no_issue|review_unavailable), model, and full-text search q."""
    ds = _registry.get_dataset(dataset)
    res = ds.query_traces(
        outcome=outcome,
        axial_code=axial_code,
        open_code_state=open_code_state,
        model=model,
        q=q,
        limit=limit,
    )
    res["ui_url"] = _ui_link(f"/ui/?dataset={dataset}")
    return json.dumps(res, indent=2, default=str)


@mcp.tool()
def ea_get_trace(dataset: str, trace_id: str) -> str:
    """Fetch a trace with all sequential turns (1..N), tool calls, thinking, notes, open code, and axial codes."""
    ds = _registry.get_dataset(dataset)
    det = ds.get_trace_detail(trace_id)
    if not det:
        return json.dumps({"error": f"Trace not found: {trace_id}"})
    det["ui_url"] = _ui_link(f"/ui/?dataset={dataset}&trace={trace_id}")
    return json.dumps(det, indent=2, default=str)


@mcp.tool()
async def ea_add_note(
    dataset: str,
    trace_id: str,
    note_text: str,
    turn_number: int = 0,
    suggested_code: str = "",
) -> str:
    """Attach an analyst note to a trace (or specific turn) to guide Quail background open coding."""
    ds = _registry.get_dataset(dataset)
    ann = await ds.add_annotation(
        {
            "trace_id": trace_id,
            "note_text": note_text,
            "turn_number": turn_number,
            "suggested_code": suggested_code,
            "is_exemplar": True,
        }
    )
    return json.dumps(ann, indent=2)


@mcp.tool()
async def ea_delete_note(dataset: str, annotation_id: str) -> str:
    """Delete an analyst note by ID."""
    ds = _registry.get_dataset(dataset)
    deleted = await ds.delete_annotation(annotation_id)
    return json.dumps({"deleted": deleted, "annotation_id": annotation_id})


@mcp.tool()
async def ea_start_open_coding(
    dataset: str,
    mode: str = "uncoded_first",
    limit: int | None = None,
    dry_run: bool = False,
) -> str:
    """Run model-backed open coding over traces using current analyst notes (mode: uncoded_first | refresh_all; dry_run=True shows explain cost preview)."""
    ds = _registry.get_dataset(dataset)
    run = await _loop.start_open_coding_run(
        ds, mode=mode, limit=limit, dry_run=dry_run, await_completion=True
    )
    return json.dumps(run, indent=2, default=str)


@mcp.tool()
def ea_list_open_codes(dataset: str) -> str:
    """List active open codes grouped by frequency."""
    ds = _registry.get_dataset(dataset)
    return json.dumps({"dataset": dataset, "open_codes": ds.list_active_open_codes()}, indent=2)


@mcp.tool()
async def ea_propose_axial_codes(dataset: str) -> str:
    """Synthesize active open codes and notes into candidate Axial Codes."""
    ds = _registry.get_dataset(dataset)
    items = await propose_axial_codes_with_agent(ds)
    return json.dumps({"dataset": dataset, "axial_codes": items}, indent=2)


@mcp.tool()
async def ea_merge_axial_codes(
    dataset: str,
    source_ids: list[str],
    target_name: str | None = None,
    target_definition: str | None = None,
) -> str:
    """Merge 2 or more Axial Codes into one and remap linked traces."""
    ds = _registry.get_dataset(dataset)
    merged = await ds.merge_axial_codes(
        source_ids, target_name=target_name, target_definition=target_definition
    )
    return json.dumps(merged, indent=2)


@mcp.tool()
async def ea_apply_axial_codes(dataset: str) -> str:
    """Use the configured model to apply all active Axial Codes across every trace's open code + evidence span/message window."""
    ds = _registry.get_dataset(dataset)
    res = await _loop.apply_axial_codes_with_quail(ds)
    return json.dumps(res, indent=2, default=str)


@mcp.tool()
async def ea_compare_traces(dataset: str, left_trace_id: str, right_trace_id: str) -> str:
    """Compare two traces side-by-side with structural alignment and model-backed semantic divergence."""
    ds = _registry.get_dataset(dataset)
    left = ds.get_trace_detail(left_trace_id)
    right = ds.get_trace_detail(right_trace_id)
    if not left or not right:
        return json.dumps({"error": "One or both trace IDs were not found"})
    div_turn = compute_structural_divergence(left, right)
    res = await _loop.run_semantic_divergence(ds, left_id=left_trace_id, right_id=right_trace_id)
    cmp = res["comparisons"][0] if res["comparisons"] else None
    return json.dumps(
        {
            "left_trace_id": left_trace_id,
            "right_trace_id": right_trace_id,
            "structural_div_turn": div_turn,
            "semantic_divergence": cmp["divergence_summary"] if cmp else None,
            "ui_url": _ui_link(f"/ui/?dataset={dataset}&compare={left_trace_id},{right_trace_id}"),
        },
        indent=2,
    )


async def _emit_sql_progress(dataset: str, payload: dict[str, Any]) -> None:
    base = _remote_base() or f"http://{_settings.host}:{_settings.port}"
    try:
        async with httpx.AsyncClient(timeout=2.5, headers=_api_headers()) as client:
            await client.post(
                f"{base}/api/v1/datasets/{dataset}/ui/sql-progress",
                json=payload,
            )
    except Exception:
        pass


def _estimate_ai_sql_rows(ds: Any, sql: str, fallback: int) -> int:
    """Estimate filtered row count for an AI-SQL query using local DataFusion (0 GPU).

    When `WHERE` mixes deterministic predicates with `AI.*`, strips the `AI.*` clause(s)
    so the denominator reflects the real pre-filtered input count (never raw `spans` count).
    Returns `0` (rendered as `?`) if no accurate estimate can be computed.
    """
    import re

    clean = sql.strip().rstrip(";")
    limit_m = re.search(r"\bLIMIT\s+(\d+)\b", clean, re.IGNORECASE)
    limit_cap = int(limit_m.group(1)) if limit_m else None

    # Handle simple CTEs or direct FROM clauses without AI.* in FROM
    from_m = re.search(
        r"\bFROM\b(.+?)(?:\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|$)",
        clean,
        re.IGNORECASE | re.DOTALL,
    )
    if from_m and not re.search(r"\bWITH\b", clean[: from_m.start()], re.IGNORECASE):
        from_clause = from_m.group(1)
        if re.search(r"\bAI\.", from_clause, re.IGNORECASE):
            # Keep only the deterministic prefix of WHERE before the first AI.* predicate
            where_m = re.search(r"\bWHERE\b", from_clause, re.IGNORECASE)
            if where_m:
                before_where = from_clause[: where_m.start()]
                where_body = from_clause[where_m.end() :]
                # Split top-level AND clauses and keep those without AI.*
                parts = re.split(r"\bAND\b", where_body, flags=re.IGNORECASE)
                det_parts = [p.strip() for p in parts if p.strip() and not re.search(r"\bAI\.", p, re.IGNORECASE)]
                if det_parts:
                    from_clause = f"{before_where} WHERE " + " AND ".join(det_parts)
                else:
                    from_clause = before_where
        if not re.search(r"\bAI\.", from_clause, re.IGNORECASE):
            try:
                _, cnt_rows = ds.execute_datafusion_sql(f"SELECT COUNT(*) AS n FROM {from_clause}")
                if cnt_rows:
                    n = int(next(iter(cnt_rows[0].values())))
                    if n > 0:
                        return min(n, limit_cap) if limit_cap is not None else n
            except Exception:
                pass
    if limit_cap is not None and limit_cap > 0:
        return min(fallback, limit_cap) if fallback > 0 else limit_cap
    # Never display an absurd unfiltered fallback (like 35k spans) when a WHERE/CTE exists
    if re.search(r"\b(WHERE|WITH)\b", clean, re.IGNORECASE):
        return 0
    return fallback


@mcp.tool()
async def ea_run_sql(dataset: str, sql: str, dry_run: bool = False) -> str:
    """Execute SQL or AI-SQL over a dataset. Use dry_run=True to see the query plan."""
    import time

    try:
        ds = _registry.get_dataset(dataset)
        if _settings.inference_provider or is_ai_sql(sql):
            if _settings.inference_provider:
                executor: QueryExecutor = _inference
                engine = "sqlite"
                tbls = await asyncio.to_thread(_inference.query_tables, ds, sql)
                model_name = _settings.inference_model
                total_rows = 0
            else:
                executor = _executor
                engine = "quail"
                load_saved_connection(_settings, force=not bool(_settings.quail_endpoint))
                tbls = ds.build_quail_tables(sql)
                model_name = _settings.quail_model
                fallback_rows = max((t.num_rows for t in tbls.values()), default=0)
                aggregates = bool(re.search(r"\bGROUP\s+BY\b", sql, re.IGNORECASE))
                total_rows = 0 if aggregates else _estimate_ai_sql_rows(ds, sql, fallback_rows)
            if dry_run:
                explain = executor.explain(sql, tbls)
                return json.dumps({"engine": engine, "explain": explain.__dict__}, indent=2)

            qid = f"{dataset}:mcp_sql:{uuid4().hex}"
            t0 = time.monotonic()
            rows: list[dict[str, Any]] = []

            async def _heartbeat() -> None:
                while True:
                    await _emit_sql_progress(
                        dataset,
                        {
                            "query_id": qid,
                            "status": "streaming" if rows else "running",
                            "sql": sql.strip(),
                            "rows_done": len(rows),
                            "total_rows": max(total_rows, len(rows)) if total_rows > 0 else 0,
                            "elapsed_s": round(time.monotonic() - t0, 1),
                            "model": model_name,
                            "sample_rows": json.loads(json.dumps(rows[-6:], default=str)),
                        },
                    )
                    await asyncio.sleep(5.0)

            heartbeat = asyncio.create_task(_heartbeat())
            last_emit = 0.0
            try:
                async for batch, _ in executor.execute_stream(
                    query_id=qid, sql=sql, tables=tbls, batch_rows=64, task_kind="sql"
                ):
                    rows.extend(batch)
                    now_m = time.monotonic()
                    if now_m - last_emit >= 0.4 or len(rows) <= 64:
                        last_emit = now_m
                        await _emit_sql_progress(
                            dataset,
                            {
                                "query_id": qid,
                                "status": "streaming",
                                "sql": sql.strip(),
                                "rows_done": len(rows),
                                "total_rows": max(total_rows, len(rows)) if total_rows > 0 else 0,
                                "elapsed_s": round(now_m - t0, 1),
                                "model": model_name,
                                "sample_rows": json.loads(json.dumps(rows[-6:], default=str)),
                            },
                        )
            except Exception as run_exc:
                await _emit_sql_progress(
                    dataset,
                    {
                        "query_id": qid,
                        "status": "error",
                        "sql": sql.strip(),
                        "rows_done": len(rows),
                        "total_rows": max(total_rows, len(rows)),
                        "elapsed_s": round(time.monotonic() - t0, 1),
                        "model": model_name,
                        "error": str(run_exc),
                        "sample_rows": json.loads(json.dumps(rows[-6:], default=str)),
                    },
                )
                raise
            finally:
                heartbeat.cancel()

            await _emit_sql_progress(
                dataset,
                {
                    "query_id": qid,
                    "status": "done",
                    "sql": sql.strip(),
                    "rows_done": len(rows),
                    "total_rows": len(rows),
                    "elapsed_s": round(time.monotonic() - t0, 1),
                    "model": model_name,
                    "sample_rows": json.loads(json.dumps(rows[-6:], default=str)),
                },
            )
            # Compute exact summaries over ALL returned rows so Claude never loses counts past rows[:100]
            from collections import Counter

            summary: dict[str, Any] = {"total_rows": len(rows)}
            if rows:
                cols = list(rows[0].keys())
                val_counts: dict[str, Mapping[str, int | float]] = {}
                bool_cols: list[str] = []
                group_cols = [c for c in ("model", "domain", "outcome", "status", "persona") if c in cols]
                for c in cols:
                    if c in ("trace_id", "window_id", "task_id", "behavior_text", "outcome_text", "content", "window_text", "summary"):
                        continue
                    vals = [r.get(c) for r in rows]
                    if all(isinstance(v, bool) or v is None for v in vals) and any(isinstance(v, bool) for v in vals):
                        bool_cols.append(c)
                        t_cnt = sum(1 for v in vals if v is True)
                        f_cnt = sum(1 for v in vals if v is False)
                        val_counts[c] = {"true": t_cnt, "false": f_cnt, "true_pct": round(100.0 * t_cnt / max(1, t_cnt + f_cnt), 2)}
                    else:
                        cnt = Counter(str(v) for v in vals)
                        if len(cnt) <= 20:
                            val_counts[c] = dict(cnt.most_common(20))
                if val_counts:
                    summary["column_counts"] = val_counts
                if bool_cols and group_cols:
                    breakdowns: dict[str, list[dict[str, Any]]] = {}
                    for bcol in bool_cols[:3]:
                        for gcol in group_cols[:3]:
                            grp: dict[str, list[bool]] = {}
                            for r in rows:
                                v = r.get(bcol)
                                if isinstance(v, bool):
                                    grp.setdefault(str(r.get(gcol)), []).append(v)
                            breakdowns[f"{bcol}_by_{gcol}"] = [
                                {
                                    gcol: gk,
                                    "total": len(gvals),
                                    "true": sum(1 for x in gvals if x),
                                    "true_pct": round(100.0 * sum(1 for x in gvals if x) / max(1, len(gvals)), 1),
                                }
                                for gk, gvals in sorted(grp.items())
                            ]
                    summary["breakdowns"] = breakdowns

            return json.dumps(
                {
                    "engine": engine,
                    "total_rows": len(rows),
                    "elapsed_s": round(time.monotonic() - t0, 1),
                    "summary": summary,
                    "truncated": len(rows) > 100,
                    "rows": rows[:100],
                },
                indent=2,
                default=str,
            )

        cols, rows = ds.execute_datafusion_sql(sql, inference_labels=_inference.labels_for_sql(dataset, sql))
        return json.dumps({"engine": "datafusion", "columns": cols, "rows": rows[:200]}, indent=2, default=str)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2)


@mcp.tool()
async def ea_classify_rows(
    dataset: str, sql: str, labels: dict[str, str], limit: int = 100, dry_run: bool = False
) -> str:
    """Classify SQL-selected row_id and input_text values. Query inference_labels by the returned run_id."""
    try:
        request = ClassificationRequest(sql=sql, labels=labels, limit=limit, dry_run=dry_run)
        result = await _inference.classify(_registry.get_dataset(dataset), request)
        return json.dumps(result)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@mcp.tool()
def ea_get_charts(dataset: str) -> str:
    """Return structured chart series (axial counts, model breakdown, saturation curve) and Mosaic specs."""
    ds = _registry.get_dataset(dataset)
    return json.dumps(build_charts_payload(ds), indent=2)


@mcp.tool()
def ea_show_in_ui(
    dataset: str,
    tab: str | None = None,
    trace_id: str | None = None,
    turn: int | None = None,
    compare: list[str] | None = None,
    axial_code: str | None = None,
) -> str:
    """Navigate the user's open autopsy browser tab live via SSE to a specific trace, turn, comparison, or filtered slice."""
    payload: dict[str, Any] = {}
    if tab:
        payload["tab"] = tab
    if trace_id:
        payload["trace_id"] = trace_id
    if turn is not None:
        payload["turn"] = turn
    if compare:
        payload["compare"] = compare
    if axial_code:
        payload["axial_code"] = axial_code

    base = _remote_base() or f"http://{_settings.host}:{_settings.port}"
    try:
        r = httpx.post(f"{base}/api/v1/datasets/{dataset}/ui/focus", json=payload, headers=_api_headers(), timeout=10)
        r.raise_for_status()
        return r.text
    except Exception as exc:
        return json.dumps({"pushed": False, "note": f"No live UI server reachable at {base}: {exc}", "focus": payload})


_TRACE_ANALYSIS_COLS = {
    "trace_id",
    "task_id",
    "model",
    "outcome",
    "duration_s",
    "turn_count",
    "tool_error_count",
    "open_code_state",
    "review_status",
    "open_code",
    "axial_code",
    "axial_slug",
}


@mcp.tool()
async def ea_create_chart(
    dataset: str,
    title: str,
    chart_type: str = "barX",
    x: str = "count",
    y: str = "axial_code",
    color: str | None = "outcome",
    sql: str = "",
    rows: list[dict[str, Any]] | None = None,
    description: str = "",
    pin: bool = False,
) -> str:
    """Create an interactive Mosaic chart and push it live to the UI as a draggable Dashboard card.

    Three data modes:
    1. `trace_analysis` columns (`trace_id`, `task_id`, `model`, `outcome`, `duration_s`,
       `turn_count`, `tool_error_count`, `open_code_state`, `review_status`, `open_code`,
       `axial_code`, `axial_slug`) with `x="count"` or `y="count"`.
    2. Custom DataFusion `sql` whose SELECT columns match `x`, `y`, and optional `color`.
    3. Inline `rows` (list of dicts) — ideal for charting aggregated results from a Quail AI-SQL
       query (e.g. `[{"main_issue": "tool_blocker", "outcome": "fail", "count": 14}, ...]`).

    When pin=False, the chart appears as a live draggable card ready to drop onto the Dashboard.
    """
    ds = _registry.get_dataset(dataset)
    extra_labels = _inference.labels_for_sql(dataset, sql) if rows is None and not _settings.inference_provider else None
    uses_trace_analysis = (
        rows is None
        and extra_labels is None
        and not (_settings.inference_provider and sql.strip())
        and (x == "count" or x in _TRACE_ANALYSIS_COLS)
        and (y == "count" or y in _TRACE_ANALYSIS_COLS)
        and (not color or color in _TRACE_ANALYSIS_COLS)
    )

    has_color_field = False
    if rows is not None:
        inline_rows = json.loads(json.dumps(rows[:500], default=str))
        if color and inline_rows and color in inline_rows[0]:
            inline_rows.sort(key=lambda r: str(r.get(color, "")))
            has_color_field = True
        mark: dict[str, Any] = {
            "mark": chart_type,
            "data": inline_rows,
            "x": x,
            "y": y,
        }
        if has_color_field and color:
            mark["fill"] = color
        elif color and color.startswith("#"):
            mark["fill"] = color
        else:
            mark["fill"] = "#c41230"
        if chart_type == "barX" and inline_rows:
            mark["sort"] = {"y": "-x"}
    elif not uses_trace_analysis and sql.strip():
        try:
            if _settings.inference_provider:
                raw_rows = []
                async for batch, _ in _inference.execute_stream(
                    query_id=f"{dataset}:chart:{uuid4().hex}", sql=sql,
                    tables=await asyncio.to_thread(_inference.query_tables, ds, sql), task_kind="sql",
                ):
                    raw_rows.extend(batch)
            else:
                _, raw_rows = ds.execute_datafusion_sql(
                    sql, inference_labels=extra_labels
                )
            inline_rows = json.loads(json.dumps(raw_rows[:500], default=str))
        except Exception as exc:
            if _settings.inference_provider:
                return json.dumps({"error": str(exc)})
            inline_rows = []
        if color and inline_rows and color in inline_rows[0]:
            inline_rows.sort(key=lambda r: str(r.get(color, "")))
            has_color_field = True
        mark = {
            "mark": chart_type,
            "data": inline_rows,
            "x": x,
            "y": y,
        }
        if has_color_field and color:
            mark["fill"] = color
        elif color and color.startswith("#"):
            mark["fill"] = color
        else:
            mark["fill"] = "#c41230"
    else:
        mark = {
            "mark": chart_type,
            "data": {"from": "trace_analysis"},
            "x": {"count": None} if x == "count" else x,
            "y": {"count": None} if y == "count" else y,
        }
        if color:
            mark["fill"] = color
            has_color_field = not color.startswith("#")
        if chart_type == "barX" and x == "count":
            mark["sort"] = {"y": "-x"}

    plot_entries: list[dict[str, Any]] = [mark]
    if has_color_field:
        plot_entries.append({"legend": "color"})

    spec: dict[str, Any] = {
        "plot": plot_entries,
        "width": 520,
        "height": 220,
        "marginLeft": 135 if chart_type == "barX" else 50,
    }
    if chart_type == "barY":
        spec["xScale"] = "band"
    elif chart_type == "barX":
        spec["yScale"] = "band"
    if color == "outcome":
        spec["colorDomain"] = ["fail", "pass", "unknown"]
        spec["colorRange"] = ["#c41230", "#137a45", "#8a8787"]

    preview = {"title": title, "description": description, "sql": sql, "mosaic_spec": spec}
    base = _remote_base() or f"http://{_settings.host}:{_settings.port}"

    if pin:
        saved = await ds.save_pinned_chart(title=title, sql=sql, mosaic_spec=spec, description=description)
        try:
            httpx.post(f"{base}/api/v1/datasets/{dataset}/ui/focus", json={"tab": "dashboard"}, headers=_api_headers(), timeout=10)
        except Exception:
            pass
        return json.dumps({"pinned": True, "chart": saved}, indent=2)

    try:
        httpx.post(
            f"{base}/api/v1/datasets/{dataset}/ui/focus",
            json={"tab": "dashboard", "preview_chart": preview},
            headers=_api_headers(),
            timeout=10,
        )
    except Exception:
        pass
    return json.dumps(
        {
            "pinned": False,
            "preview_pushed": True,
            "chart": preview,
            "hint": "Chart is now visible in the user's Dashboard preview. Ask if they want to pin it with ea_pin_chart.",
        },
        indent=2,
    )


@mcp.tool()
async def ea_pin_chart(
    dataset: str,
    title: str,
    mosaic_spec: dict[str, Any],
    sql: str = "",
    description: str = "",
) -> str:
    """Pin an interactive Mosaic chart permanently to the dataset's Dashboard tab in LanceDB."""
    ds = _registry.get_dataset(dataset)
    saved = await ds.save_pinned_chart(title=title, sql=sql, mosaic_spec=mosaic_spec, description=description)
    return json.dumps(saved, indent=2)


@mcp.tool()
def ea_list_pinned_charts(dataset: str) -> str:
    """List all charts currently pinned to the dataset's Dashboard."""
    ds = _registry.get_dataset(dataset)
    return json.dumps({"dataset": dataset, "pinned_charts": ds.list_pinned_charts()}, indent=2)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
