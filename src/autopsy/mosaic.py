"""Mosaic SQL connector (DuckDB zero-copy over LanceDB Arrow tables) + consistent cross-filtered chart specs."""

from __future__ import annotations

import io
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.ipc as pa_ipc

from autopsy.store import TABLE_SCHEMAS, DatasetStore


def _build_trace_analysis_arrow(store: DatasetStore) -> pa.Table:
    """Build a clean denormalized Arrow table for interactive cross-filtering."""
    res = store.query_traces(limit=50_000)
    rows: list[dict[str, Any]] = []
    for r in res["rows"]:
        axials = r["axial_codes"]
        base = {
            "trace_id": r["trace_id"],
            "task_id": r["task_id"] or "",
            "model": r["model"] or "unknown",
            "outcome": r["outcome"] or "unknown",
            "duration_s": round(float(r["duration_ms"] or 0) / 1000.0, 2),
            "turn_count": int(r["turn_count"] or 0),
            "tool_error_count": int(r["tool_error_count"] or 0),
            "open_code_state": r["open_code_state"] or "uncoded",
            "review_status": r["review_status"] or "uncoded",
            "open_code": r["open_code"] or "none",
        }
        if axials:
            for ac in axials:
                rows.append({**base, "axial_code": ac["name"], "axial_slug": ac["slug"]})
        else:
            rows.append({**base, "axial_code": "Untagged", "axial_slug": "none"})

    schema = pa.schema(
        [
            pa.field("trace_id", pa.string()),
            pa.field("task_id", pa.string()),
            pa.field("model", pa.string()),
            pa.field("outcome", pa.string()),
            pa.field("duration_s", pa.float64()),
            pa.field("turn_count", pa.int32()),
            pa.field("tool_error_count", pa.int32()),
            pa.field("open_code_state", pa.string()),
            pa.field("review_status", pa.string()),
            pa.field("open_code", pa.string()),
            pa.field("axial_code", pa.string()),
            pa.field("axial_slug", pa.string()),
        ]
    )
    return pa.Table.from_pylist(rows, schema=schema)


def _build_saturation_arrow(store: DatasetStore) -> pa.Table:
    codes = sorted(
        [c for c in store.read_rows("codes") if c.get("is_active", True) and c.get("state") == "coded"],
        key=lambda c: c.get("seq_id", 0),
    )
    seen: set[str] = set()
    rows = [{"step": 0, "distinct_codes": 0}]
    for idx, c in enumerate(codes, 1):
        seen.add(c.get("raw_code") or "")
        rows.append({"step": idx, "distinct_codes": len(seen)})
    schema = pa.schema([pa.field("step", pa.int32()), pa.field("distinct_codes", pa.int32())])
    return pa.Table.from_pylist(rows, schema=schema)


class MosaicDuckDBPool:
    """Executes Mosaic RestConnector SQL queries over live LanceDB Arrow tables using DuckDB."""

    def __init__(self) -> None:
        self._analysis_cache: tuple[DatasetStore, tuple[int, ...], pa.Table] | None = None

    def _trace_analysis(self, store: DatasetStore, versions: tuple[int, ...]) -> pa.Table:
        if self._analysis_cache is not None:
            cached_store, cached_versions, cached_table = self._analysis_cache
            if cached_store is store and cached_versions == versions:
                return cached_table
        table = _build_trace_analysis_arrow(store)
        self._analysis_cache = (store, versions, table)
        return table

    def execute(self, store: DatasetStore, *, query_type: str, sql: str) -> bytes | None:
        con = duckdb.connect(":memory:")
        try:
            versions: list[int] | None = [] if "://" not in store.uri else None
            for name in TABLE_SCHEMAS:
                table = store.table(name)
                if versions is not None:
                    versions.append(table.version)
                con.register(name, table.to_arrow())
            analysis = (
                _build_trace_analysis_arrow(store) if versions is None else self._trace_analysis(store, tuple(versions))
            )
            con.register("trace_analysis", analysis)
            con.register("saturation_curve", _build_saturation_arrow(store))

            if query_type == "exec":
                con.execute(sql)
                return None

            rel = con.sql(sql)
            arrow_tbl = (
                rel.to_arrow_table()
                if hasattr(rel, "to_arrow_table")
                else rel.fetch_arrow_table()
            )
            if not isinstance(arrow_tbl, pa.Table):
                arrow_tbl = pa.table(arrow_tbl)
            sink = io.BytesIO()
            with pa_ipc.new_stream(sink, arrow_tbl.schema) as writer:
                writer.write_table(arrow_tbl)
            return sink.getvalue()
        finally:
            con.close()


def build_mosaic_specs(store: DatasetStore, *, show_annotations: bool = True) -> dict[str, dict[str, Any]]:
    """Declarative cross-filtered Mosaic JSON specs with ONE consistent semantic palette:
    crimson (#c41230) = fail, forest green (#137a45) = pass, grey (#8a8787) = unknown.
    """
    sat_tbl = _build_saturation_arrow(store)
    max_distinct = max(sat_tbl.column("distinct_codes").to_pylist() or [0])

    outcome_scale = {
        "colorDomain": ["fail", "pass", "unknown"],
        "colorRange": ["#c41230", "#137a45", "#8a8787"],
    }

    # 1. Interactive cross-filtered Axial Code × Model × Turns (consistent outcome colors everywhere)
    model_breakdown_spec: dict[str, Any] = {
        "params": {
            "brush": {"select": "crossfilter"},
        },
        "vconcat": [
            {
                "hconcat": [
                    {
                        "plot": [
                            {
                                "mark": "barX",
                                "data": {"from": "trace_analysis", "filterBy": "$brush"},
                                "x": {"count": None},
                                "y": "axial_code",
                                "fill": "outcome",
                                "sort": {"y": "-x"},
                            },
                            {"select": "toggleY", "as": "$brush"},
                            {"select": "highlight", "by": "$brush", "fillOpacity": 0.22},
                        ],
                        **outcome_scale,
                        "width": 465,
                        "height": 195,
                        "marginLeft": 215,
                        "xLabel": "Traces",
                        "yLabel": None,
                        "xTickFormat": "d",
                    },
                    {
                        "plot": [
                            {
                                "mark": "barY",
                                "data": {"from": "trace_analysis", "filterBy": "$brush"},
                                "x": "model",
                                "y": {"count": None},
                                "fill": "outcome",
                            },
                            {"select": "toggleX", "as": "$brush"},
                            {"select": "highlight", "by": "$brush", "fillOpacity": 0.22},
                        ],
                        **outcome_scale,
                        "width": 270,
                        "height": 195,
                        "xLabel": "Model",
                        "yLabel": "Traces",
                        "yTickFormat": "d",
                    },
                ]
            },
            {
                "plot": [
                    {
                        "mark": "rectY",
                        "data": {"from": "trace_analysis", "filterBy": "$brush"},
                        "x": {"bin": "turn_count", "maxbins": 10},
                        "y": {"count": None},
                        "fill": "outcome",
                        "inset": 0.5,
                    },
                    {"select": "intervalX", "as": "$brush"},
                ],
                **outcome_scale,
                "width": 660,
                "height": 130,
                "xLabel": "Turn count (drag to brush)",
                "yLabel": "Traces",
                "yTickFormat": "d",
            },
        ],
    }

    # 2. Focused Axial Code bar chart
    axial_counts_spec: dict[str, Any] = {
        "params": {"pick": {"select": "crossfilter"}},
        "plot": [
            {
                "mark": "barX",
                "data": {"from": "trace_analysis"},
                "x": {"count": None},
                "y": "axial_code",
                "fill": "outcome",
                "sort": {"y": "-x"},
            },
            {"select": "toggleY", "as": "$pick"},
            {"select": "highlight", "by": "$pick", "fillOpacity": 0.22},
        ],
        **outcome_scale,
        "width": 520,
        "height": 185,
        "marginLeft": 215,
        "xLabel": "Traces",
        "yLabel": None,
        "xTickFormat": "d",
    }

    # 3. Open-Coding Saturation Curve
    sat_marks: list[dict[str, Any]] = [
        {
            "mark": "lineY",
            "data": {"from": "saturation_curve"},
            "x": "step",
            "y": "distinct_codes",
            "stroke": "#c41230",
            "strokeWidth": 2,
        },
        {
            "mark": "dot",
            "data": {"from": "saturation_curve"},
            "x": "step",
            "y": "distinct_codes",
            "fill": "#c41230",
            "r": 3.5,
        },
    ]
    if show_annotations and max_distinct > 0:
        sat_marks.append(
            {
                "mark": "ruleY",
                "data": [max_distinct],
                "stroke": "#137a45",
                "strokeDasharray": "4 3",
            }
        )

    saturation_spec: dict[str, Any] = {
        "plot": sat_marks,
        "width": 460,
        "height": 195,
        "xLabel": "Coded traces reviewed",
        "yLabel": "Distinct open codes",
        "xTickFormat": "d",
        "yTickFormat": "d",
    }

    return {
        "model-breakdown": model_breakdown_spec,
        "axial-counts": axial_counts_spec,
        "saturation": saturation_spec,
    }
