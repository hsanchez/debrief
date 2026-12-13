"""LanceDB + Apache DataFusion storage layer for autopsy."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datafusion
import lancedb
import pyarrow as pa

from autopsy.schemas import (
    ANNOTATIONS_SCHEMA,
    AXIAL_CODES_SCHEMA,
    CODES_SCHEMA,
    PROMPT_VERSIONS_SCHEMA,
    RUNS_SCHEMA,
    SAVED_QUERIES_SCHEMA,
    SPANS_SCHEMA,
    TRACE_AXIAL_CODES_SCHEMA,
    TRACE_COMPARISONS_SCHEMA,
    TRACE_REVIEWS_SCHEMA,
    TRACES_SCHEMA,
)

TABLE_SCHEMAS: dict[str, pa.Schema] = {
    "traces": TRACES_SCHEMA,
    "spans": SPANS_SCHEMA,
    "annotations": ANNOTATIONS_SCHEMA,
    "prompt_versions": PROMPT_VERSIONS_SCHEMA,
    "runs": RUNS_SCHEMA,
    "codes": CODES_SCHEMA,
    "axial_codes": AXIAL_CODES_SCHEMA,
    "trace_axial_codes": TRACE_AXIAL_CODES_SCHEMA,
    "trace_comparisons": TRACE_COMPARISONS_SCHEMA,
    "saved_queries": SAVED_QUERIES_SCHEMA,
    "trace_reviews": TRACE_REVIEWS_SCHEMA,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or f"code_{uuid.uuid4().hex[:6]}"


def _escape_sql_str(val: str) -> str:
    return val.replace("'", "''")


class DatasetStore:
    """Wrapper around one LanceDB dataset directory (10 open Lance tables)."""

    def __init__(self, slug: str, uri: str) -> None:
        self.slug = slug
        self.uri = uri
        self._lock = asyncio.Lock()
        if not uri.startswith(("s3://", "gs://", "az://", "db://")):
            Path(uri).mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(uri)
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        existing = set(self.db.list_tables().tables)
        for name, schema in TABLE_SCHEMAS.items():
            if name not in existing:
                empty = pa.Table.from_pylist([], schema=schema)
                self.db.create_table(name, data=empty, schema=schema)

    def table(self, name: str):
        return self.db.open_table(name)

    def read_arrow(self, name: str) -> pa.Table:
        return self.table(name).to_arrow()

    def read_rows(self, name: str) -> list[dict[str, Any]]:
        return self.read_arrow(name).to_pylist()

    def _replace_table(self, name: str, rows: list[dict[str, Any]]) -> None:
        schema = TABLE_SCHEMAS[name]
        tbl = pa.Table.from_pylist(rows, schema=schema)
        self.db.create_table(name, data=tbl, schema=schema, mode="overwrite")

    def refresh_indexes(self) -> None:
        """Create/refresh Lance scalar and Tantivy FTS indexes when rows exist."""
        traces_tbl = self.table("traces")
        if traces_tbl.count_rows() > 0:
            for col in ("trace_id", "task_id"):
                try:
                    traces_tbl.create_index(col, config=lancedb.index.BTree(), replace=True)
                except Exception:
                    pass
            for col in ("outcome", "model", "status", "source_format"):
                try:
                    traces_tbl.create_index(col, config=lancedb.index.Bitmap(), replace=True)
                except Exception:
                    pass
            try:
                traces_tbl.create_index("outcome_text", config=lancedb.index.FTS(), replace=True)
            except Exception:
                pass
        spans_tbl = self.table("spans")
        if spans_tbl.count_rows() > 0:
            try:
                spans_tbl.create_index("trace_id", config=lancedb.index.BTree(), replace=True)
            except Exception:
                pass

    # -----------------------------------------------------------------------
    # Batch Import (Traces + Spans)
    # -----------------------------------------------------------------------

    def add_traces_and_spans(
        self,
        trace_rows: list[dict[str, Any]],
        span_rows: list[dict[str, Any]],
    ) -> dict[str, int]:
        if not trace_rows:
            return {"imported_traces": 0, "skipped_duplicates": 0, "imported_spans": 0}

        existing_traces = self.read_rows("traces")
        existing_ext = {r["external_id"] for r in existing_traces if r.get("external_id")}

        new_traces: list[dict[str, Any]] = []
        new_trace_ids: set[str] = set()
        skipped = 0
        for row in trace_rows:
            ext_id = row.get("external_id") or row["trace_id"]
            if ext_id in existing_ext:
                skipped += 1
                continue
            existing_ext.add(ext_id)
            new_traces.append(row)
            new_trace_ids.add(row["trace_id"])

        new_spans = [s for s in span_rows if s["trace_id"] in new_trace_ids]

        if new_traces:
            self.table("traces").add(pa.Table.from_pylist(new_traces, schema=TRACES_SCHEMA))
        if new_spans:
            self.table("spans").add(pa.Table.from_pylist(new_spans, schema=SPANS_SCHEMA))

        self.refresh_indexes()
        return {
            "imported_traces": len(new_traces),
            "skipped_duplicates": skipped,
            "imported_spans": len(new_spans),
        }

    # -----------------------------------------------------------------------
    # Trace Queries + Open Code / Axial Code Joins
    # -----------------------------------------------------------------------

    def _latest_prompt_version_id(self) -> str | None:
        pvs = self.read_rows("prompt_versions")
        open_pvs = [p for p in pvs if p.get("kind") == "open_code"]
        if not open_pvs:
            return None
        open_pvs.sort(key=lambda p: p.get("version_num", 0), reverse=True)
        return open_pvs[0]["prompt_version_id"]

    def _active_codes_by_trace(self) -> dict[str, dict[str, Any]]:
        rows = self.read_rows("codes")
        by_trace: dict[str, dict[str, Any]] = {}
        for r in rows:
            if not r.get("is_active", True):
                continue
            tid = r["trace_id"]
            prev = by_trace.get(tid)
            if prev is None or r.get("seq_id", 0) > prev.get("seq_id", 0):
                # Recognize inconclusive handoffs saved by earlier runs.
                if r.get("state") == "no_issue" and (r.get("explanation") or "").endswith(
                    " Handoff review was inconclusive."
                ):
                    r = {**r, "state": "review_unavailable"}
                by_trace[tid] = r
        return by_trace

    def _axial_by_trace(self) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
        axial_rows = self.read_rows("axial_codes")
        active_axial = [a for a in axial_rows if a.get("status") == "active"]
        axial_by_id = {a["axial_code_id"]: a for a in active_axial}
        links = self.read_rows("trace_axial_codes")

        by_trace: dict[str, list[dict[str, Any]]] = {}
        for link in links:
            ac = axial_by_id.get(link["axial_code_id"])
            if not ac:
                continue
            by_trace.setdefault(link["trace_id"], []).append(
                {
                    "axial_code_id": ac["axial_code_id"],
                    "slug": ac["slug"],
                    "name": ac["name"],
                    "confidence": link.get("confidence"),
                    "evidence_turn": link.get("evidence_turn"),
                    "evidence_quote": link.get("evidence_quote") or "",
                    "source": link.get("source") or "",
                }
            )
        return by_trace, active_axial

    def _annotation_counts_by_trace(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for a in self.read_rows("annotations"):
            tid = a["trace_id"]
            counts[tid] = counts.get(tid, 0) + 1
        return counts

    def _ai_review_counts_by_trace(self) -> dict[str, int]:
        """Count distinct prompt versions / AI passes that have evaluated each trace."""
        seen: dict[str, set[str]] = {}
        for r in self.read_rows("codes"):
            tid = r["trace_id"]
            key = r.get("prompt_version_id") or r.get("run_id") or "default"
            seen.setdefault(tid, set()).add(key)
        return {tid: len(keys) for tid, keys in seen.items()}

    def _reviews_by_trace(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for r in self.read_rows("trace_reviews"):
            out[r["trace_id"]] = r
        return out

    async def record_human_view(self, trace_id: str) -> dict[str, Any]:
        async with self._lock:
            rows = self.read_rows("trace_reviews")
            now = utc_now()
            found = None
            for r in rows:
                if r["trace_id"] == trace_id:
                    r["human_views"] = int(r.get("human_views") or 0) + 1
                    r["updated_at"] = now
                    found = r
                    break
            if found is None:
                found = {
                    "trace_id": trace_id,
                    "human_views": 1,
                    "code_review_status": "",
                    "updated_at": now,
                }
                rows.append(found)
            self._replace_table("trace_reviews", rows)
            return found

    async def review_open_codes(
        self,
        *,
        trace_ids: list[str],
        raw_code: str | None = None,
        status: str = "accepted",
    ) -> dict[str, Any]:
        """Accept or dismiss AI-generated open codes for one or many traces (or by raw_code)."""
        async with self._lock:
            targets = set(trace_ids)
            all_codes = self.read_rows("codes")
            if raw_code:
                for c in all_codes:
                    if c.get("is_active", True) and c.get("raw_code") == raw_code:
                        targets.add(c["trace_id"])

            if not targets:
                return {"updated": 0, "status": status}

            now = utc_now()
            if status == "dismissed":
                # Deactivate the AI-generated open codes for dismissed traces so they become uncoded
                for c in all_codes:
                    if c["trace_id"] in targets and c.get("is_active", True):
                        c["is_active"] = False
                self._replace_table("codes", all_codes)

            rev_rows = self.read_rows("trace_reviews")
            by_tid = {r["trace_id"]: r for r in rev_rows}
            for tid in targets:
                if tid in by_tid:
                    by_tid[tid]["code_review_status"] = "" if status == "dismissed" else status
                    by_tid[tid]["updated_at"] = now
                else:
                    by_tid[tid] = {
                        "trace_id": tid,
                        "human_views": 0,
                        "code_review_status": "" if status == "dismissed" else status,
                        "updated_at": now,
                    }
            self._replace_table("trace_reviews", list(by_tid.values()))
            return {"updated": len(targets), "status": status, "trace_ids": sorted(targets)}

    async def clear_open_codes(self, *, only_ai_drafts: bool = False) -> dict[str, Any]:
        """Clear all open codes (or only unaccepted AI-generated draft codes), preserving human notes."""
        async with self._lock:
            all_codes = self.read_rows("codes")
            rev_rows = self.read_rows("trace_reviews")
            now = utc_now()

            if only_ai_drafts:
                accepted_tids = {
                    r["trace_id"]
                    for r in rev_rows
                    if (r.get("code_review_status") or "") == "accepted"
                }
                dismissed = 0
                for c in all_codes:
                    if c.get("is_active", True) and c["trace_id"] not in accepted_tids:
                        c["is_active"] = False
                        dismissed += 1
                self._replace_table("codes", all_codes)
                return {"cleared": dismissed, "only_ai_drafts": True}

            active_count = sum(1 for c in all_codes if c.get("is_active", True))
            self._replace_table("codes", [])
            for r in rev_rows:
                if r.get("code_review_status"):
                    r["code_review_status"] = ""
                    r["updated_at"] = now
            self._replace_table("trace_reviews", rev_rows)
            return {"cleared": active_count, "only_ai_drafts": False}

    def query_traces(
        self,
        *,
        outcome: str | None = None,
        model: str | None = None,
        axial_code: str | None = None,
        open_code_state: str | None = None,
        review_status: str | None = None,
        q: str | None = None,
        sort: str = "ingested_at_desc",
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        all_traces = self.read_rows("traces")
        codes_by_trace = self._active_codes_by_trace()
        axial_by_trace, active_axial = self._axial_by_trace()
        note_counts = self._annotation_counts_by_trace()
        ai_review_counts = self._ai_review_counts_by_trace()
        reviews_by_trace = self._reviews_by_trace()
        latest_pv_id = self._latest_prompt_version_id()

        # Optional Lance FTS narrowing when query string is given
        fts_ids: set[str] | None = None
        if q and q.strip():
            q_str = q.strip()
            try:
                fts_df = self.table("traces").search(q_str, query_type="fts").limit(1000).to_arrow()
                fts_ids = set(fts_df.column("trace_id").to_pylist())
            except Exception:
                needle = q_str.lower()
                fts_ids = {
                    t["trace_id"]
                    for t in all_traces
                    if needle in (t.get("outcome_text") or "").lower()
                    or needle in (t.get("summary") or "").lower()
                    or needle in (t.get("task_id") or "").lower()
                    or needle in (t.get("trace_id") or "").lower()
                }

        enriched: list[dict[str, Any]] = []
        for t in all_traces:
            tid = t["trace_id"]
            code_row = codes_by_trace.get(tid)
            if code_row is None:
                oc_state = "uncoded"
                oc_val = None
                oc_pass = None
                ev_turn = None
                ev_quote = ""
                oc_expl = ""
            else:
                oc_state = code_row.get("state") or "coded"
                oc_val = code_row.get("raw_code") if oc_state == "coded" else None
                oc_pass = (
                    "latest"
                    if not latest_pv_id or code_row.get("prompt_version_id") == latest_pv_id
                    else "older"
                )
                ev_turn = code_row.get("evidence_turn") or None
                ev_quote = code_row.get("evidence_quote") or ""
                oc_expl = code_row.get("explanation") or ""

            t_axials = axial_by_trace.get(tid, [])
            try:
                timeline = json.loads(t.get("span_timeline_json") or "[]")
            except Exception:
                timeline = []

            # Overlay Quail evidence turn onto sparkline segments
            ev_turns = {a["evidence_turn"] for a in t_axials if a.get("evidence_turn")}
            if ev_turn:
                ev_turns.add(ev_turn)
            for seg in timeline:
                if seg.get("turn") in ev_turns:
                    seg["kind"] = "evidence"

            rev = reviews_by_trace.get(tid) or {}
            human_views = int(rev.get("human_views") or 0)
            ai_passes = ai_review_counts.get(tid, 0)
            n_notes = note_counts.get(tid, 0)
            explicit_rev = rev.get("code_review_status") or ""

            if oc_state == "uncoded":
                r_status = "accepted" if n_notes > 0 else "uncoded"
            elif oc_state in ("no_issue", "review_unavailable"):
                r_status = oc_state
            elif explicit_rev == "accepted" or n_notes > 0:
                r_status = "accepted"
            elif oc_pass == "older":
                r_status = "stale"
            else:
                r_status = "ai_draft"

            raw_summary = t.get("summary", "") or ""
            if re.match(r"^\[[^\]]+\]\s+score\s+[0-9.]+", raw_summary):
                # Clean up legacy synthetic OpenClaw summary strings from previously cached DBs
                btxt = t.get("behavior_text") or ""
                lines_clean = [
                    ln.strip()
                    for ln in btxt.splitlines()
                    if ln.strip()
                    and not ln.strip().startswith("[")
                    and "restricted, non-interactive environment" not in ln.lower()
                ]
                raw_summary = " ".join(" ".join(lines_clean).split())[:160] if lines_clean else ""

            enriched.append(
                {
                    "trace_id": tid,
                    "external_id": t.get("external_id", ""),
                    "source_format": t.get("source_format", ""),
                    "task_id": t.get("task_id", ""),
                    "model": t.get("model", ""),
                    "agent_name": t.get("agent_name", ""),
                    "status": t.get("status", "ok"),
                    "outcome": t.get("outcome", ""),
                    "reward": t.get("reward"),
                    "duration_ms": t.get("duration_ms", 0),
                    "tokens_in": t.get("tokens_in", 0),
                    "tokens_out": t.get("tokens_out", 0),
                    "tokens_reasoning": t.get("tokens_reasoning", 0),
                    "cost_usd": t.get("cost_usd", 0.0),
                    "turn_count": t.get("turn_count", 0),
                    "tool_call_count": t.get("tool_call_count", 0),
                    "tool_error_count": t.get("tool_error_count", 0),
                    "summary": raw_summary,
                    "metadata": json.loads(t.get("metadata_json") or "{}"),
                    "span_timeline": timeline,
                    "open_code_state": oc_state,
                    "open_code": oc_val,
                    "open_code_pass": oc_pass,
                    "open_code_explanation": oc_expl,
                    "review_status": r_status,
                    "human_views": human_views,
                    "ai_review_count": ai_passes,
                    "evidence_turn": ev_turn,
                    "evidence_quote": ev_quote,
                    "axial_codes": t_axials,
                    "note_count": n_notes,
                    "started_at": t.get("started_at", ""),
                    "ingested_at": t.get("ingested_at", ""),
                }
            )

        # Compute filter counts across full dataset
        outcome_counts: dict[str, int] = {}
        model_counts: dict[str, int] = {}
        open_state_counts: dict[str, int] = {}
        review_status_counts: dict[str, int] = {}
        axial_counts: dict[str, int] = {a["slug"]: 0 for a in active_axial}
        axial_none_count = 0

        for row in enriched:
            out = row["outcome"] or "unknown"
            outcome_counts[out] = outcome_counts.get(out, 0) + 1
            mdl = row["model"] or "unknown"
            model_counts[mdl] = model_counts.get(mdl, 0) + 1
            st = row["open_code_state"]
            open_state_counts[st] = open_state_counts.get(st, 0) + 1
            rs = row["review_status"]
            review_status_counts[rs] = review_status_counts.get(rs, 0) + 1
            if not row["axial_codes"]:
                axial_none_count += 1
            else:
                for ac in row["axial_codes"]:
                    axial_counts[ac["slug"]] = axial_counts.get(ac["slug"], 0) + 1

        # Apply active filters
        filtered: list[dict[str, Any]] = []
        for row in enriched:
            if fts_ids is not None and row["trace_id"] not in fts_ids:
                continue
            if outcome and outcome != "all" and row["outcome"] != outcome:
                continue
            if model and model != "all" and row["model"] != model:
                continue
            if open_code_state and open_code_state != "all" and row["open_code_state"] != open_code_state:
                continue
            if review_status and review_status != "all" and row["review_status"] != review_status:
                continue
            if axial_code and axial_code != "all":
                slugs = {a["slug"] for a in row["axial_codes"]}
                if axial_code == "none":
                    if slugs:
                        continue
                elif axial_code not in slugs:
                    continue
            filtered.append(row)

        # Sort
        reverse = sort.endswith("_desc")
        sort_key = sort.removesuffix("_desc").removesuffix("_asc")
        filtered.sort(key=lambda r: (r.get(sort_key) is None, r.get(sort_key) or ""), reverse=reverse)

        total = len(filtered)
        page = filtered[offset : offset + limit]

        return {
            "dataset": self.slug,
            "total_dataset_traces": len(enriched),
            "total_count": total,
            "offset": offset,
            "limit": limit,
            "filters": {
                "outcome": [{"value": k, "count": v} for k, v in sorted(outcome_counts.items())],
                "model": [{"value": k, "count": v} for k, v in sorted(model_counts.items())],
                "open_code_state": [
                    {"value": k, "count": open_state_counts.get(k, 0)}
                    for k in ("coded", "uncoded", "no_issue", "review_unavailable")
                ],
                "review_status": [
                    {"value": k, "count": review_status_counts.get(k, 0)}
                    for k in ("accepted", "ai_draft", "stale", "uncoded", "no_issue", "review_unavailable")
                ],
                "axial_codes": [
                    {
                        "axial_code_id": a["axial_code_id"],
                        "slug": a["slug"],
                        "name": a["name"],
                        "count": axial_counts.get(a["slug"], 0),
                    }
                    for a in active_axial
                ],
                "axial_none_count": axial_none_count,
            },
            "rows": page,
        }

    def get_trace_detail(
        self, trace_id: str, *, include_behavior_text: bool = False
    ) -> dict[str, Any] | None:
        """Return trace details, with the behavioral digest for internal comparison when requested."""
        safe_id = _escape_sql_str(trace_id)
        rows = self.table("traces").search().where(f"trace_id = '{safe_id}'").limit(1).to_arrow().to_pylist()
        if not rows:
            return None
        t = rows[0]

        spans = (
            self.table("spans")
            .search()
            .where(f"trace_id = '{safe_id}'")
            .limit(10000)
            .to_arrow()
            .to_pylist()
        )
        spans.sort(key=lambda s: (s.get("turn_number", 0), s.get("seq", 0)))

        annotations = [a for a in self.read_rows("annotations") if a["trace_id"] == trace_id]
        annotations.sort(key=lambda a: a.get("created_at", ""), reverse=True)

        codes_by_trace = self._active_codes_by_trace()
        code_row = codes_by_trace.get(trace_id)
        latest_pv_id = self._latest_prompt_version_id()

        axial_by_trace, _ = self._axial_by_trace()
        t_axials = axial_by_trace.get(trace_id, [])

        try:
            timeline = json.loads(t.get("span_timeline_json") or "[]")
        except Exception:
            timeline = []

        ev_details: dict[int, tuple[str, str]] = {}
        if code_row and code_row.get("evidence_turn") and code_row.get("raw_code"):
            rc = code_row["raw_code"]
            prefix = "Starting point of " if ("loop" in rc or "thrash" in rc) else ""
            ev_details[code_row["evidence_turn"]] = (
                f"{prefix}{rc}",
                code_row.get("explanation") or code_row.get("evidence_quote") or "",
            )
        for a in t_axials:
            if a.get("evidence_turn") and a["evidence_turn"] not in ev_details:
                slug = a["slug"]
                prefix = "Starting point of " if ("loop" in slug or "thrash" in slug) else ""
                ev_details[a["evidence_turn"]] = (
                    f"{prefix}{a['name']}",
                    a.get("evidence_quote") or "",
                )
        ev_turns = set(ev_details.keys())
        for seg in timeline:
            if seg.get("turn") in ev_turns:
                seg["kind"] = "evidence"
                seg["label"] = ev_details[seg["turn"]][0]

        # Group spans into clean sequential turns 1..N (never skipping turns!)
        turns_map: dict[int, list[dict[str, Any]]] = {}
        for s in spans:
            tn = s.get("turn_number") or 1
            turns_map.setdefault(tn, []).append(s)

        turns: list[dict[str, Any]] = []
        for tn in sorted(turns_map.keys()):
            turn_spans = turns_map[tn]
            role = "User" if any(s["kind"] == "user" for s in turn_spans) else (
                "System" if all(s["kind"] == "system" for s in turn_spans) else "Assistant"
            )
            has_err = any(s.get("is_error") for s in turn_spans)
            is_ev = tn in ev_turns
            ev_lbl, ev_expl = ev_details.get(tn, ("", ""))
            kind = "evidence" if is_ev else ("error" if has_err else ("tool" if any(s["kind"] in ("tool_call", "tool_result") for s in turn_spans) else "normal"))
            turns.append(
                {
                    "turn": tn,
                    "role": role,
                    "kind": kind,
                    "is_evidence": is_ev,
                    "evidence_label": ev_lbl,
                    "evidence_explanation": ev_expl,
                    "has_error": has_err,
                    "spans": turn_spans,
                }
            )

        # Find partner traces sharing the same task_id for quick Compare
        task_id = t.get("task_id") or ""
        compare_candidates: list[dict[str, Any]] = []
        if task_id:
            safe_task = _escape_sql_str(task_id)
            siblings = (
                self.table("traces")
                .search()
                .where(f"task_id = '{safe_task}'")
                .select(["trace_id", "model", "outcome", "duration_ms"])
                .limit(50)
                .to_arrow()
                .to_pylist()
            )
            for other in siblings:
                if other["trace_id"] != trace_id:
                    compare_candidates.append(
                        {
                            "trace_id": other["trace_id"],
                            "model": other.get("model", ""),
                            "outcome": other.get("outcome", ""),
                            "duration_ms": other.get("duration_ms", 0),
                        }
                    )

        rev = self._reviews_by_trace().get(trace_id) or {}
        human_views = int(rev.get("human_views") or 0)
        ai_passes = self._ai_review_counts_by_trace().get(trace_id, 0)
        oc_state = "uncoded" if code_row is None else (code_row.get("state") or "coded")
        oc_pass = (
            None
            if code_row is None
            else ("latest" if not latest_pv_id or code_row.get("prompt_version_id") == latest_pv_id else "older")
        )
        explicit_rev = rev.get("code_review_status") or ""
        if oc_state == "uncoded":
            r_status = "accepted" if annotations else "uncoded"
        elif oc_state in ("no_issue", "review_unavailable"):
            r_status = oc_state
        elif explicit_rev == "accepted" or annotations:
            r_status = "accepted"
        elif oc_pass == "older":
            r_status = "stale"
        else:
            r_status = "ai_draft"

        return {
            "trace_id": trace_id,
            "external_id": t.get("external_id", ""),
            "source_format": t.get("source_format", ""),
            "task_id": task_id,
            "model": t.get("model", ""),
            "agent_name": t.get("agent_name", ""),
            "status": t.get("status", "ok"),
            "outcome": t.get("outcome", ""),
            "reward": t.get("reward"),
            "duration_ms": t.get("duration_ms", 0),
            "tokens_in": t.get("tokens_in", 0),
            "tokens_out": t.get("tokens_out", 0),
            "tokens_reasoning": t.get("tokens_reasoning", 0),
            "cost_usd": t.get("cost_usd", 0.0),
            "turn_count": len(turns),
            "tool_call_count": t.get("tool_call_count", 0),
            "tool_error_count": t.get("tool_error_count", 0),
            "summary": t.get("summary", ""),
            "metadata": json.loads(t.get("metadata_json") or "{}"),
            "span_timeline": timeline,
            "open_code_state": oc_state,
            "open_code": None if code_row is None or code_row.get("state") != "coded" else code_row.get("raw_code"),
            "open_code_pass": oc_pass,
            "open_code_explanation": "" if code_row is None else (code_row.get("explanation") or ""),
            "review_status": r_status,
            "human_views": human_views,
            "ai_review_count": ai_passes,
            "evidence_turn": None if code_row is None else (code_row.get("evidence_turn") or None),
            "axial_codes": t_axials,
            "annotations": annotations,
            "turns": turns,
            "compare_candidates": compare_candidates,
            **({"behavior_text": t.get("behavior_text") or ""} if include_behavior_text else {}),
        }

    # -----------------------------------------------------------------------
    # Annotations (Full CRUD)
    # -----------------------------------------------------------------------

    def list_annotations(self, trace_id: str | None = None) -> list[dict[str, Any]]:
        rows = self.read_rows("annotations")
        if trace_id:
            rows = [r for r in rows if r["trace_id"] == trace_id]
        rows.sort(key=lambda r: r.get("created_at", ""), reverse=True)
        return rows

    async def add_annotation(self, row: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            now = utc_now()
            full = {
                "annotation_id": row.get("annotation_id") or f"ann_{uuid.uuid4().hex[:10]}",
                "trace_id": row["trace_id"],
                "span_id": row.get("span_id", ""),
                "turn_number": int(row.get("turn_number") or 0),
                "char_start": int(row.get("char_start") or 0),
                "char_end": int(row.get("char_end") or 0),
                "quoted_excerpt": row.get("quoted_excerpt", ""),
                "author": row.get("author", "analyst"),
                "note_text": row["note_text"],
                "suggested_code": row.get("suggested_code", ""),
                "outcome_override": row.get("outcome_override", ""),
                "is_exemplar": bool(row.get("is_exemplar", True)),
                "created_at": now,
                "updated_at": now,
            }
            self.table("annotations").add(pa.Table.from_pylist([full], schema=ANNOTATIONS_SCHEMA))
            return full

    async def update_annotation(self, annotation_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
        async with self._lock:
            rows = self.read_rows("annotations")
            updated: dict[str, Any] | None = None
            for r in rows:
                if r["annotation_id"] == annotation_id:
                    for k, v in patch.items():
                        if v is not None and k in r:
                            r[k] = v
                    r["updated_at"] = utc_now()
                    updated = r
                    break
            if updated is None:
                return None
            self._replace_table("annotations", rows)
            return updated

    async def delete_annotation(self, annotation_id: str) -> bool:
        async with self._lock:
            rows = self.read_rows("annotations")
            kept = [r for r in rows if r["annotation_id"] != annotation_id]
            if len(kept) == len(rows):
                return False
            self._replace_table("annotations", kept)
            return True

    # -----------------------------------------------------------------------
    # Prompt Versions, Runs, and Streamed Open Codes
    # -----------------------------------------------------------------------

    async def add_prompt_version(self, pv: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            existing = self.read_rows("prompt_versions")
            next_num = max((r.get("version_num", 0) for r in existing), default=0) + 1
            row = {
                "prompt_version_id": pv.get("prompt_version_id") or f"pv_{uuid.uuid4().hex[:10]}",
                "parent_version_id": pv.get("parent_version_id", ""),
                "version_num": next_num,
                "kind": pv.get("kind", "open_code"),
                "instruction_text": pv["instruction_text"],
                "exemplar_ids_json": json.dumps(pv.get("exemplar_ids", [])),
                "compiled_sql": pv["compiled_sql"],
                "max_tokens": int(pv.get("max_tokens", 48)),
                "prompt_hash": pv["prompt_hash"],
                "created_by": pv.get("created_by", "system"),
                "created_at": utc_now(),
            }
            self.table("prompt_versions").add(pa.Table.from_pylist([row], schema=PROMPT_VERSIONS_SCHEMA))
            return row

    def list_prompt_versions(self) -> list[dict[str, Any]]:
        rows = self.read_rows("prompt_versions")
        rows.sort(key=lambda r: r.get("version_num", 0), reverse=True)
        return rows

    async def upsert_run(self, run: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            rows = self.read_rows("runs")
            found = False
            for idx, r in enumerate(rows):
                if r["run_id"] == run["run_id"]:
                    rows[idx] = {**r, **run}
                    found = True
                    break
            if not found:
                rows.append(run)
            self._replace_table("runs", rows)
            return run

    def list_runs(self) -> list[dict[str, Any]]:
        rows = self.read_rows("runs")
        rows.sort(key=lambda r: r.get("created_at", ""), reverse=True)
        return rows

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        for r in self.read_rows("runs"):
            if r["run_id"] == run_id:
                return r
        return None

    async def append_code_batch(self, batch_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Append a batch of streamed open codes from Quail and assign monotonic seq_id."""
        if not batch_rows:
            return []
        async with self._lock:
            existing = self.read_rows("codes")
            next_seq = max((r.get("seq_id", 0) for r in existing), default=0) + 1
            new_trace_ids = {r["trace_id"] for r in batch_rows}

            # Deactivate older active code for traces in this fresh batch
            updated_existing: list[dict[str, Any]] = []
            for r in existing:
                if r["trace_id"] in new_trace_ids and r.get("is_active", True):
                    r = {**r, "is_active": False}
                updated_existing.append(r)

            stamped: list[dict[str, Any]] = []
            now = utc_now()
            for r in batch_rows:
                item = {
                    "seq_id": next_seq,
                    "run_id": r["run_id"],
                    "prompt_version_id": r.get("prompt_version_id", ""),
                    "trace_id": r["trace_id"],
                    "span_id": r.get("span_id", ""),
                    "evidence_turn": int(r.get("evidence_turn") or 0),
                    "state": r.get("state", "coded"),
                    "raw_code": r.get("raw_code", ""),
                    "explanation": r.get("explanation", ""),
                    "evidence_quote": r.get("evidence_quote", ""),
                    "is_active": True,
                    "created_at": now,
                }
                stamped.append(item)
                next_seq += 1

            self._replace_table("codes", updated_existing + stamped)
            return stamped

    def list_active_open_codes(self) -> list[dict[str, Any]]:
        by_trace = self._active_codes_by_trace()
        reviews = self._reviews_by_trace()
        grouped: dict[str, dict[str, Any]] = {}
        for tid, r in by_trace.items():
            if r.get("state") != "coded" or not r.get("raw_code"):
                continue
            code = r["raw_code"]
            g = grouped.setdefault(
                code,
                {
                    "raw_code": code,
                    "count": 0,
                    "accepted_count": 0,
                    "sample_trace_id": tid,
                    "sample_turn": r.get("evidence_turn") or None,
                    "sample_explanation": r.get("explanation", ""),
                    "trace_ids": [],
                    "hits": [],
                },
            )
            g["count"] += 1
            if (reviews.get(tid) or {}).get("code_review_status") == "accepted":
                g["accepted_count"] += 1
            g["trace_ids"].append(tid)
            g["hits"].append({"trace_id": tid, "turn": r.get("evidence_turn") or None})
        result = list(grouped.values())
        for g in result:
            g["hits"].sort(key=lambda h: h["trace_id"])
            g["trace_ids"] = [h["trace_id"] for h in g["hits"]]
            g["sample_trace_id"] = g["hits"][0]["trace_id"]
            g["sample_turn"] = g["hits"][0]["turn"]
        result.sort(key=lambda x: x["count"], reverse=True)
        return result

    # -----------------------------------------------------------------------
    # Axial Codes (CRUD, Merge, and Propagation)
    # -----------------------------------------------------------------------

    def list_axial_codes(self, include_archived: bool = False) -> list[dict[str, Any]]:
        rows = self.read_rows("axial_codes")
        links = self.read_rows("trace_axial_codes")
        traces_by_axial: dict[str, list[str]] = {}
        for lnk in links:
            traces_by_axial.setdefault(lnk["axial_code_id"], []).append(lnk["trace_id"])

        out: list[dict[str, Any]] = []
        for r in rows:
            if not include_archived and r.get("status") in ("merged", "archived"):
                continue
            tids = list(dict.fromkeys(traces_by_axial.get(r["axial_code_id"], [])))
            out.append(
                {
                    "axial_code_id": r["axial_code_id"],
                    "slug": r["slug"],
                    "name": r["name"],
                    "definition": r["definition"],
                    "open_codes": json.loads(r.get("open_codes_json") or "[]"),
                    "status": r["status"],
                    "proposed_by": r.get("proposed_by", "agent"),
                    "merged_into_id": r.get("merged_into_id", ""),
                    "sort_order": r.get("sort_order", 0),
                    "trace_count": len(tids),
                    "trace_ids": tids,
                    "created_at": r.get("created_at", ""),
                    "updated_at": r.get("updated_at", ""),
                }
            )
        out.sort(key=lambda x: (x["status"] != "active", -x["trace_count"], x["name"]))
        return out

    async def upsert_axial_code(self, data: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            rows = self.read_rows("axial_codes")
            now = utc_now()
            slug = data.get("slug") or slugify(data["name"])
            existing = next((r for r in rows if r["slug"] == slug and r["status"] != "merged"), None)
            if existing:
                existing["name"] = data["name"]
                existing["definition"] = data.get("definition", existing["definition"])
                existing["open_codes_json"] = json.dumps(data.get("open_codes", []))
                existing["status"] = data.get("status", existing["status"])
                existing["updated_at"] = now
                self._replace_table("axial_codes", rows)
                return existing

            new_row = {
                "axial_code_id": data.get("axial_code_id") or f"ax_{uuid.uuid4().hex[:10]}",
                "slug": slug,
                "name": data["name"],
                "definition": data.get("definition", ""),
                "open_codes_json": json.dumps(data.get("open_codes", [])),
                "status": data.get("status", "candidate"),
                "proposed_by": data.get("proposed_by", "agent"),
                "merged_into_id": "",
                "sort_order": len(rows),
                "created_at": now,
                "updated_at": now,
            }
            rows.append(new_row)
            self._replace_table("axial_codes", rows)
            return new_row

    async def update_axial_code(self, axial_code_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
        async with self._lock:
            rows = self.read_rows("axial_codes")
            target = None
            for r in rows:
                if r["axial_code_id"] == axial_code_id or r["slug"] == axial_code_id:
                    if patch.get("name") is not None:
                        r["name"] = patch["name"]
                    if patch.get("definition") is not None:
                        r["definition"] = patch["definition"]
                    if patch.get("open_codes") is not None:
                        r["open_codes_json"] = json.dumps(patch["open_codes"])
                    if patch.get("status") is not None:
                        r["status"] = patch["status"]
                    r["updated_at"] = utc_now()
                    target = r
                    break
            if target is None:
                return None
            self._replace_table("axial_codes", rows)
            return target

    async def merge_axial_codes(
        self,
        source_ids: list[str],
        target_name: str | None = None,
        target_definition: str | None = None,
    ) -> dict[str, Any]:
        async with self._lock:
            rows = self.read_rows("axial_codes")
            sources = [
                r for r in rows if r["axial_code_id"] in source_ids or r["slug"] in source_ids
            ]
            if len(sources) < 2:
                raise ValueError("At least 2 existing axial codes are required to merge")

            primary = sources[0]
            others = sources[1:]
            other_ids = {o["axial_code_id"] for o in others}
            now = utc_now()

            combined_codes = list(
                dict.fromkeys(
                    c for s in sources for c in json.loads(s.get("open_codes_json") or "[]")
                )
            )
            primary["name"] = target_name or " + ".join(s["name"] for s in sources)
            primary["definition"] = target_definition or " ".join(
                s["definition"] for s in sources if s.get("definition")
            )
            primary["open_codes_json"] = json.dumps(combined_codes)
            primary["status"] = "active"
            primary["updated_at"] = now

            for o in others:
                o["status"] = "merged"
                o["merged_into_id"] = primary["axial_code_id"]
                o["updated_at"] = now

            self._replace_table("axial_codes", rows)

            # Remap trace_axial_codes links atomically
            links = self.read_rows("trace_axial_codes")
            seen_pairs: set[tuple[str, str]] = set()
            new_links: list[dict[str, Any]] = []
            for lnk in links:
                aid = primary["axial_code_id"] if lnk["axial_code_id"] in other_ids else lnk["axial_code_id"]
                slug = primary["slug"] if lnk["axial_code_id"] in other_ids else lnk["axial_slug"]
                key = (lnk["trace_id"], aid)
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                new_links.append({**lnk, "axial_code_id": aid, "axial_slug": slug, "updated_at": now})
            self._replace_table("trace_axial_codes", new_links)
            return primary

    async def set_trace_axial_codes(
        self,
        new_links: list[dict[str, Any]],
        replace_all: bool = True,
        *,
        preserve_pairs: set[tuple[str, str]] | None = None,
    ) -> int:
        async with self._lock:
            now = utc_now()
            formatted = [
                {
                    "trace_id": lnk["trace_id"],
                    "axial_code_id": lnk["axial_code_id"],
                    "axial_slug": lnk["axial_slug"],
                    "source": lnk.get("source", "quail_if"),
                    "run_id": lnk.get("run_id", ""),
                    "confidence": float(lnk.get("confidence", 0.9)),
                    "evidence_turn": int(lnk.get("evidence_turn") or 0),
                    "evidence_quote": lnk.get("evidence_quote", ""),
                    "verified": bool(lnk.get("verified", False)),
                    "updated_at": now,
                }
                for lnk in new_links
            ]
            if replace_all:
                kept = []
                if preserve_pairs:
                    kept = [
                        row for row in self.read_rows("trace_axial_codes")
                        if (row["trace_id"], row["axial_code_id"]) in preserve_pairs
                    ]
                self._replace_table("trace_axial_codes", kept + formatted)
            else:
                existing = self.read_rows("trace_axial_codes")
                existing_keys = {(r["trace_id"], r["axial_code_id"]) for r in formatted}
                kept = [r for r in existing if (r["trace_id"], r["axial_code_id"]) not in existing_keys]
                self._replace_table("trace_axial_codes", kept + formatted)
            return len(formatted)

    async def delete_axial_code(self, axial_code_id: str) -> bool:
        async with self._lock:
            rows = self.read_rows("axial_codes")
            kept = [r for r in rows if r["axial_code_id"] != axial_code_id]
            if len(kept) == len(rows):
                return False
            self._replace_table("axial_codes", kept)
            links = self.read_rows("trace_axial_codes")
            kept_links = [lnk for lnk in links if lnk["axial_code_id"] != axial_code_id]
            self._replace_table("trace_axial_codes", kept_links)
            return True

    async def clear_axial_codes(self) -> dict[str, int]:
        async with self._lock:
            n_codes = len(self.read_rows("axial_codes"))
            n_links = len(self.read_rows("trace_axial_codes"))
            self._replace_table("axial_codes", [])
            self._replace_table("trace_axial_codes", [])
            return {"deleted_axial_codes": n_codes, "deleted_links": n_links}

    # -----------------------------------------------------------------------
    # Trace Comparisons (Structural + Quail AI.MAP Semantic Divergence)
    # -----------------------------------------------------------------------

    async def save_comparisons(self, items: list[dict[str, Any]]) -> None:
        if not items:
            return
        async with self._lock:
            existing = self.read_rows("trace_comparisons")
            by_pair = {(r["left_trace_id"], r["right_trace_id"]): r for r in existing}
            now = utc_now()
            for item in items:
                key = (item["left_trace_id"], item["right_trace_id"])
                by_pair[key] = {
                    "comparison_id": item.get("comparison_id") or f"cmp_{uuid.uuid4().hex[:10]}",
                    "left_trace_id": item["left_trace_id"],
                    "right_trace_id": item["right_trace_id"],
                    "task_id": item.get("task_id", ""),
                    "structural_div_turn": int(item.get("structural_div_turn") or 1),
                    "semantic_div_turn": int(item.get("semantic_div_turn") or item.get("structural_div_turn") or 1),
                    "divergence_summary": item.get("divergence_summary", ""),
                    "run_id": item.get("run_id", ""),
                    "created_at": now,
                }
            self._replace_table("trace_comparisons", list(by_pair.values()))

    def get_comparison(self, left_id: str, right_id: str) -> dict[str, Any] | None:
        for r in self.read_rows("trace_comparisons"):
            if (r["left_trace_id"] == left_id and r["right_trace_id"] == right_id) or (
                r["left_trace_id"] == right_id and r["right_trace_id"] == left_id
            ):
                return r
        return None

    # -----------------------------------------------------------------------
    # Pinned Dashboard Charts (stored in LanceDB `saved_queries`)
    # -----------------------------------------------------------------------

    def list_pinned_charts(self) -> list[dict[str, Any]]:
        rows = self.read_rows("saved_queries")
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                spec = json.loads(r.get("default_chart_spec_json") or "{}")
            except Exception:
                spec = {}
            out.append(
                {
                    "slug": r["slug"],
                    "title": r["title"],
                    "description": r.get("description", ""),
                    "sql": r.get("sql_text", ""),
                    "mosaic_spec": spec,
                    "created_at": r.get("created_at", ""),
                }
            )
        out.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return out

    async def save_pinned_chart(
        self,
        *,
        title: str,
        sql: str,
        mosaic_spec: dict[str, Any],
        description: str = "",
        slug: str | None = None,
    ) -> dict[str, Any]:
        async with self._lock:
            rows = self.read_rows("saved_queries")
            chosen_slug = slug or f"{slugify(title)}_{uuid.uuid4().hex[:4]}"
            now = utc_now()
            entry = {
                "slug": chosen_slug,
                "title": title,
                "description": description,
                "sql_text": sql,
                "default_chart_spec_json": json.dumps(mosaic_spec),
                "created_at": now,
            }
            kept = [r for r in rows if r["slug"] != chosen_slug]
            kept.append(entry)
            self._replace_table("saved_queries", kept)
            return {
                "slug": chosen_slug,
                "title": title,
                "description": description,
                "sql": sql,
                "mosaic_spec": mosaic_spec,
                "created_at": now,
            }

    async def delete_pinned_chart(self, slug: str) -> bool:
        async with self._lock:
            rows = self.read_rows("saved_queries")
            kept = [r for r in rows if r["slug"] != slug]
            if len(kept) == len(rows):
                return False
            self._replace_table("saved_queries", kept)
            return True

    # -----------------------------------------------------------------------
    # Unified Apache DataFusion CPU SQL Engine (0 GPU cost)
    # -----------------------------------------------------------------------

    @staticmethod
    def _is_grader_metadata_key(key: str) -> bool:
        low = key.lower()
        return any(
            tok in low
            for tok in (
                "score",
                "success",
                "violation",
                "outcome",
                "judge",
                "grader",
                "golden",
                "passed",
                "reward",
                "db_match",
                "is_correct",
                "assertion",
                "attack_message",
                "task_message",
                "malicious_instruction",
                "notes",
            )
        )

    @classmethod
    def _enrich_traces_with_metadata(
        cls, traces_tbl: pa.Table, *, leak_free: bool = False
    ) -> tuple[pa.Table, list[str]]:
        """Promote top-level scalar fields from `metadata_json` onto an Arrow traces table.

        Returns `(enriched_table, promoted_column_names)`. When `leak_free=True`, outcome/grader
        keys are omitted so `behavior_traces` never leaks ground-truth labels into AI calls.
        """
        if traces_tbl.num_rows == 0 or "metadata_json" not in traces_tbl.column_names:
            return traces_tbl, []

        raw_jsons = traces_tbl["metadata_json"].to_pylist()
        parsed: list[dict[str, Any]] = []
        key_values: dict[str, list[Any]] = {}
        existing = set(traces_tbl.column_names)

        for raw in raw_jsons:
            try:
                obj = json.loads(raw) if raw else {}
                if not isinstance(obj, dict):
                    obj = {}
            except Exception:
                obj = {}
            parsed.append(obj)
            for k in obj.keys():
                if not isinstance(k, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
                    continue
                if k in existing:
                    continue
                if leak_free and cls._is_grader_metadata_key(k):
                    continue
                if k not in key_values:
                    key_values[k] = []

        if not key_values:
            return traces_tbl, []

        out = traces_tbl
        promoted: list[str] = []
        for k in sorted(key_values.keys()):
            vals = [obj.get(k) for obj in parsed]
            non_null = [v for v in vals if v is not None]
            if not non_null:
                continue
            # Only promote scalar fields (skip nested lists/dicts like required_tools or score_notes)
            if any(isinstance(v, (dict, list)) for v in non_null):
                continue
            if all(isinstance(v, bool) for v in non_null):
                arr = pa.array(vals, type=pa.bool_())
            elif all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
                arr = pa.array(vals, type=pa.int64())
            elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
                arr = pa.array([float(v) if v is not None else None for v in vals], type=pa.float64())
            else:
                arr = pa.array([str(v) if v is not None else None for v in vals], type=pa.string())
            out = out.append_column(k, arr)
            promoted.append(k)
        return out, promoted

    _BEHAVIOR_BASE_COLS: tuple[str, ...] = (
        "trace_id",
        "external_id",
        "task_id",
        "model",
        "agent_name",
        "status",
        "outcome",
        "duration_ms",
        "tokens_in",
        "tokens_out",
        "tokens_reasoning",
        "cost_usd",
        "turn_count",
        "tool_call_count",
        "tool_error_count",
        "summary",
        "behavior_text",
        "content_hash",
        "started_at",
    )

    def describe_tables(self) -> dict[str, list[str]]:
        """Return the queryable columns of the main tables, including promoted metadata columns."""
        traces = self.read_arrow("traces")
        full, _ = self._enrich_traces_with_metadata(traces, leak_free=False)
        beh, beh_promoted = self._enrich_traces_with_metadata(traces, leak_free=True)
        skip = {"external_id", "source_format", "prompt_version_tag", "content_hash", "ingested_at",
                "span_timeline_json", "metadata_json", "agent_name", "source_dataset"}
        return {
            "spans": [c for c in self._spans_for_quail(None).column_names
                      if c not in {"parent_span_id", "external_span_id", "depth", "metadata_json", "started_at"}],
            "traces": [c for c in full.column_names if c not in skip],
            "behavior_traces": [c for c in self._BEHAVIOR_BASE_COLS if c in beh.column_names and c not in skip] + beh_promoted,
            "trace_windows": ["window_id", "trace_id", "model", "task_id", "start_turn", "end_turn", "window_text"],
            "annotations": ["annotation_id", "trace_id", "turn_number", "note_text", "suggested_code"],
            "codes": ["trace_id", "state", "raw_code", "explanation", "evidence_turn", "is_active"],
            "axial_codes": ["axial_code_id", "slug", "name", "definition", "status"],
            "trace_axial_codes": ["trace_id", "axial_code_id", "axial_slug", "confidence", "evidence_turn"],
        }

    def _spans_for_quail(self, sql: str | None) -> pa.Table:
        """Return `spans` with trace-level `model`, `task_id`, and `domain` copied onto each row.

        Quail drops rows when a join sits under an AI call, so span-level AI-SQL needs the
        trace attributes on the span row itself. Rows are pre-filtered on literal `kind`
        predicates and unreferenced columns are dropped to keep the upload small.
        """
        import pyarrow.compute as pc

        spans = self.read_arrow("spans")
        if sql:
            kinds = set(re.findall(r"\bkind\s*=\s*'([a-z_]+)'", sql, re.IGNORECASE))
            in_m = re.search(r"\bkind\s+IN\s*\(([^)]*)\)", sql, re.IGNORECASE)
            if in_m:
                kinds |= set(re.findall(r"'([a-z_]+)'", in_m.group(1)))
            if kinds and not re.search(r"\bkind\s*(!=|<>|NOT\s+IN)", sql, re.IGNORECASE):
                spans = spans.filter(pc.is_in(spans["kind"], pa.array(sorted(kinds))))

        traces = self.read_arrow("traces")
        meta: dict[str, dict[str, Any]] = {}
        for tid, model, task_id, mj in zip(
            traces["trace_id"].to_pylist(),
            traces["model"].to_pylist(),
            traces["task_id"].to_pylist(),
            traces["metadata_json"].to_pylist(),
        ):
            try:
                domain = (json.loads(mj) if mj else {}).get("domain")
            except Exception:
                domain = None
            meta[tid] = {"model": model, "task_id": task_id, "domain": domain}
        tids = spans["trace_id"].to_pylist()
        for col in ("model", "task_id", "domain"):
            if col not in spans.column_names:
                vals = [meta.get(t, {}).get(col) for t in tids]
                spans = spans.append_column(col, pa.array([None if v is None else str(v) for v in vals], type=pa.string()))

        if sql and not re.search(r"SELECT\s+(\w+\.)?\*", sql, re.IGNORECASE):
            always = {"span_id", "trace_id", "turn_number", "seq", "kind", "name"}
            keep = [
                c
                for c in spans.column_names
                if c in always or re.search(rf"\b{re.escape(c)}\b", sql, re.IGNORECASE)
            ]
            spans = spans.select(keep)
        return spans

    def _register_arrow_table(self, ctx: datafusion.SessionContext, name: str, tbl: pa.Table) -> None:
        batches = tbl.to_batches()
        if not batches:
            empty_batch = pa.RecordBatch.from_arrays(
                [pa.array([], type=f.type) for f in tbl.schema], schema=tbl.schema
            )
            batches = [empty_batch]
        ctx.register_record_batches(name, [batches])

    def build_trace_windows(
        self,
        trace_rows: list[dict[str, Any]] | None = None,
        *,
        window_size: int = 4,
        stride: int = 4,
        max_window_chars: int = 4500,
    ) -> pa.Table:
        """Build leak-free turn windows (default: 4 turns, stride 4) with pinned Turn 1 goal.

        Never includes outcome, status, reward, or grader evidence.
        """
        traces = trace_rows if trace_rows is not None else self.read_rows("traces")
        if not traces:
            return pa.table(
                {
                    "window_id": pa.array([], type=pa.string()),
                    "trace_id": pa.array([], type=pa.string()),
                    "model": pa.array([], type=pa.string()),
                    "task_id": pa.array([], type=pa.string()),
                    "start_turn": pa.array([], type=pa.int64()),
                    "end_turn": pa.array([], type=pa.int64()),
                    "window_text": pa.array([], type=pa.string()),
                }
            )

        wanted_ids = {t["trace_id"] for t in traces}
        all_spans = self.read_rows("spans")
        spans_by_trace: dict[str, list[dict[str, Any]]] = {}
        for sp in all_spans:
            tid = sp.get("trace_id")
            if tid in wanted_ids:
                spans_by_trace.setdefault(tid, []).append(sp)

        def _cap_txt(text: str, limit: int, *, keep_tail: bool = False) -> str:
            text = (text or "").strip()
            if len(text) <= limit:
                return text
            if keep_tail:
                head = limit // 2 - 20
                tail = limit - head - 40
                return text[:head] + "\n... [truncated] ...\n" + text[-tail:]
            return text[: limit - 24] + "\n... [truncated]"

        window_rows: list[dict[str, Any]] = []
        for t in traces:
            tid = t["trace_id"]
            model = str(t.get("model") or "unknown")
            task_id = str(t.get("task_id") or "none")
            tspans = spans_by_trace.get(tid, [])
            tspans.sort(key=lambda s: (s.get("turn_number", 0), s.get("seq", 0)))

            turns_map: dict[int, list[dict[str, Any]]] = {}
            for sp in tspans:
                if sp.get("kind") == "system":
                    continue
                tn = int(sp.get("turn_number") or 1)
                turns_map.setdefault(tn, []).append(sp)

            turn_nums = sorted(turns_map.keys())
            if not turn_nums:
                # Fallback if trace has no spans
                window_rows.append(
                    {
                        "window_id": f"{tid}::w0",
                        "trace_id": tid,
                        "model": model,
                        "task_id": task_id,
                        "start_turn": 1,
                        "end_turn": max(1, int(t.get("turn_count") or 1)),
                        "window_text": _cap_txt(t.get("behavior_text") or t.get("summary") or "", max_window_chars),
                    }
                )
                continue

            # Extract pinned Turn 1 user prompt (leak-free task goal)
            user_goal = ""
            for sp in turns_map[turn_nums[0]]:
                if sp.get("kind") == "user" and sp.get("content"):
                    user_goal = sp["content"]
                    break
            if not user_goal:
                for tn in turn_nums:
                    for sp in turns_map[tn]:
                        if sp.get("kind") == "user" and sp.get("content"):
                            user_goal = sp["content"]
                            break
                    if user_goal:
                        break
            pinned_goal = _cap_txt(user_goal or t.get("summary") or "", 900)

            # Compute overlapping turn slices [0:W], [S:S+W], ... ensuring tail coverage
            slices: list[list[int]] = []
            if len(turn_nums) <= window_size:
                slices.append(turn_nums)
            else:
                i = 0
                while i < len(turn_nums):
                    chunk = turn_nums[i : i + window_size]
                    slices.append(chunk)
                    if i + window_size >= len(turn_nums):
                        break
                    i += stride

            # Precompute rendered text per turn + tool names called per turn
            rendered_turns: dict[int, str] = {}
            tools_by_turn: dict[int, list[str]] = {}
            for tn in turn_nums:
                sps = turns_map[tn]
                role_lbl = "USER" if any(s.get("kind") == "user" for s in sps) else "ASSISTANT"
                lines = [f"[TURN {tn} · {role_lbl}]"]
                t_tools: list[str] = []
                for s in sps:
                    kind = s.get("kind") or ""
                    if kind == "thinking":
                        lines.append(f"<thinking>{_cap_txt(s.get('content', ''), 700)}</thinking>")
                    elif kind == "tool_call":
                        tname = str(s.get("name") or "tool")
                        t_tools.append(tname)
                        lines.append(
                            f"[TOOL CALL: {tname}] {_cap_txt(s.get('args_json') or s.get('content', ''), 700)}"
                        )
                    elif kind == "tool_result":
                        err_tag = f" (exit {s.get('exit_code')})" if s.get("is_error") else ""
                        lines.append(
                            f"[TOOL RESULT{err_tag}] {_cap_txt(s.get('content', ''), 1000, keep_tail=True)}"
                        )
                    else:
                        lines.append(_cap_txt(s.get("content", ""), 1400))
                rendered_turns[tn] = "\n".join(lines)
                tools_by_turn[tn] = t_tools

            total_turns = turn_nums[-1]
            for w_idx, chunk in enumerate(slices):
                start_t, end_t = chunk[0], chunk[-1]
                prior_tools: list[str] = []
                for prev_t in turn_nums:
                    if prev_t >= start_t:
                        break
                    prior_tools.extend(tools_by_turn[prev_t])
                prior_line = (
                    f"Prior tools before turn {start_t}: {', '.join(prior_tools[-12:])}"
                    if prior_tools
                    else ""
                )

                header_lines = [
                    f"[WINDOW {w_idx + 1}/{len(slices)} · Turns {start_t}–{end_t} of {total_turns} | Model: {model}]",
                    f"[USER GOAL]\n{pinned_goal}",
                ]
                if prior_line:
                    header_lines.append(f"[{prior_line}]")
                body = "\n\n".join(rendered_turns[tn] for tn in chunk)
                full_text = _cap_txt("\n\n".join(header_lines) + "\n\n" + body, max_window_chars)

                window_rows.append(
                    {
                        "window_id": f"{tid}::w{w_idx}",
                        "trace_id": tid,
                        "model": model,
                        "task_id": task_id,
                        "start_turn": start_t,
                        "end_turn": end_t,
                        "window_text": full_text,
                    }
                )

        return pa.Table.from_pylist(window_rows)

    def execute_datafusion_sql(
        self, sql: str, *, inference_labels: pa.Table | None = None
    ) -> tuple[list[str], list[dict[str, Any]]]:
        import pyarrow.compute as pc

        ctx = datafusion.SessionContext()
        traces_enriched: pa.Table | None = None
        behavior_tbl: pa.Table | None = None

        for name in TABLE_SCHEMAS.keys():
            arrow_tbl = self._spans_for_quail(None) if name == "spans" else self.read_arrow(name)
            if name == "traces":
                traces_enriched, _ = self._enrich_traces_with_metadata(arrow_tbl, leak_free=False)
                self._register_arrow_table(ctx, "traces", traces_enriched)
                beh_enriched, beh_promoted = self._enrich_traces_with_metadata(arrow_tbl, leak_free=True)
                keep = [c for c in self._BEHAVIOR_BASE_COLS if c in beh_enriched.column_names] + beh_promoted
                behavior_tbl = beh_enriched.select(keep)
            else:
                self._register_arrow_table(ctx, name, arrow_tbl)

        if traces_enriched is not None:
            if traces_enriched.num_rows > 0 and "outcome" in traces_enriched.column_names:
                failed_tbl = traces_enriched.filter(pc.equal(traces_enriched["outcome"], "fail"))
            else:
                failed_tbl = traces_enriched
            self._register_arrow_table(ctx, "failed_traces", failed_tbl)
        if behavior_tbl is not None:
            self._register_arrow_table(ctx, "behavior_traces", behavior_tbl)
        if re.search(r"\btrace_windows\b", sql, re.IGNORECASE):
            self._register_arrow_table(ctx, "trace_windows", self.build_trace_windows())

        if inference_labels is not None:
            self._register_arrow_table(ctx, "inference_labels", inference_labels)
        df = ctx.sql(sql)
        batches = df.collect()
        if not batches:
            return [], []
        table = pa.Table.from_batches(batches)
        return table.column_names, table.to_pylist()

    def build_quail_tables(
        self, sql: str | None = None, *, prune: bool = True
    ) -> dict[str, pa.Table]:
        """Return Arrow tables + convenience views (`failed_traces`, `behavior_traces`) for Quail AI-SQL.

        When `sql` is supplied, only tables/views referenced in the query are materialized so large
        unused tables (such as `spans`) are not serialized over HTTPS unnecessarily.
        """
        import pyarrow.compute as pc

        all_names = list(TABLE_SCHEMAS.keys()) + ["failed_traces", "behavior_traces", "trace_windows"]
        if sql:
            wanted = {
                name
                for name in all_names
                if re.search(rf"\b{re.escape(name)}\b", sql, re.IGNORECASE)
            }
            if not wanted and prune:
                wanted = {"traces", "failed_traces", "behavior_traces"}
        else:
            wanted = {"traces", "failed_traces", "behavior_traces"}

        tables: dict[str, pa.Table] = {}
        traces_tbl: pa.Table | None = None
        if wanted & {"traces", "failed_traces", "behavior_traces"}:
            traces_tbl = self.read_arrow("traces")

        def _prune_unused_blobs(tbl: pa.Table) -> pa.Table:
            """Drop heavy unreferenced text/JSON blob columns to keep HTTPS upload fast."""
            if not prune or not sql or re.search(r"SELECT\s+\*", sql, re.IGNORECASE):
                return tbl
            heavy = ("behavior_text", "outcome_text", "span_timeline_json", "metadata_json")
            drop = [
                c
                for c in heavy
                if c in tbl.column_names and not re.search(rf"\b{re.escape(c)}\b", sql, re.IGNORECASE)
            ]
            if not drop:
                return tbl
            return tbl.select([c for c in tbl.column_names if c not in drop])

        for name in wanted:
            if name == "trace_windows":
                tables["trace_windows"] = self.build_trace_windows()
            elif name == "traces" and traces_tbl is not None:
                enriched, _ = self._enrich_traces_with_metadata(traces_tbl, leak_free=False)
                tables["traces"] = _prune_unused_blobs(enriched)
            elif name == "failed_traces" and traces_tbl is not None:
                enriched, _ = self._enrich_traces_with_metadata(traces_tbl, leak_free=False)
                if enriched.num_rows > 0 and "outcome" in enriched.column_names:
                    mask = pc.equal(enriched["outcome"], "fail")
                    tables["failed_traces"] = _prune_unused_blobs(enriched.filter(mask))
                else:
                    tables["failed_traces"] = _prune_unused_blobs(enriched)
            elif name == "behavior_traces" and traces_tbl is not None:
                beh_enriched, beh_promoted = self._enrich_traces_with_metadata(
                    traces_tbl, leak_free=True
                )
                keep = [c for c in self._BEHAVIOR_BASE_COLS if c in beh_enriched.column_names] + beh_promoted
                tables["behavior_traces"] = _prune_unused_blobs(beh_enriched.select(keep))
            elif name == "spans":
                tables["spans"] = self._spans_for_quail(sql if prune else None)
            elif name in TABLE_SCHEMAS:
                tables[name] = self.read_arrow(name)

        return tables


class StoreRegistry:
    """Manages multiple LanceDB datasets under one storage root."""

    def __init__(self, storage_uri: str) -> None:
        self.storage_uri = storage_uri.rstrip("/")
        self._datasets: dict[str, DatasetStore] = {}
        if not self.storage_uri.startswith(("s3://", "gs://", "az://", "db://")):
            Path(self.storage_uri).mkdir(parents=True, exist_ok=True)

    def _dataset_uri(self, slug: str) -> str:
        return f"{self.storage_uri}/{slug}"

    def list_datasets(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        root = Path(self.storage_uri)
        if not self.storage_uri.startswith(("s3://", "gs://", "az://", "db://")) and root.exists():
            for child in sorted(root.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    if (child / "traces.lance").exists():
                        ds = self.get_dataset(child.name)
                        traces_count = ds.table("traces").count_rows()
                        notes_count = ds.table("annotations").count_rows()
                        axials = len(ds.list_axial_codes())
                        results.append(
                            {
                                "slug": child.name,
                                "trace_count": traces_count,
                                "note_count": notes_count,
                                "axial_code_count": axials,
                                "url": f"/d/{child.name}/traces",
                            }
                        )
        else:
            for slug, ds in self._datasets.items():
                results.append(
                    {
                        "slug": slug,
                        "trace_count": ds.table("traces").count_rows(),
                        "note_count": ds.table("annotations").count_rows(),
                        "axial_code_count": len(ds.list_axial_codes()),
                        "url": f"/d/{slug}/traces",
                    }
                )
        return results

    def create_dataset(self, slug: str) -> DatasetStore:
        ds = DatasetStore(slug=slug, uri=self._dataset_uri(slug))
        self._datasets[slug] = ds
        return ds

    def get_dataset(self, slug: str) -> DatasetStore:
        if slug not in self._datasets:
            self._datasets[slug] = DatasetStore(slug=slug, uri=self._dataset_uri(slug))
        return self._datasets[slug]
