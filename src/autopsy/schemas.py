"""Arrow table schemas for LanceDB and Pydantic models for the API."""

from __future__ import annotations

from typing import Any, Literal

import pyarrow as pa
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Arrow schemas for all LanceDB tables inside <storage_root>/<dataset_slug>/
# ---------------------------------------------------------------------------

TRACES_SCHEMA = pa.schema(
    [
        pa.field("trace_id", pa.string()),
        pa.field("external_id", pa.string()),
        pa.field("source_format", pa.string()),
        pa.field("task_id", pa.string()),
        pa.field("model", pa.string()),
        pa.field("agent_name", pa.string()),
        pa.field("prompt_version_tag", pa.string()),
        pa.field("status", pa.string()),
        pa.field("outcome", pa.string()),  # 'pass' | 'fail' | 'partial' | ''
        pa.field("reward", pa.float64()),
        pa.field("duration_ms", pa.int32()),
        pa.field("tokens_in", pa.int32()),
        pa.field("tokens_out", pa.int32()),
        pa.field("tokens_reasoning", pa.int32()),
        pa.field("cost_usd", pa.float64()),
        pa.field("turn_count", pa.int32()),
        pa.field("tool_call_count", pa.int32()),
        pa.field("tool_error_count", pa.int32()),
        pa.field("summary", pa.string()),
        pa.field("metadata_json", pa.string()),
        pa.field("span_timeline_json", pa.string()),
        pa.field("behavior_text", pa.large_string()),
        pa.field("outcome_text", pa.large_string()),
        pa.field("content_hash", pa.string()),
        pa.field("started_at", pa.string()),
        pa.field("ingested_at", pa.string()),
    ]
)

SPANS_SCHEMA = pa.schema(
    [
        pa.field("span_id", pa.string()),
        pa.field("trace_id", pa.string()),
        pa.field("parent_span_id", pa.string()),
        pa.field("external_span_id", pa.string()),
        pa.field("turn_number", pa.int32()),
        pa.field("seq", pa.int32()),
        pa.field("depth", pa.int16()),
        pa.field("kind", pa.string()),  # 'system'|'user'|'assistant'|'thinking'|'tool_call'|'tool_result'|'subagent'|'span'
        pa.field("name", pa.string()),
        pa.field("content", pa.large_string()),
        pa.field("args_json", pa.string()),
        pa.field("exit_code", pa.int32()),
        pa.field("is_error", pa.bool_()),
        pa.field("tokens_in", pa.int32()),
        pa.field("tokens_out", pa.int32()),
        pa.field("latency_ms", pa.int32()),
        pa.field("metadata_json", pa.string()),
        pa.field("started_at", pa.string()),
    ]
)

ANNOTATIONS_SCHEMA = pa.schema(
    [
        pa.field("annotation_id", pa.string()),
        pa.field("trace_id", pa.string()),
        pa.field("span_id", pa.string()),
        pa.field("turn_number", pa.int32()),
        pa.field("char_start", pa.int32()),
        pa.field("char_end", pa.int32()),
        pa.field("quoted_excerpt", pa.string()),
        pa.field("author", pa.string()),
        pa.field("note_text", pa.string()),
        pa.field("suggested_code", pa.string()),
        pa.field("outcome_override", pa.string()),
        pa.field("is_exemplar", pa.bool_()),
        pa.field("created_at", pa.string()),
        pa.field("updated_at", pa.string()),
    ]
)

PROMPT_VERSIONS_SCHEMA = pa.schema(
    [
        pa.field("prompt_version_id", pa.string()),
        pa.field("parent_version_id", pa.string()),
        pa.field("version_num", pa.int32()),
        pa.field("kind", pa.string()),  # 'open_code'|'axial_apply'|'divergence'
        pa.field("instruction_text", pa.large_string()),
        pa.field("exemplar_ids_json", pa.string()),
        pa.field("compiled_sql", pa.large_string()),
        pa.field("max_tokens", pa.int32()),
        pa.field("prompt_hash", pa.string()),
        pa.field("created_by", pa.string()),
        pa.field("created_at", pa.string()),
    ]
)

RUNS_SCHEMA = pa.schema(
    [
        pa.field("run_id", pa.string()),
        pa.field("prompt_version_id", pa.string()),
        pa.field("quail_query_id", pa.string()),
        pa.field("run_type", pa.string()),  # 'open_code_uncoded'|'open_code_refresh'|'axial_apply'|'divergence'|'sql'
        pa.field("model", pa.string()),
        pa.field("device", pa.string()),
        pa.field("status", pa.string()),  # 'queued'|'running'|'succeeded'|'failed'|'cancelled'
        pa.field("total_rows", pa.int32()),
        pa.field("completed_rows", pa.int32()),
        pa.field("sql_text", pa.large_string()),
        pa.field("explain_plan", pa.large_string()),
        pa.field("metrics_json", pa.string()),
        pa.field("error_message", pa.string()),
        pa.field("created_at", pa.string()),
        pa.field("started_at", pa.string()),
        pa.field("finished_at", pa.string()),
    ]
)

CODES_SCHEMA = pa.schema(
    [
        pa.field("seq_id", pa.int64()),
        pa.field("run_id", pa.string()),
        pa.field("prompt_version_id", pa.string()),
        pa.field("trace_id", pa.string()),
        pa.field("span_id", pa.string()),
        pa.field("evidence_turn", pa.int32()),
        pa.field("state", pa.string()),  # 'coded' | 'no_issue' | 'review_unavailable'
        pa.field("raw_code", pa.string()),
        pa.field("explanation", pa.string()),
        pa.field("evidence_quote", pa.string()),
        pa.field("is_active", pa.bool_()),
        pa.field("created_at", pa.string()),
    ]
)

AXIAL_CODES_SCHEMA = pa.schema(
    [
        pa.field("axial_code_id", pa.string()),
        pa.field("slug", pa.string()),
        pa.field("name", pa.string()),
        pa.field("definition", pa.string()),
        pa.field("open_codes_json", pa.string()),
        pa.field("status", pa.string()),  # 'candidate'|'active'|'merged'|'archived'
        pa.field("proposed_by", pa.string()),  # 'agent'|'human'
        pa.field("merged_into_id", pa.string()),
        pa.field("sort_order", pa.int32()),
        pa.field("created_at", pa.string()),
        pa.field("updated_at", pa.string()),
    ]
)

TRACE_AXIAL_CODES_SCHEMA = pa.schema(
    [
        pa.field("trace_id", pa.string()),
        pa.field("axial_code_id", pa.string()),
        pa.field("axial_slug", pa.string()),
        pa.field("source", pa.string()),  # 'human'|'quail_if'|'quail_classify'|'open_code_map'|'model_inference'
        pa.field("run_id", pa.string()),
        pa.field("confidence", pa.float32()),
        pa.field("evidence_turn", pa.int32()),
        pa.field("evidence_quote", pa.string()),
        pa.field("verified", pa.bool_()),
        pa.field("updated_at", pa.string()),
    ]
)

TRACE_COMPARISONS_SCHEMA = pa.schema(
    [
        pa.field("comparison_id", pa.string()),
        pa.field("left_trace_id", pa.string()),
        pa.field("right_trace_id", pa.string()),
        pa.field("task_id", pa.string()),
        pa.field("structural_div_turn", pa.int32()),
        pa.field("semantic_div_turn", pa.int32()),
        pa.field("divergence_summary", pa.string()),
        pa.field("run_id", pa.string()),
        pa.field("created_at", pa.string()),
    ]
)

SAVED_QUERIES_SCHEMA = pa.schema(
    [
        pa.field("slug", pa.string()),
        pa.field("title", pa.string()),
        pa.field("description", pa.string()),
        pa.field("sql_text", pa.large_string()),
        pa.field("default_chart_spec_json", pa.string()),
        pa.field("created_at", pa.string()),
    ]
)

TRACE_REVIEWS_SCHEMA = pa.schema(
    [
        pa.field("trace_id", pa.string()),
        pa.field("human_views", pa.int32()),
        pa.field("code_review_status", pa.string()),  # '' | 'ai_draft' | 'accepted' | 'dismissed'
        pa.field("updated_at", pa.string()),
    ]
)


# ---------------------------------------------------------------------------
# API Request / Response Models
# ---------------------------------------------------------------------------

class CreateDatasetRequest(BaseModel):
    slug: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    description: str = ""


class CreateAnnotationRequest(BaseModel):
    trace_id: str
    note_text: str = Field(min_length=1)
    span_id: str = ""
    turn_number: int = 0
    char_start: int = 0
    char_end: int = 0
    quoted_excerpt: str = ""
    author: str = "analyst"
    suggested_code: str = ""
    outcome_override: str = ""
    is_exemplar: bool = True
    trigger_rerun: bool = True


class UpdateAnnotationRequest(BaseModel):
    note_text: str | None = None
    suggested_code: str | None = None
    is_exemplar: bool | None = None


class StartRunRequest(BaseModel):
    run_type: Literal["open_code_uncoded", "open_code_refresh", "axial_apply", "divergence", "sql"] = (
        "open_code_uncoded"
    )
    sql_text: str | None = None
    limit: int | None = None
    dry_run: bool = False


class CreateAxialCodeRequest(BaseModel):
    name: str = Field(min_length=1)
    definition: str = ""
    open_codes: list[str] = Field(default_factory=list)
    status: Literal["candidate", "active"] = "active"
    proposed_by: Literal["agent", "human"] = "human"


class UpdateAxialCodeRequest(BaseModel):
    name: str | None = None
    definition: str | None = None
    open_codes: list[str] | None = None
    status: Literal["candidate", "active", "archived"] | None = None


class MergeAxialCodesRequest(BaseModel):
    source_ids: list[str] = Field(min_length=2)
    target_name: str | None = None
    target_definition: str | None = None


class SqlRequest(BaseModel):
    sql: str = Field(min_length=1)
    dry_run: bool = False


class ClassificationRequest(SqlRequest):
    labels: dict[str, str] = Field(min_length=2, max_length=32)
    limit: int = Field(default=100, ge=1, le=500)


class AgentChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None
    panel_path: str | None = None
    history: list[dict[str, Any]] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class PinChartRequest(BaseModel):
    slug: str | None = None
    title: str = Field(min_length=1)
    description: str = ""
    sql: str = ""
    mosaic_spec: dict[str, Any]


class UiFocusRequest(BaseModel):
    tab: str | None = None  # 'traces' | 'axial-codes' | 'dashboard' | 'agent'
    trace_id: str | None = None
    turn: int | None = None
    compare: list[str] | None = None
    axial_code: str | None = None
    preview_chart: dict[str, Any] | None = None


class ImportWildClawRequest(BaseModel):
    runs: list[str] = Field(
        default_factory=lambda: [
            "openclaw-qwen3.8-27b",
            "openclaw-claude-fable-5",
            "openclaw-gpt-5.6-sol",
        ]
    )
    max_tasks_per_run: int = Field(default=20, ge=1, le=60)


class ReviewCodesRequest(BaseModel):
    trace_ids: list[str] = Field(default_factory=list)
    raw_code: str | None = None
    status: Literal["accepted", "dismissed", "ai_draft"] = "accepted"


class QuailConnectRequest(BaseModel):
    endpoint: str = Field(min_length=1)
    token: str | None = None
    model: str | None = None
    device: str | None = None
    warm: bool = True
