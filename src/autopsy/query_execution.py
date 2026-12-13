"""Shared execution contract and result handling for trace analysis queries."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

import pyarrow as pa

AXIAL_TRACE_GAP = "\n[... middle of trace omitted ...]\n"

AI_FUNC_PATTERN = re.compile(
    r"\bAI\.(IF|SCORE|CLASSIFY|EXTRACT|EXTRACT_SPAN|MAP|PARSE_DOCUMENT|PDF_PAGES|IMAGE|SAE_FEATURES)\b"
    r"|\bAI_(FILTER|SCORE|CLASSIFY|EXTRACT|EXTRACT_SPAN|MAP)\b",
    re.IGNORECASE,
)


class InferenceUnavailableError(RuntimeError):
    """Raised when a query needs a model backend that is unavailable."""


@dataclass
class ExplainSummary:
    plan_text: str
    estimated_rows: int
    estimated_tokens: int
    estimated_wall_s: float
    estimated_usd: float
    model: str
    device: str
    backend: str


class QueryExecutor(Protocol):
    """Operations shared by the trace analysis query backends."""

    @property
    def backend_mode(self) -> str: ...

    def require_available(self) -> None: ...

    def cancel(self, query_id: str) -> bool: ...

    def explain(self, sql: str, tables: dict[str, pa.Table]) -> ExplainSummary: ...

    def execute_stream(
        self,
        *,
        query_id: str,
        sql: str,
        tables: dict[str, pa.Table],
        batch_rows: int = 32,
        task_kind: str = "open_code",
        context: dict[str, Any] | None = None,
    ) -> AsyncIterator[tuple[list[dict[str, Any]], dict[str, Any]]]: ...


def is_ai_sql(sql: str) -> bool:
    return bool(AI_FUNC_PATTERN.search(sql))


def parse_ai_open_code_text(text: str, default_turn: int = 0) -> tuple[str, int, str]:
    """Parse AI.MAP open-code output (`slug | turn N | explanation` or `slug: explanation`)."""
    raw = (text or "").strip()
    if not raw:
        return ("", default_turn, "")

    if "|" in raw:
        parts = [p.strip() for p in raw.split("|", 2)]
        slug = re.sub(r"[^a-z0-9_]+", "_", parts[0].lower()).strip("_")[:64]
        turn = default_turn
        explanation = ""
        if len(parts) >= 2:
            m = re.search(r"(\d+)", parts[1])
            if m:
                turn = int(m.group(1))
            else:
                explanation = parts[1]
        if len(parts) == 3:
            explanation = parts[2]
        return (slug or "unspecified_issue", turn, explanation)

    if ":" in raw:
        left, right = raw.split(":", 1)
        slug = re.sub(r"[^a-z0-9_]+", "_", left.lower()).strip("_")[:64]
        m = re.search(r"\bturn\s+(\d+)\b", right, re.IGNORECASE)
        turn = int(m.group(1)) if m else default_turn
        return (slug or "unspecified_issue", turn, right.strip())

    slug = re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_")[:48] or "unspecified_issue"
    return (slug, default_turn, raw)


def normalize_open_code_row(
    row: dict[str, Any], row_lookup: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Normalize a raw AI-SQL row (AI.MAP / AI.CLASSIFY) into autopsy's open-code schema."""
    if "state" in row and "raw_code" in row:
        return row

    trace_id = str(row.get("trace_id") or "")
    src = row_lookup.get(trace_id) or {}
    start_turn = int(row.get("start_turn") or 0)
    end_turn = int(row.get("end_turn") or 0)
    default_turn = (
        start_turn
        if start_turn > 0
        else (max(1, int(src.get("turn_count") or 1) - 1) if src else 0)
    )

    known_code = (row.get("known_code") or "").strip()
    open_code_text = (row.get("open_code") or "").strip()
    evidence_quote = (row.get("evidence_quote") or "").strip()

    def _clamp_window_turn(t_val: int) -> int:
        if 0 < start_turn <= end_turn and not start_turn <= t_val <= end_turn:
            return start_turn
        return t_val

    if known_code.lower() == "no_issue":
        return {
            "trace_id": trace_id,
            "state": "no_issue",
            "raw_code": "",
            "explanation": "Classified as no behavioral issue by AI.CLASSIFY.",
            "evidence_turn": 0,
            "evidence_quote": "",
        }

    if known_code and known_code.lower() != "other_new_issue":
        slug = re.sub(r"[^a-z0-9_]+", "_", known_code.lower()).strip("_")
        turn = _clamp_window_turn(default_turn)
        if evidence_quote and src.get("behavior_text"):
            turn = _clamp_window_turn(
                _locate_quote_turn(src.get("behavior_text", ""), evidence_quote, default_turn)
            )
        return {
            "trace_id": trace_id,
            "state": "coded",
            "raw_code": slug,
            "explanation": f"Matched existing open code `{slug}` via AI.CLASSIFY.",
            "evidence_turn": turn,
            "evidence_quote": evidence_quote,
        }

    slug, turn, explanation = parse_ai_open_code_text(open_code_text, default_turn=default_turn)
    if not slug or slug == "no_issue":
        return {
            "trace_id": trace_id,
            "state": "no_issue",
            "raw_code": "",
            "explanation": explanation or "No behavioral issue detected.",
            "evidence_turn": 0,
            "evidence_quote": "",
        }
    return {
        "trace_id": trace_id,
        "state": "coded",
        "raw_code": slug,
        "explanation": explanation or open_code_text,
        "evidence_turn": _clamp_window_turn(turn),
        "evidence_quote": evidence_quote,
    }


def _locate_quote_turn(outcome_text: str, quote: str, default_turn: int) -> int:
    if not outcome_text or not quote:
        return default_turn
    needle = quote.strip().lower()[:60]
    parts = re.split(r"\[turn\s+(\d+)[^\]]*\]", outcome_text.lower())
    for i in range(1, len(parts) - 1, 2):
        if needle in parts[i + 1]:
            return int(parts[i])
    return default_turn


def _axial_quote_turn(trace: str, quote: str) -> int:
    """Locate a verified quote in a single unambiguous turn of the excerpt."""
    turns = set()
    for section in trace.split(AXIAL_TRACE_GAP):
        parts = re.split(r"(?m)(^\[TURN (\d{1,9})[^\]\n]*\])", section)
        for i in range(1, len(parts), 3):
            if quote in " ".join((parts[i] + parts[i + 2]).split()):
                turns.add(int(parts[i + 1]))
    return next(iter(turns)) if len(turns) == 1 else 0


def normalize_axial_apply_row(
    row: dict[str, Any],
    axial_codes: list[dict[str, Any]],
    row_lookup: dict[str, dict[str, Any]],
    *,
    provider_mode: bool = False,
) -> dict[str, Any]:
    """Unpack axial quotes or legacy boolean decisions into links."""
    if "matches" in row:
        return row

    trace_id = str(row.get("trace_id") or "")
    src = row_lookup.get(trace_id) or {}
    matches: list[dict[str, Any]] = []
    unavailable = []
    for ac in axial_codes:
        col = f"ax_{ac['slug']}"
        val = row.get(col)
        if val is None:
            for k, v in row.items():
                if k.lower() == col.lower():
                    val = v
                    break
        if provider_mode and val is None:
            unavailable.append(ac["axial_code_id"])
        elif val:
            evidence_quote = val if provider_mode else src.get("evidence_quote") or ""
            evidence_turn = (
                _axial_quote_turn(src.get("span_window") or "", evidence_quote)
                if provider_mode else src.get("evidence_turn") or 0
            )
            matches.append(
                {
                    "axial_code_id": ac["axial_code_id"],
                    "axial_slug": ac["slug"],
                    "confidence": 1.0,
                    "evidence_turn": evidence_turn,
                    "evidence_quote": evidence_quote,
                }
            )
    if provider_mode:
        return {"trace_id": trace_id, "matches": matches, "unavailable": unavailable}
    return {"trace_id": trace_id, "matches": matches}


def normalize_divergence_row(
    row: dict[str, Any], pair_lookup: dict[tuple[str, str], dict[str, Any]]
) -> dict[str, Any]:
    """Normalize an AI.MAP divergence row."""
    if "structural_div_turn" in row and "semantic_div_turn" in row:
        return row
    left_id = str(row.get("left_trace_id") or "")
    right_id = str(row.get("right_trace_id") or "")
    pair = pair_lookup.get((left_id, right_id)) or {}
    structural_turn = int(pair.get("structural_div_turn") or 1)
    summary = str(row.get("divergence_summary") or "").strip()
    m = re.search(r"\bturn\s+(\d+)\b", summary, re.IGNORECASE)
    semantic_turn = int(m.group(1)) if m else structural_turn
    return {
        "left_trace_id": left_id,
        "right_trace_id": right_id,
        "task_id": str(row.get("task_id") or pair.get("left", {}).get("task_id") or ""),
        "structural_div_turn": structural_turn,
        "semantic_div_turn": semantic_turn,
        "divergence_summary": summary,
    }


def _strip_table_prefixes(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        short = k.rsplit(".", 1)[-1] if "." in k else k
        out[short if short not in out else k] = v
    return out


def normalize_batch(
    raw_rows: list[dict[str, Any]],
    task_kind: str,
    context: dict[str, Any],
) -> list[dict[str, Any]]:
    """Shape workflow rows using source rows, axial codes, or trace pairs from context."""
    cleaned = [_strip_table_prefixes(row) for row in raw_rows]
    is_review = task_kind in ("request_completion", "handoff_review")
    if is_review or task_kind in ("open_code", "axial_apply"):
        lookup = {row["trace_id"]: row for row in context.get("rows", []) if "trace_id" in row}
        if task_kind == "axial_apply":
            axial_codes = context.get("axial_codes", [])
            provider_mode = context.get("provider_mode", False)
            return [
                normalize_axial_apply_row(row, axial_codes, lookup, provider_mode=provider_mode)
                for row in cleaned
            ]
        return [
            {"trace_id": row["trace_id"], "state": "review_unavailable"}
            if is_review and row["open_code"] is None
            else normalize_open_code_row(row, lookup)
            for row in cleaned
        ]
    if task_kind == "divergence":
        pair_lookup = {
            (p["left"]["trace_id"], p["right"]["trace_id"]): p for p in context.get("pairs", [])
        }
        return [normalize_divergence_row(r, pair_lookup) for r in cleaned]
    return cleaned
