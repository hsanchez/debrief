"""Shared helpers for normalizing parsed traces into LanceDB rows."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from autopsy.store import utc_now

_SECRET_PATTERNS = [
    re.compile(r"\b(sk-[a-zA-Z0-9_-]{20,})\b"),
    re.compile(r"\b(sk-ant-[a-zA-Z0-9_-]{20,})\b"),
    re.compile(r"\b(ghp_[a-zA-Z0-9]{20,})\b"),
    re.compile(r"\b(github_pat_[a-zA-Z0-9_]{20,})\b"),
    re.compile(r"\b(AKIA[0-9A-Z]{16})\b"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{20,}"),
]


def scrub_text(text: str, enabled: bool = True) -> str:
    if not enabled or not text:
        return text
    out = text
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 1 and "Bearer" in pat.pattern:
            out = pat.sub(r"\1[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


@dataclass
class RawSpan:
    turn_number: int
    kind: str  # 'system'|'user'|'assistant'|'thinking'|'tool_call'|'tool_result'|'subagent'|'span'
    name: str = ""
    content: str = ""
    args_json: str = "{}"
    exit_code: int = 0
    is_error: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    depth: int = 0
    external_span_id: str = ""
    parent_external_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    started_at: str = ""


@dataclass
class RawTrace:
    external_id: str
    source_format: str
    task_id: str = ""
    model: str = ""
    agent_name: str = ""
    prompt_version_tag: str = ""
    status: str = "ok"
    outcome: str = ""  # 'pass'|'fail'|'partial'|''
    reward: float | None = None
    duration_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_reasoning: int = 0
    cost_usd: float = 0.0
    grader_evidence: str = ""
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    started_at: str = ""
    spans: list[RawSpan] = field(default_factory=list)


def _cap(text: str, max_chars: int, keep_tail: bool = False) -> str:
    if len(text) <= max_chars:
        return text
    if keep_tail:
        return f"[... {len(text) - max_chars} chars omitted ...]\n" + text[-max_chars:]
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + f"\n[... {len(text) - max_chars} chars omitted ...]\n" + text[-tail:]


def render_behavior_turn(turn: int, role: str, spans: list[dict[str, Any]]) -> str:
    """Render recorded spans using the behavior-only trace format."""
    turn_lines = [f"[TURN {turn} · {role.upper()}]"]
    for s in spans:
        if s["kind"] == "thinking":
            turn_lines.append(f"<thinking>{_cap(s['content'], 1200)}</thinking>")
        elif s["kind"] == "tool_call":
            turn_lines.append(f"[TOOL CALL: {s['name']}] {_cap(s['args_json'] or s['content'], 1000)}")
        elif s["kind"] == "tool_result":
            err_tag = f" (exit {s['exit_code']})" if s["is_error"] else ""
            turn_lines.append(f"[TOOL RESULT{err_tag}] {_cap(s['content'], 1500, keep_tail=True)}")
        elif s["kind"] == "system":
            turn_lines.append(f"[SYSTEM POLICY: {s['name'] or 'system'} ({len(s['content'])} chars)]")
        else:
            turn_lines.append(_cap(s["content"], 2000))
    return "\n".join(turn_lines)


def normalize_raw_trace(raw: RawTrace, *, scrub_secrets: bool = True) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert a RawTrace into canonical (trace_row, span_rows) with digests and sparkline."""
    trace_id = f"tr_{hashlib.blake2b(f'{raw.source_format}:{raw.external_id}'.encode(), digest_size=4).hexdigest()}"
    now = utc_now()

    ext_to_span_id: dict[str, str] = {}
    span_rows: list[dict[str, Any]] = []
    for idx, sp in enumerate(raw.spans):
        sid = f"sp_{uuid.uuid4().hex[:10]}"
        if sp.external_span_id:
            ext_to_span_id[sp.external_span_id] = sid
        span_rows.append(
            {
                "span_id": sid,
                "trace_id": trace_id,
                "parent_span_id": "",
                "external_span_id": sp.external_span_id,
                "turn_number": max(1, int(sp.turn_number or 1)),
                "seq": idx + 1,
                "depth": int(sp.depth or 0),
                "kind": sp.kind,
                "name": sp.name,
                "content": scrub_text(sp.content, scrub_secrets),
                "args_json": scrub_text(sp.args_json or "{}", scrub_secrets),
                "exit_code": int(sp.exit_code or 0),
                "is_error": bool(sp.is_error or (sp.exit_code not in (0, None))),
                "tokens_in": int(sp.tokens_in or 0),
                "tokens_out": int(sp.tokens_out or 0),
                "latency_ms": int(sp.latency_ms or 0),
                "metadata_json": json.dumps(sp.metadata),
                "started_at": sp.started_at or raw.started_at or now,
                "_parent_ext": sp.parent_external_id,
            }
        )

    for s in span_rows:
        pext = s.pop("_parent_ext", "")
        if pext and pext in ext_to_span_id:
            s["parent_span_id"] = ext_to_span_id[pext]

    # Build per-turn timeline sparkline + bounded behavior_text (leak-free!) and outcome_text
    turns_grouped: dict[int, list[dict[str, Any]]] = {}
    for s in span_rows:
        turns_grouped.setdefault(s["turn_number"], []).append(s)

    timeline: list[dict[str, Any]] = []
    behavior_parts: list[str] = [
        f"[METADATA]\nModel: {raw.model or 'unknown'} | Task: {raw.task_id or 'none'} | Turns: {len(turns_grouped)}"
    ]

    tool_calls = 0
    tool_errors = 0
    for tn in sorted(turns_grouped.keys()):
        tspans = turns_grouped[tn]
        has_err = any(s["is_error"] for s in tspans)
        has_tool = any(s["kind"] in ("tool_call", "tool_result") for s in tspans)
        if has_err:
            tool_errors += sum(1 for s in tspans if s["is_error"])
        tool_calls += sum(1 for s in tspans if s["kind"] == "tool_call")

        total_chars = sum(len(s["content"]) for s in tspans)
        spark_w = min(28, max(12, 12 + total_chars // 180))
        tool_names = [s["name"] for s in tspans if s["kind"] == "tool_call" and s["name"]]
        role_lbl = "User" if any(s["kind"] == "user" for s in tspans) else "Assistant"
        lbl = f"{tool_names[0]}" + (" (error)" if has_err else "") if tool_names else f"{role_lbl} turn"

        timeline.append(
            {
                "turn": tn,
                "kind": "error" if has_err else ("tool" if has_tool else "normal"),
                "width": spark_w,
                "label": lbl,
            }
        )

        behavior_parts.append(render_behavior_turn(tn, role_lbl, tspans))

    behavior_text = _cap("\n\n".join(behavior_parts), 18000)

    outcome_parts = [behavior_text]
    outcome_header = f"\n\n[OUTCOME & GRADER]\nOutcome: {raw.outcome or 'unknown'} | Status: {raw.status}"
    if raw.reward is not None:
        outcome_header += f" | Reward: {raw.reward}"
    if raw.grader_evidence:
        outcome_header += f"\n{scrub_text(_cap(raw.grader_evidence, 2500), scrub_secrets)}"
    outcome_parts.append(outcome_header)
    outcome_text = "".join(outcome_parts)

    summary = raw.summary.strip()
    if not summary:
        # Derive a readable 1-line summary from the last assistant message or first user prompt
        asst = [s["content"] for s in reversed(span_rows) if s["kind"] == "assistant" and s["content"].strip()]
        usr = [s["content"] for s in span_rows if s["kind"] == "user" and s["content"].strip()]
        pick = (asst[0] if asst else (usr[0] if usr else "")).replace("\n", " ").strip()
        summary = (pick[:137] + "...") if len(pick) > 140 else pick

    content_hash = hashlib.blake2b(behavior_text.encode("utf-8"), digest_size=16).hexdigest()

    trace_row = {
        "trace_id": trace_id,
        "external_id": raw.external_id,
        "source_format": raw.source_format,
        "task_id": raw.task_id,
        "model": raw.model,
        "agent_name": raw.agent_name,
        "prompt_version_tag": raw.prompt_version_tag,
        "status": raw.status,
        "outcome": raw.outcome,
        "reward": float(raw.reward) if raw.reward is not None else None,
        "duration_ms": int(raw.duration_ms or 0),
        "tokens_in": int(raw.tokens_in or sum(s["tokens_in"] for s in span_rows)),
        "tokens_out": int(raw.tokens_out or sum(s["tokens_out"] for s in span_rows)),
        "tokens_reasoning": int(raw.tokens_reasoning or 0),
        "cost_usd": float(raw.cost_usd or 0.0),
        "turn_count": len(turns_grouped),
        "tool_call_count": tool_calls,
        "tool_error_count": tool_errors,
        "summary": scrub_text(summary, scrub_secrets),
        "metadata_json": json.dumps(raw.metadata),
        "span_timeline_json": json.dumps(timeline),
        "behavior_text": behavior_text,
        "outcome_text": outcome_text,
        "content_hash": content_hash,
        "started_at": raw.started_at or now,
        "ingested_at": now,
    }
    return trace_row, span_rows
