"""Parser for OpenClaw / WildClawBench trajectory JSONL files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autopsy.importers.common import RawSpan, RawTrace


def _join_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content or "")


def parse_openclaw_jsonl(
    lines: list[dict[str, Any]],
    *,
    source_name: str = "openclaw",
    run_meta: dict[str, Any] | None = None,
) -> list[RawTrace]:
    """Parse one OpenClaw / WildClawBench trajectory JSONL into a normalized RawTrace."""
    if not lines:
        return []

    meta = run_meta or {}
    session_id = ""
    model = str(meta.get("model") or "")
    task_id = str(meta.get("task_id") or "")
    task_category = str(meta.get("category") or "")
    harness = str(meta.get("harness") or "openclaw")
    status = str(meta.get("status") or "completed")
    status_reason = str(meta.get("error") or "")
    score: float | None = float(meta["score"]) if meta.get("score") is not None else None
    started_at = ""
    cwd = ""
    tokens_in = int(meta.get("input_tokens") or 0)
    tokens_out = int(meta.get("output_tokens") or 0)
    duration_ms = int(float(meta.get("elapsed_seconds") or 0) * 1000)
    cost_usd = 0.0

    spans: list[RawSpan] = []
    turn_num = 0
    call_turn: dict[str, int] = {}

    for entry in lines:
        if not isinstance(entry, dict):
            continue
        etype = entry.get("type")
        ts = str(entry.get("timestamp") or "")
        if ts and not started_at:
            started_at = ts

        if etype == "session":
            session_id = str(entry.get("id") or session_id)
            model = model or str(entry.get("model") or "")
            task_id = task_id or str(entry.get("task_id") or entry.get("name") or "")
            task_category = task_category or str(entry.get("task_category") or "")
            harness = str(entry.get("harness") or harness)
            cwd = str(entry.get("cwd") or cwd)
            if score is None and entry.get("score") is not None:
                score = float(entry["score"])
            if entry.get("trace_status"):
                status = str(entry["trace_status"])
            if entry.get("trace_status_reason") and not status_reason:
                status_reason = str(entry["trace_status_reason"])
            continue

        if etype != "message":
            continue

        msg = entry.get("message")
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        content = msg.get("content")

        usage = msg.get("usage")
        if isinstance(usage, dict):
            if not meta.get("input_tokens"):
                tokens_in += int(usage.get("input") or 0)
            if not meta.get("output_tokens"):
                tokens_out += int(usage.get("output") or 0)
            cost = usage.get("cost")
            if isinstance(cost, dict):
                cost_usd += float(cost.get("total") or 0.0)

        if role == "user":
            txt = _join_content_text(content).strip()
            if txt:
                turn_num += 1
                spans.append(RawSpan(turn_number=turn_num, kind="user", content=txt, started_at=ts))
        elif role == "assistant":
            turn_num += 1
            if isinstance(content, str) and content.strip():
                spans.append(RawSpan(turn_number=turn_num, kind="assistant", content=content, started_at=ts))
            elif isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "thinking":
                        t_txt = str(blk.get("thinking") or blk.get("text") or "").strip()
                        if t_txt:
                            spans.append(RawSpan(turn_number=turn_num, kind="thinking", content=t_txt, started_at=ts))
                    elif btype == "text":
                        t_txt = str(blk.get("text") or "").strip()
                        if t_txt:
                            spans.append(RawSpan(turn_number=turn_num, kind="assistant", content=t_txt, started_at=ts))
                    elif btype in ("toolCall", "tool_use"):
                        cid = str(blk.get("id") or "")
                        tname = str(blk.get("name") or "tool")
                        args = blk.get("arguments") if "arguments" in blk else blk.get("input", {})
                        call_turn[cid] = turn_num
                        cmd_preview = (
                            str(args.get("command") or args.get("path") or args.get("file_path") or tname)
                            if isinstance(args, dict)
                            else str(args)
                        )
                        spans.append(
                            RawSpan(
                                turn_number=turn_num,
                                kind="tool_call",
                                name=tname,
                                content=cmd_preview[:240],
                                args_json=json.dumps(args, ensure_ascii=False)
                                if not isinstance(args, str)
                                else args,
                                external_span_id=cid,
                                started_at=ts,
                            )
                        )
        elif role == "toolResult":
            cid = str(msg.get("toolCallId") or "")
            tname = str(msg.get("toolName") or "tool")
            details = msg.get("details")
            if not isinstance(details, dict):
                details = {}
            exit_code = int(details.get("exitCode") or 0)
            is_err = bool(msg.get("isError")) or (exit_code != 0)
            lat = int(details.get("durationMs") or 0)
            res_txt = _join_content_text(content)
            spans.append(
                RawSpan(
                    turn_number=call_turn.get(cid, max(1, turn_num)),
                    kind="tool_result",
                    name=tname,
                    content=res_txt,
                    exit_code=exit_code,
                    is_error=is_err,
                    latency_ms=lat,
                    parent_external_id=cid,
                    started_at=ts,
                )
            )

    if not spans:
        return []

    outcome = ""
    if score is not None:
        outcome = "pass" if score >= 0.8 else "fail"
    elif status in ("error", "interrupted"):
        outcome = "fail"

    grader_parts: list[str] = []
    if status_reason:
        grader_parts.append(f"Trace status ({status}): {status_reason}")
    if meta.get("metrics"):
        grader_parts.append(f"Rubric metrics: {meta['metrics']}")

    run_prefix = str(meta.get("run") or model or "openclaw")
    ext_id = f"{run_prefix}:{task_id}" if task_id else (session_id or Path(source_name).stem)

    # Use the actual first user prompt as summary; keep score/category/status in structured fields
    summary = ""
    for sp in spans:
        if sp.kind == "user" and sp.content.strip():
            lines_clean = [
                ln.strip()
                for ln in sp.content.splitlines()
                if ln.strip()
                and not ln.strip().startswith("[")
                and "restricted, non-interactive environment" not in ln.lower()
            ]
            candidate = " ".join(lines_clean) if lines_clean else sp.content.strip()
            summary = " ".join(candidate.split())[:160]
            break
    if not summary:
        summary = task_id or ext_id

    return [
        RawTrace(
            external_id=ext_id,
            source_format="openclaw",
            task_id=task_id,
            model=model or run_prefix,
            agent_name=harness,
            status="error" if status in ("error", "interrupted") else "ok",
            outcome=outcome,
            reward=score,
            duration_ms=duration_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            grader_evidence="\n".join(grader_parts),
            summary=summary,
            metadata={
                "run": meta.get("run", ""),
                "task_category": task_category,
                "trace_status": status,
                "trace_status_reason": status_reason,
                "metrics": meta.get("metrics", ""),
                "cwd": cwd,
                "dataset_source": "internlm/WildClawBench-Trajectories",
            },
            started_at=started_at,
            spans=spans,
        )
    ]
