"""Parsers for local coding-agent trace dumps: Codex CLI, Cursor transcripts, and Antigravity."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from autopsy.importers.common import RawSpan, RawTrace


def _as_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    return json.dumps(val, ensure_ascii=False)


def parse_codex_jsonl(lines: list[dict[str, Any]], source_name: str = "codex") -> list[RawTrace]:
    """Parse Codex CLI rollout JSONL (~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl)."""
    if not lines:
        return []

    session_id = ""
    cwd = ""
    model = ""
    started_at = ""
    tokens_in = 0
    tokens_out = 0
    tokens_reasoning = 0
    spans: list[RawSpan] = []
    turn_num = 0
    call_turn: dict[str, int] = {}

    for entry in lines:
        if not isinstance(entry, dict):
            continue
        ts = str(entry.get("timestamp") or "")
        if ts and not started_at:
            started_at = ts
        etype = entry.get("type")
        payload = entry.get("payload")
        if not isinstance(payload, dict):
            payload = entry

        if etype == "session_meta":
            session_id = str(payload.get("id") or session_id)
            cwd = str(payload.get("cwd") or cwd)
            model = str(payload.get("model") or model)
            continue
        if etype == "turn_context":
            model = str(payload.get("model") or model)
            cwd = str(payload.get("cwd") or cwd)
            continue

        if etype == "event_msg":
            ev_type = payload.get("type")
            if ev_type == "user_message" and payload.get("message"):
                turn_num += 1
                spans.append(RawSpan(turn_number=turn_num, kind="user", content=str(payload["message"]), started_at=ts))
            elif ev_type == "agent_message" and payload.get("message"):
                turn_num += 1
                spans.append(RawSpan(turn_number=turn_num, kind="assistant", content=str(payload["message"]), started_at=ts))
            elif ev_type == "agent_reasoning" and payload.get("text"):
                spans.append(RawSpan(turn_number=max(1, turn_num), kind="thinking", content=str(payload["text"]), started_at=ts))
            elif ev_type == "token_count":
                info = payload.get("info")
                usage = info.get("total_token_usage") if isinstance(info, dict) else None
                if isinstance(usage, dict):
                    tokens_in = max(tokens_in, int(usage.get("input_tokens") or 0))
                    tokens_out = max(tokens_out, int(usage.get("output_tokens") or 0))
                    tokens_reasoning = max(tokens_reasoning, int(usage.get("reasoning_output_tokens") or 0))
            continue

        # Standard Codex `response_item` entries
        item_type = payload.get("type") if etype == "response_item" else etype
        if item_type == "message":
            role = str(payload.get("role") or "assistant").lower()
            content = payload.get("content")
            parts: list[str] = []
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for p in content:
                    if isinstance(p, dict) and p.get("text"):
                        parts.append(str(p["text"]))
                    elif isinstance(p, str):
                        parts.append(p)
            body = "\n".join(x for x in parts if x.strip())
            if body:
                turn_num += 1
                kind = "user" if role == "user" else ("system" if role in ("system", "developer") else "assistant")
                spans.append(RawSpan(turn_number=turn_num, kind=kind, content=body, started_at=ts))
        elif item_type == "reasoning":
            summary = payload.get("summary") or payload.get("content") or []
            txt = "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in summary) if isinstance(summary, list) else str(summary)
            if txt.strip():
                spans.append(RawSpan(turn_number=max(1, turn_num), kind="thinking", content=txt, started_at=ts))
        elif item_type in ("function_call", "custom_tool_call"):
            turn_num += 1
            cid = str(payload.get("call_id") or "")
            name = str(payload.get("name") or "tool")
            args = payload.get("arguments") or payload.get("input") or "{}"
            call_turn[cid] = turn_num
            spans.append(
                RawSpan(
                    turn_number=turn_num,
                    kind="tool_call",
                    name=name,
                    content=_as_str(args)[:200],
                    args_json=_as_str(args),
                    external_span_id=cid,
                    started_at=ts,
                )
            )
        elif item_type in ("function_call_output", "custom_tool_call_output"):
            cid = str(payload.get("call_id") or "")
            out_txt = _as_str(payload.get("output") or "")
            is_err = False
            exit_code = 0
            m = re.search(r"Exit code:\s*(\d+)", out_txt)
            if m:
                exit_code = int(m.group(1))
                is_err = exit_code != 0
            spans.append(
                RawSpan(
                    turn_number=call_turn.get(cid, max(1, turn_num)),
                    kind="tool_result",
                    name=cid,
                    content=out_txt,
                    exit_code=exit_code,
                    is_error=is_err,
                    parent_external_id=cid,
                    started_at=ts,
                )
            )

    if not spans:
        return []

    has_err = any(s.is_error for s in spans)
    return [
        RawTrace(
            external_id=session_id or Path(source_name).stem,
            source_format="codex",
            task_id=Path(cwd).name if cwd else "",
            model=model or "codex",
            agent_name="codex",
            status="error" if has_err else "ok",
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            tokens_reasoning=tokens_reasoning,
            metadata={"cwd": cwd},
            started_at=started_at,
            spans=spans,
        )
    ]


def parse_cursor_transcript_text(raw_text: str, source_name: str = "cursor-transcript") -> list[RawTrace]:
    """Parse Cursor plain-text agent transcript files (~/.cursor/projects/.../agent-transcripts/*.txt)."""
    lines = raw_text.splitlines()
    spans: list[RawSpan] = []
    turn_num = 0
    cur_role = ""
    buf: list[str] = []

    def _flush() -> None:
        nonlocal buf
        text = "\n".join(buf).strip()
        buf = []
        if not text:
            return
        if cur_role == "user":
            spans.append(RawSpan(turn_number=max(1, turn_num), kind="user", content=text))
        elif cur_role == "thinking":
            spans.append(RawSpan(turn_number=max(1, turn_num), kind="thinking", content=text))
        elif cur_role == "tool_call":
            first = text.splitlines()[0] if text else "tool"
            spans.append(RawSpan(turn_number=max(1, turn_num), kind="tool_call", name=first[:40], content=text))
        elif cur_role == "tool_result":
            is_err = "error" in text.lower()[:120] or "exit code: 1" in text.lower()
            spans.append(RawSpan(turn_number=max(1, turn_num), kind="tool_result", content=text, is_error=is_err, exit_code=1 if is_err else 0))
        else:
            spans.append(RawSpan(turn_number=max(1, turn_num), kind="assistant", content=text))

    for line in lines:
        stripped = line.strip()
        if stripped in ("user:", "User:", "USER:"):
            _flush()
            turn_num += 1
            cur_role = "user"
        elif stripped in ("assistant:", "Assistant:", "ASSISTANT:"):
            _flush()
            turn_num += 1
            cur_role = "assistant"
        elif stripped.startswith("[Thinking]"):
            _flush()
            cur_role = "thinking"
            rest = stripped.removeprefix("[Thinking]").strip()
            if rest:
                buf.append(rest)
        elif stripped.startswith("[Tool call]"):
            _flush()
            cur_role = "tool_call"
            rest = stripped.removeprefix("[Tool call]").strip()
            if rest:
                buf.append(rest)
        elif stripped.startswith("[Tool result]"):
            _flush()
            cur_role = "tool_result"
            rest = stripped.removeprefix("[Tool result]").strip()
            if rest:
                buf.append(rest)
        else:
            buf.append(line)
    _flush()

    if not spans:
        return []
    return [
        RawTrace(
            external_id=Path(source_name).stem,
            source_format="cursor",
            model="cursor-agent",
            agent_name="cursor",
            status="error" if any(s.is_error for s in spans) else "ok",
            spans=spans,
        )
    ]


def parse_cursor_jsonl(lines: list[dict[str, Any]], source_name: str = "cursor") -> list[RawTrace]:
    """Parse Cursor JSONL transcript files (~/.cursor/projects/.../agent-transcripts/*.jsonl)."""
    spans: list[RawSpan] = []
    turn_num = 0
    for entry in lines:
        if not isinstance(entry, dict):
            continue
        msg = entry.get("message")
        if not isinstance(msg, dict):
            msg = entry
        role = str(entry.get("role") or msg.get("role") or "assistant").lower()
        content = msg.get("content")
        turn_num += 1
        if isinstance(content, str) and content.strip():
            spans.append(RawSpan(turn_number=turn_num, kind="user" if role == "user" else "assistant", content=content))
        elif isinstance(content, list):
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "thinking":
                    spans.append(RawSpan(turn_number=turn_num, kind="thinking", content=str(blk.get("thinking") or blk.get("text") or "")))
                elif btype == "text" and str(blk.get("text") or "").strip():
                    spans.append(RawSpan(turn_number=turn_num, kind="user" if role == "user" else "assistant", content=str(blk["text"])))
                elif btype == "tool_use":
                    spans.append(
                        RawSpan(
                            turn_number=turn_num,
                            kind="tool_call",
                            name=str(blk.get("name") or "tool"),
                            content=_as_str(blk.get("input") or "")[:200],
                            args_json=_as_str(blk.get("input") or "{}"),
                        )
                    )
                elif btype == "tool_result":
                    is_err = bool(blk.get("is_error"))
                    spans.append(
                        RawSpan(
                            turn_number=turn_num,
                            kind="tool_result",
                            content=_as_str(blk.get("content") or ""),
                            is_error=is_err,
                            exit_code=1 if is_err else 0,
                        )
                    )
    if not spans:
        return []
    return [
        RawTrace(
            external_id=Path(source_name).stem,
            source_format="cursor",
            model="cursor-agent",
            agent_name="cursor",
            status="error" if any(s.is_error for s in spans) else "ok",
            spans=spans,
        )
    ]


def parse_antigravity(records: list[dict[str, Any]], source_name: str = "antigravity") -> list[RawTrace]:
    """Parse Antigravity / Gemini trajectory JSON/JSONL dumps (contents/parts or trajectory steps)."""
    traces: list[RawTrace] = []
    for idx, rec in enumerate(records):
        spans: list[RawSpan] = []
        turn_num = 0
        model = str(rec.get("model") or rec.get("modelName") or "gemini-antigravity")

        # Format A: Antigravity cascade / trajectory steps
        steps = rec.get("steps") or (rec.get("trajectory") or {}).get("steps")
        if isinstance(steps, list) and steps:
            for st in steps:
                if not isinstance(st, dict):
                    continue
                stype = str(st.get("type") or "")
                turn_num += 1
                if "USER_INPUT" in stype or st.get("userInput"):
                    ui = st.get("userInput") or {}
                    txt = _as_str(ui.get("userResponse") or ui.get("items") or ui)
                    spans.append(RawSpan(turn_number=turn_num, kind="user", content=txt))
                elif st.get("plannerResponse"):
                    pr = st["plannerResponse"]
                    if pr.get("thinking"):
                        spans.append(RawSpan(turn_number=turn_num, kind="thinking", content=_as_str(pr["thinking"])))
                    if pr.get("response") or pr.get("modifiedResponse"):
                        spans.append(
                            RawSpan(
                                turn_number=turn_num,
                                kind="assistant",
                                content=_as_str(pr.get("modifiedResponse") or pr.get("response")),
                            )
                        )
                    for tc in pr.get("toolCalls") or []:
                        if isinstance(tc, dict):
                            spans.append(
                                RawSpan(
                                    turn_number=turn_num,
                                    kind="tool_call",
                                    name=str(tc.get("name") or "tool"),
                                    content=_as_str(tc.get("argumentsJson") or tc.get("args") or ""),
                                    args_json=_as_str(tc.get("argumentsJson") or tc.get("args") or "{}"),
                                )
                            )
                elif st.get("runCommand"):
                    rc = st["runCommand"]
                    cmd = str(rc.get("commandLine") or rc.get("command") or "")
                    out = str(rc.get("combinedOutput") or rc.get("output") or "")
                    ec = int(rc.get("exitCode") or 0)
                    spans.append(RawSpan(turn_number=turn_num, kind="tool_call", name="run_command", content=cmd))
                    if out:
                        spans.append(RawSpan(turn_number=turn_num, kind="tool_result", name="run_command", content=out, exit_code=ec, is_error=ec != 0))
                else:
                    spans.append(RawSpan(turn_number=turn_num, kind="span", name=stype or "step", content=_as_str(st)))

        # Format B: Gemini contents[].parts[]
        contents = rec.get("contents")
        if isinstance(contents, list) and not spans:
            for item in contents:
                if not isinstance(item, dict):
                    continue
                role = str(item.get("role") or "model").lower()
                turn_num += 1
                for part in item.get("parts") or []:
                    if not isinstance(part, dict):
                        continue
                    if part.get("thought") and part.get("text"):
                        spans.append(RawSpan(turn_number=turn_num, kind="thinking", content=str(part["text"])))
                    elif part.get("text"):
                        spans.append(RawSpan(turn_number=turn_num, kind="user" if role == "user" else "assistant", content=str(part["text"])))
                    elif part.get("functionCall"):
                        fc = part["functionCall"]
                        spans.append(
                            RawSpan(
                                turn_number=turn_num,
                                kind="tool_call",
                                name=str(fc.get("name") or "tool"),
                                content=_as_str(fc.get("args") or ""),
                                args_json=_as_str(fc.get("args") or "{}"),
                            )
                        )
                    elif part.get("functionResponse"):
                        fr = part["functionResponse"]
                        spans.append(
                            RawSpan(
                                turn_number=turn_num,
                                kind="tool_result",
                                name=str(fr.get("name") or "tool"),
                                content=_as_str(fr.get("response") or ""),
                            )
                        )

        if spans:
            traces.append(
                RawTrace(
                    external_id=str(rec.get("cascadeId") or rec.get("id") or f"{Path(source_name).stem}_{idx}"),
                    source_format="antigravity",
                    model=model,
                    agent_name="antigravity",
                    status="error" if any(s.is_error for s in spans) else "ok",
                    spans=spans,
                )
            )
    return traces
