"""Parser for Claude Code session JSONL logs (~/.claude/projects/<project>/<session>.jsonl)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autopsy.importers.common import RawSpan, RawTrace


def parse_claude_code_jsonl(lines: list[dict[str, Any]], source_name: str = "session") -> list[RawTrace]:
    """Parse one Claude Code session JSONL stream into a RawTrace."""
    if not lines:
        return []

    session_id = ""
    model = ""
    cwd = ""
    git_branch = ""
    version = ""
    started_at = ""
    tokens_in = 0
    tokens_out = 0
    spans: list[RawSpan] = []
    turn_num = 0
    tool_use_turn: dict[str, int] = {}

    for entry in lines:
        if not isinstance(entry, dict):
            continue
        session_id = session_id or str(entry.get("sessionId") or "")
        cwd = cwd or str(entry.get("cwd") or "")
        git_branch = git_branch or str(entry.get("gitBranch") or "")
        version = version or str(entry.get("version") or "")
        ts = str(entry.get("timestamp") or "")
        if ts and not started_at:
            started_at = ts

        etype = entry.get("type")
        msg = entry.get("message")
        if not isinstance(msg, dict):
            msg = {}
        if not model and msg.get("model"):
            model = str(msg["model"])

        usage = msg.get("usage")
        if isinstance(usage, dict):
            tokens_in += int(usage.get("input_tokens") or 0)
            tokens_out += int(usage.get("output_tokens") or 0)

        content = msg.get("content")
        if etype == "user" or msg.get("role") == "user":
            if isinstance(content, str) and content.strip():
                turn_num += 1
                spans.append(RawSpan(turn_number=turn_num, kind="user", content=content, started_at=ts))
            elif isinstance(content, list):
                has_non_tool_result = any(
                    isinstance(b, dict) and b.get("type") != "tool_result" for b in content
                )
                if has_non_tool_result:
                    turn_num += 1
                for blk in content:
                    if isinstance(blk, str) and blk.strip():
                        spans.append(RawSpan(turn_number=max(1, turn_num), kind="user", content=blk, started_at=ts))
                    elif isinstance(blk, dict):
                        btype = blk.get("type")
                        if btype == "tool_result":
                            tuid = str(blk.get("tool_use_id") or "")
                            res_turn = tool_use_turn.get(tuid, max(1, turn_num))
                            raw_res = blk.get("content")
                            if isinstance(raw_res, list):
                                res_txt = "\n".join(
                                    str(x.get("text", x)) if isinstance(x, dict) else str(x)
                                    for x in raw_res
                                )
                            else:
                                res_txt = str(raw_res or "")
                            is_err = bool(blk.get("is_error"))
                            spans.append(
                                RawSpan(
                                    turn_number=res_turn,
                                    kind="tool_result",
                                    name=tuid,
                                    content=res_txt,
                                    exit_code=1 if is_err else 0,
                                    is_error=is_err,
                                    parent_external_id=tuid,
                                    started_at=ts,
                                )
                            )
                        elif btype == "text" and str(blk.get("text") or "").strip():
                            spans.append(
                                RawSpan(
                                    turn_number=max(1, turn_num),
                                    kind="user",
                                    content=str(blk["text"]),
                                    started_at=ts,
                                )
                            )
        elif etype == "assistant" or msg.get("role") == "assistant":
            turn_num += 1
            if isinstance(content, str) and content.strip():
                spans.append(RawSpan(turn_number=turn_num, kind="assistant", content=content, started_at=ts))
            elif isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "thinking":
                        spans.append(
                            RawSpan(
                                turn_number=turn_num,
                                kind="thinking",
                                content=str(blk.get("thinking") or blk.get("text") or ""),
                                started_at=ts,
                            )
                        )
                    elif btype == "text" and str(blk.get("text") or "").strip():
                        spans.append(
                            RawSpan(
                                turn_number=turn_num,
                                kind="assistant",
                                content=str(blk["text"]),
                                started_at=ts,
                            )
                        )
                    elif btype == "tool_use":
                        tuid = str(blk.get("id") or "")
                        tname = str(blk.get("name") or "tool")
                        inp = blk.get("input") or {}
                        tool_use_turn[tuid] = turn_num
                        spans.append(
                            RawSpan(
                                turn_number=turn_num,
                                kind="tool_call",
                                name=tname,
                                content=str(inp.get("command") or inp.get("file_path") or tname)
                                if isinstance(inp, dict)
                                else str(inp),
                                args_json=json.dumps(inp),
                                external_span_id=tuid,
                                started_at=ts,
                            )
                        )

    if not spans:
        return []

    has_err = any(s.is_error for s in spans)
    return [
        RawTrace(
            external_id=session_id or Path(source_name).stem,
            source_format="claude_code",
            task_id=git_branch or Path(cwd).name if cwd else "",
            model=model or "claude-code",
            agent_name="claude-code",
            status="error" if has_err else "ok",
            outcome="",
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            metadata={"cwd": cwd, "git_branch": git_branch, "claude_version": version},
            started_at=started_at,
            spans=spans,
        )
    ]
