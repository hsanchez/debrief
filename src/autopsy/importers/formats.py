"""Parsers for Langfuse, Braintrust, and generic JSONL trace exports."""

from __future__ import annotations

import json
from typing import Any

from autopsy.importers.common import RawSpan, RawTrace


def _to_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    return json.dumps(val, ensure_ascii=False)


def _dict_or_empty(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _outcome_from_scores(scores: Any) -> tuple[str, float | None]:
    if isinstance(scores, dict):
        vals = [v for v in scores.values() if isinstance(v, (int, float))]
        if vals:
            avg = sum(vals) / len(vals)
            return ("pass" if avg >= 0.5 else "fail"), float(avg)
    elif isinstance(scores, list):
        nums = [
            value
            for score in scores
            if isinstance(score, dict) and isinstance(value := score.get("value"), (int, float))
        ]
        if nums:
            avg = sum(nums) / len(nums)
            return ("pass" if avg >= 0.5 else "fail"), float(avg)
    return "", None


def parse_langfuse(records: list[dict[str, Any]]) -> list[RawTrace]:
    traces: list[RawTrace] = []
    for idx, rec in enumerate(records):
        tr = rec.get("trace")
        if not isinstance(tr, dict):
            tr = rec
        obs_list = rec.get("observations") or tr.get("observations") or []
        scores = rec.get("scores") or tr.get("scores") or []
        outcome, reward = _outcome_from_scores(scores)

        spans: list[RawSpan] = []
        turn_num = 0
        model = str(tr.get("model") or "")
        tokens_in = 0
        tokens_out = 0

        if tr.get("input") and not obs_list:
            turn_num += 1
            spans.append(RawSpan(turn_number=turn_num, kind="user", content=_to_str(tr["input"])))

        for obs in obs_list:
            if not isinstance(obs, dict):
                continue
            otype = str(obs.get("type") or "SPAN").upper()
            oname = str(obs.get("name") or otype.lower())
            model = model or str(obs.get("model") or "")
            usage = _dict_or_empty(obs.get("usage"))
            tin = int(usage.get("input") or usage.get("promptTokens") or 0)
            tout = int(usage.get("output") or usage.get("completionTokens") or 0)
            tokens_in += tin
            tokens_out += tout
            is_err = str(obs.get("level") or "").upper() == "ERROR"

            turn_num += 1
            if obs.get("input") is not None:
                spans.append(
                    RawSpan(
                        turn_number=turn_num,
                        kind="tool_call" if "tool" in oname.lower() else "user",
                        name=oname,
                        content=_to_str(obs["input"]),
                        is_error=is_err,
                        external_span_id=str(obs.get("id") or ""),
                        parent_external_id=str(obs.get("parentObservationId") or ""),
                    )
                )
            if obs.get("output") is not None:
                kind = "tool_result" if "tool" in oname.lower() else ("assistant" if otype == "GENERATION" else "span")
                if kind == "assistant" and obs.get("input") is not None:
                    turn_num += 1
                spans.append(
                    RawSpan(
                        turn_number=turn_num,
                        kind=kind,
                        name=oname,
                        content=_to_str(obs["output"]),
                        tokens_in=tin,
                        tokens_out=tout,
                        is_error=is_err,
                        exit_code=1 if is_err else 0,
                        external_span_id=str(obs.get("id") or ""),
                        parent_external_id=str(obs.get("parentObservationId") or ""),
                    )
                )

        if tr.get("output") and not obs_list:
            turn_num += 1
            spans.append(RawSpan(turn_number=turn_num, kind="assistant", content=_to_str(tr["output"])))

        meta = _dict_or_empty(tr.get("metadata"))
        traces.append(
            RawTrace(
                external_id=str(tr.get("id") or f"lf_{idx}"),
                source_format="langfuse",
                task_id=str(meta.get("task_id") or tr.get("name") or ""),
                model=model or "unknown",
                agent_name=str(tr.get("name") or "langfuse"),
                outcome=outcome,
                reward=reward,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=float(tr.get("totalCost") or 0.0),
                metadata=meta,
                started_at=str(tr.get("timestamp") or ""),
                spans=spans,
            )
        )
    return traces


def parse_braintrust(records: list[dict[str, Any]]) -> list[RawTrace]:
    traces: list[RawTrace] = []
    for idx, rec in enumerate(records):
        scores = rec.get("scores") or {}
        outcome, reward = _outcome_from_scores(scores)
        meta = _dict_or_empty(rec.get("metadata"))
        metrics = _dict_or_empty(rec.get("metrics"))
        spans: list[RawSpan] = []
        turn_num = 0

        if isinstance(rec.get("spans"), list) and rec["spans"]:
            for sp in rec["spans"]:
                if not isinstance(sp, dict):
                    continue
                turn_num += 1
                sp_attr = _dict_or_empty(sp.get("span_attributes"))
                sp_type = str(sp_attr.get("type") or sp.get("type") or "span").lower()
                sp_name = str(sp_attr.get("name") or sp.get("name") or sp_type)
                is_err = bool(sp.get("error"))
                if sp.get("input") is not None:
                    spans.append(
                        RawSpan(
                            turn_number=turn_num,
                            kind="tool_call" if sp_type == "tool" else "user",
                            name=sp_name,
                            content=_to_str(sp["input"]),
                            is_error=is_err,
                        )
                    )
                if sp.get("output") is not None or sp.get("error"):
                    spans.append(
                        RawSpan(
                            turn_number=turn_num + (0 if sp_type == "tool" else 1),
                            kind="tool_result" if sp_type == "tool" else "assistant",
                            name=sp_name,
                            content=_to_str(sp.get("error") or sp.get("output")),
                            is_error=is_err,
                            exit_code=1 if is_err else 0,
                        )
                    )
                    if sp_type != "tool":
                        turn_num += 1
        else:
            if rec.get("input") is not None:
                turn_num += 1
                spans.append(RawSpan(turn_number=turn_num, kind="user", content=_to_str(rec["input"])))
            if rec.get("output") is not None:
                turn_num += 1
                spans.append(RawSpan(turn_number=turn_num, kind="assistant", content=_to_str(rec["output"])))

        traces.append(
            RawTrace(
                external_id=str(rec.get("id") or rec.get("span_id") or f"bt_{idx}"),
                source_format="braintrust",
                task_id=str(rec.get("dataset_record_id") or meta.get("task_id") or ""),
                model=str(meta.get("model") or rec.get("model") or "unknown"),
                agent_name=str(rec.get("experiment_name") or "braintrust"),
                outcome=outcome,
                reward=reward,
                duration_ms=int(float(metrics.get("duration") or 0) * 1000),
                tokens_in=int(metrics.get("prompt_tokens") or 0),
                tokens_out=int(metrics.get("completion_tokens") or 0),
                cost_usd=float(metrics.get("estimated_cost") or 0.0),
                grader_evidence=_to_str(rec.get("expected") or ""),
                metadata=meta,
                started_at=str(rec.get("created") or ""),
                spans=spans,
            )
        )
    return traces


def parse_generic_jsonl(records: list[dict[str, Any]]) -> list[RawTrace]:
    traces: list[RawTrace] = []
    for idx, rec in enumerate(records):
        messages = rec.get("messages") or rec.get("turns") or rec.get("steps") or []
        spans: list[RawSpan] = []
        turn_num = 0

        if isinstance(messages, list) and messages:
            for m in messages:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or m.get("speaker") or "assistant").lower()
                kind = (
                    "user"
                    if role == "user"
                    else "system"
                    if role == "system"
                    else "tool_result"
                    if role == "tool"
                    else "assistant"
                )
                if kind != "tool_result":
                    turn_num += 1
                if m.get("thinking") or m.get("reasoning"):
                    spans.append(
                        RawSpan(
                            turn_number=max(1, turn_num),
                            kind="thinking",
                            content=_to_str(m.get("thinking") or m.get("reasoning")),
                        )
                    )
                if m.get("content"):
                    spans.append(
                        RawSpan(
                            turn_number=max(1, turn_num),
                            kind=kind,
                            name=str(m.get("name") or ""),
                            content=_to_str(m["content"]),
                            exit_code=int(m.get("exit_code") or 0),
                            is_error=bool(m.get("is_error") or (m.get("exit_code") not in (0, None))),
                        )
                    )
                for tc in m.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function")
                    if not isinstance(fn, dict):
                        fn = tc
                    spans.append(
                        RawSpan(
                            turn_number=max(1, turn_num),
                            kind="tool_call",
                            name=str(fn.get("name") or "tool"),
                            content=_to_str(fn.get("arguments") or fn.get("args") or ""),
                            args_json=_to_str(fn.get("arguments") or fn.get("args") or "{}"),
                            external_span_id=str(tc.get("id") or ""),
                        )
                    )
        else:
            if rec.get("prompt") or rec.get("input"):
                turn_num += 1
                spans.append(
                    RawSpan(turn_number=turn_num, kind="user", content=_to_str(rec.get("prompt") or rec.get("input")))
                )
            if rec.get("response") or rec.get("output"):
                turn_num += 1
                spans.append(
                    RawSpan(
                        turn_number=turn_num,
                        kind="assistant",
                        content=_to_str(rec.get("response") or rec.get("output")),
                    )
                )

        raw_outcome = str(rec.get("outcome") or "").lower()
        reward = rec.get("reward")
        if not raw_outcome and isinstance(rec.get("passed"), bool):
            raw_outcome = "pass" if rec["passed"] else "fail"
        elif not raw_outcome and isinstance(reward, (int, float)):
            raw_outcome = "pass" if reward > 0 else "fail"

        meta = _dict_or_empty(rec.get("metadata"))
        traces.append(
            RawTrace(
                external_id=str(rec.get("id") or rec.get("trace_id") or rec.get("session_id") or f"row_{idx}"),
                source_format="jsonl",
                task_id=str(rec.get("task_id") or meta.get("task_id") or ""),
                model=str(rec.get("model") or meta.get("model") or "unknown"),
                agent_name=str(rec.get("agent") or rec.get("agent_name") or ""),
                status=str(rec.get("status") or ("error" if raw_outcome == "fail" else "ok")),
                outcome=raw_outcome,
                reward=float(reward) if isinstance(reward, (int, float)) else None,
                duration_ms=int(rec.get("duration_ms") or 0),
                tokens_in=int(rec.get("tokens_in") or 0),
                tokens_out=int(rec.get("tokens_out") or 0),
                tokens_reasoning=int(rec.get("tokens_reasoning") or 0),
                cost_usd=float(rec.get("cost_usd") or 0.0),
                grader_evidence=_to_str(rec.get("grader_evidence") or rec.get("error") or ""),
                summary=str(rec.get("summary") or ""),
                metadata=meta,
                started_at=str(rec.get("started_at") or rec.get("timestamp") or ""),
                spans=spans,
            )
        )
    return traces
