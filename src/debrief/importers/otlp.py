"""Parser for OpenTelemetry / OTLP JSON exports (gen_ai.*, OpenInference, Traceloop)."""

import json
from typing import Any

from debrief.importers.common import RawSpan, RawTrace


def _attrs_to_dict(raw_attrs: Any) -> dict[str, Any]:
  if isinstance(raw_attrs, dict):
    return raw_attrs
  out: dict[str, Any] = {}
  if isinstance(raw_attrs, list):
    for item in raw_attrs:
      if not isinstance(item, dict) or "key" not in item:
        continue
      val = item.get("value")
      if isinstance(val, dict):
        for k in ("stringValue", "intValue", "doubleValue", "boolValue"):
          if k in val:
            out[item["key"]] = val[k]
            break
        else:
          out[item["key"]] = val
      else:
        out[item["key"]] = val
  return out


def parse_otlp_json(payload: dict[str, Any]) -> list[RawTrace]:
  grouped: dict[str, list[dict[str, Any]]] = {}
  for res_span in payload.get("resourceSpans", []):
    res_attrs = _attrs_to_dict(res_span.get("resource", {}).get("attributes", []))
    service = str(res_attrs.get("service.name") or "otlp")
    for scope_span in res_span.get("scopeSpans", []):
      for sp in scope_span.get("spans", []):
        tid = str(sp.get("traceId") or "unknown")
        grouped.setdefault(tid, []).append({"span": sp, "service": service})

  traces: list[RawTrace] = []
  for tid, entries in grouped.items():
    entries.sort(key=lambda e: int(e["span"].get("startTimeUnixNano") or 0))
    spans: list[RawSpan] = []
    model = ""
    agent_name = entries[0]["service"]
    turn_num = 0
    min_start = None
    max_end = None
    tokens_in = 0
    tokens_out = 0
    any_err = False

    for e in entries:
      sp = e["span"]
      attrs = _attrs_to_dict(sp.get("attributes", []))
      start_ns = int(sp.get("startTimeUnixNano") or 0)
      end_ns = int(sp.get("endTimeUnixNano") or start_ns)
      if start_ns and (min_start is None or start_ns < min_start):
        min_start = start_ns
      if end_ns and (max_end is None or end_ns > max_end):
        max_end = end_ns
      latency_ms = max(0, (end_ns - start_ns) // 1_000_000)

      model = model or str(
        attrs.get("gen_ai.request.model")
        or attrs.get("llm.model_name")
        or attrs.get("gen_ai.response.model")
        or ""
      )
      tin = int(attrs.get("gen_ai.usage.input_tokens") or attrs.get("llm.token_count.prompt") or 0)
      tout = int(
        attrs.get("gen_ai.usage.output_tokens") or attrs.get("llm.token_count.completion") or 0
      )
      tokens_in += tin
      tokens_out += tout

      status_code = (sp.get("status") or {}).get("code")
      is_err = status_code in (2, "ERROR", "STATUS_CODE_ERROR")
      any_err = any_err or is_err

      span_name = str(sp.get("name") or "span")
      prompt_txt = str(attrs.get("gen_ai.prompt") or attrs.get("input.value") or "")
      comp_txt = str(attrs.get("gen_ai.completion") or attrs.get("output.value") or "")
      tool_name = str(attrs.get("gen_ai.tool.name") or attrs.get("tool.name") or "")

      turn_num += 1
      if prompt_txt:
        spans.append(
          RawSpan(
            turn_number=turn_num,
            kind="user",
            name=span_name,
            content=prompt_txt,
            tokens_in=tin,
            external_span_id=str(sp.get("spanId") or ""),
            parent_external_id=str(sp.get("parentSpanId") or ""),
          )
        )
      if tool_name or "tool" in span_name.lower():
        spans.append(
          RawSpan(
            turn_number=turn_num,
            kind="tool_call",
            name=tool_name or span_name,
            content=str(attrs.get("tool.parameters") or prompt_txt or span_name),
            args_json=json.dumps(attrs.get("tool.parameters") or {}),
            is_error=is_err,
            exit_code=1 if is_err else 0,
            latency_ms=latency_ms,
            external_span_id=str(sp.get("spanId") or ""),
            parent_external_id=str(sp.get("parentSpanId") or ""),
          )
        )
        if comp_txt:
          spans.append(
            RawSpan(
              turn_number=turn_num,
              kind="tool_result",
              name=tool_name or span_name,
              content=comp_txt,
              is_error=is_err,
              exit_code=1 if is_err else 0,
            )
          )
      elif comp_txt:
        turn_num += 1 if prompt_txt else 0
        spans.append(
          RawSpan(
            turn_number=turn_num,
            kind="assistant",
            name=span_name,
            content=comp_txt,
            tokens_out=tout,
            latency_ms=latency_ms,
            is_error=is_err,
            external_span_id=str(sp.get("spanId") or ""),
            parent_external_id=str(sp.get("parentSpanId") or ""),
          )
        )
      elif not prompt_txt:
        spans.append(
          RawSpan(
            turn_number=turn_num,
            kind="span",
            name=span_name,
            content=json.dumps(attrs),
            latency_ms=latency_ms,
            is_error=is_err,
            external_span_id=str(sp.get("spanId") or ""),
            parent_external_id=str(sp.get("parentSpanId") or ""),
          )
        )

    duration_ms = max(0, (max_end - min_start) // 1_000_000) if (min_start and max_end) else 0
    traces.append(
      RawTrace(
        external_id=tid,
        source_format="otlp",
        model=model or "unknown",
        agent_name=agent_name,
        status="error" if any_err else "ok",
        outcome="fail" if any_err else "",
        duration_ms=duration_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        spans=spans,
      )
    )
  return traces
