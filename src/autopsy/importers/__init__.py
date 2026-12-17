"""Unified batch trace import pipeline with format auto-detection (including .zip archives)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

from autopsy.importers.claude_code import parse_claude_code_jsonl
from autopsy.importers.coding_agents import (
  parse_antigravity,
  parse_codex_jsonl,
  parse_cursor_jsonl,
  parse_cursor_transcript_text,
)
from autopsy.importers.common import RawTrace, normalize_raw_trace
from autopsy.importers.formats import parse_braintrust, parse_generic_jsonl, parse_langfuse
from autopsy.importers.openclaw import parse_openclaw_jsonl
from autopsy.importers.otlp import parse_otlp_json
from autopsy.store import DatasetStore


def detect_format(payload: Any) -> str:
  if isinstance(payload, dict):
    if "resourceSpans" in payload:
      return "otlp"
    if (
      "cascadeId" in payload
      or "trajectory" in payload
      or ("contents" in payload and isinstance(payload["contents"], list))
    ):
      return "antigravity"
    if "observations" in payload or ("trace" in payload and isinstance(payload["trace"], dict)):
      return "langfuse"
    if "scores" in payload and ("experiment_name" in payload or "dataset_record_id" in payload):
      return "braintrust"
    return "jsonl"

  if isinstance(payload, list) and payload:
    first = payload[0]
    if isinstance(first, dict):
      if first.get("type") == "session" and (
        first.get("harness") == "openclaw" or "trace_status" in first
      ):
        return "openclaw"
      if first.get("type") in ("session_meta", "turn_context", "response_item", "event_msg") and (
        "payload" in first or "call_id" in first
      ):
        return "codex"
      if "sessionId" in first or (
        first.get("type") in ("user", "assistant", "system", "summary")
        and isinstance(first.get("message"), dict)
      ):
        return "claude_code"
      if (
        first.get("role") in ("user", "assistant")
        and isinstance(first.get("message"), dict)
        and "sessionId" not in first
      ):
        return "cursor"
      if (
        "cascadeId" in first
        or "trajectory" in first
        or ("contents" in first and isinstance(first["contents"], list))
      ):
        return "antigravity"
      if "resourceSpans" in first:
        return "otlp"
      if "observations" in first or ("trace" in first and isinstance(first["trace"], dict)):
        return "langfuse"
      if "scores" in first and (
        "experiment_name" in first
        or "dataset_record_id" in first
        or "span_attributes" in first
        or "metrics" in first
      ):
        return "braintrust"
  return "jsonl"


def parse_text_payload(
  raw_text: str,
  *,
  fmt: str = "auto",
  source_name: str = "upload",
) -> tuple[str, list[RawTrace]]:
  text = raw_text.strip()
  if not text:
    return "jsonl", []

  # Cursor plain-text transcript detection
  if fmt == "cursor_txt" or (
    fmt == "auto"
    and (source_name.endswith(".txt") or text.startswith(("user:\n", "User:\n", "USER:\n")))
    and ("\nassistant:" in text or "\nAssistant:" in text or "\n[Tool call]" in text)
  ):
    return "cursor", parse_cursor_transcript_text(text, source_name=source_name)

  parsed: Any
  try:
    parsed = json.loads(text)
  except json.JSONDecodeError:
    parsed = []
    for line in text.splitlines():
      line = line.strip()
      if not line:
        continue
      try:
        parsed.append(json.loads(line))
      except json.JSONDecodeError:
        continue

  chosen = detect_format(parsed) if fmt == "auto" else fmt

  if chosen == "otlp":
    if isinstance(parsed, list):
      out: list[RawTrace] = []
      for item in parsed:
        if isinstance(item, dict):
          out.extend(parse_otlp_json(item))
      return "otlp", out
    return "otlp", parse_otlp_json(parsed)

  records = parsed if isinstance(parsed, list) else [parsed]
  records = [r for r in records if isinstance(r, dict)]

  if chosen == "claude_code":
    return "claude_code", parse_claude_code_jsonl(records, source_name=source_name)
  if chosen == "openclaw":
    return "openclaw", parse_openclaw_jsonl(records, source_name=source_name)
  if chosen == "codex":
    return "codex", parse_codex_jsonl(records, source_name=source_name)
  if chosen == "cursor":
    return "cursor", parse_cursor_jsonl(records, source_name=source_name)
  if chosen == "antigravity":
    return "antigravity", parse_antigravity(records, source_name=source_name)
  if chosen == "langfuse":
    return "langfuse", parse_langfuse(records)
  if chosen == "braintrust":
    return "braintrust", parse_braintrust(records)
  return "jsonl", parse_generic_jsonl(records)


def import_text_into_store(
  store: DatasetStore,
  raw_text: str,
  *,
  fmt: str = "auto",
  source_name: str = "upload",
  scrub_secrets: bool = True,
) -> dict[str, Any]:
  detected, raw_traces = parse_text_payload(raw_text, fmt=fmt, source_name=source_name)
  trace_rows: list[dict[str, Any]] = []
  span_rows: list[dict[str, Any]] = []
  for rt in raw_traces:
    tr_row, sp_rows = normalize_raw_trace(rt, scrub_secrets=scrub_secrets)
    trace_rows.append(tr_row)
    span_rows.extend(sp_rows)

  counts = store.add_traces_and_spans(trace_rows, span_rows)
  return {"format": detected, **counts}


def import_zip_bytes_into_store(
  store: DatasetStore,
  zip_bytes: bytes,
  *,
  fmt: str = "auto",
  scrub_secrets: bool = True,
) -> dict[str, Any]:
  total_traces = 0
  total_skipped = 0
  total_spans = 0
  files_processed = 0
  formats_seen: set[str] = set()

  with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
    for info in zf.infolist():
      if info.is_dir() or "__MACOSX" in info.filename:
        continue
      if not info.filename.lower().endswith((".jsonl", ".json", ".txt")):
        continue
      raw_text = zf.read(info.filename).decode("utf-8", errors="replace")
      result = import_text_into_store(
        store, raw_text, fmt=fmt, source_name=Path(info.filename).name, scrub_secrets=scrub_secrets
      )
      files_processed += 1
      if result["imported_traces"] > 0 or result["skipped_duplicates"] > 0:
        formats_seen.add(result["format"])
      total_traces += result["imported_traces"]
      total_skipped += result["skipped_duplicates"]
      total_spans += result["imported_spans"]

  return {
    "files_processed": files_processed,
    "formats": sorted(formats_seen),
    "imported_traces": total_traces,
    "skipped_duplicates": total_skipped,
    "imported_spans": total_spans,
  }


def import_path_into_store(
  store: DatasetStore,
  path: str | Path,
  *,
  fmt: str = "auto",
  scrub_secrets: bool = True,
) -> dict[str, Any]:
  """Import a trace file, ZIP archive, or directory into a dataset.

  Raises:
    FileNotFoundError: The requested path does not exist.
    OSError: A trace file cannot be read.
  """
  p = Path(path).expanduser()
  if p.is_file() and p.suffix.lower() == ".zip":
    return import_zip_bytes_into_store(store, p.read_bytes(), fmt=fmt, scrub_secrets=scrub_secrets)

  files: list[Path]
  if p.is_dir():
    files = sorted(
      f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in (".jsonl", ".json", ".txt")
    )
  elif p.is_file():
    files = [p]
  else:
    raise FileNotFoundError(f"Trace path not found: {p}")

  total_traces = 0
  total_skipped = 0
  total_spans = 0
  formats_seen: set[str] = set()
  for f in files:
    result = import_text_into_store(
      store,
      f.read_text(encoding="utf-8", errors="replace"),
      fmt=fmt,
      source_name=f.name,
      scrub_secrets=scrub_secrets,
    )
    if result["imported_traces"] > 0 or result["skipped_duplicates"] > 0:
      formats_seen.add(result["format"])
    total_traces += result["imported_traces"]
    total_skipped += result["skipped_duplicates"]
    total_spans += result["imported_spans"]

  return {
    "files_processed": len(files),
    "formats": sorted(formats_seen),
    "imported_traces": total_traces,
    "skipped_duplicates": total_skipped,
    "imported_spans": total_spans,
  }
