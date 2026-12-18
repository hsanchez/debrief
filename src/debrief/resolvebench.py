"""Fetch real non-coding customer-support agent trajectories from Hugging Face `Hubble42/ResolveBench` (CC-BY-4.0).

100 customer-support tasks across Airlines (34), Hotels (33), and Utilities (33), run across
8 frontier model configurations × 8 trials (6,400 scored runs) in a single 4.4 MB Parquet file.
"""

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq

from debrief.importers.common import RawSpan, RawTrace, normalize_raw_trace
from debrief.store import DatasetStore

RESOLVEBENCH_PARQUET_URL = (
  "https://huggingface.co/datasets/Hubble42/ResolveBench/resolve/main/resolvebench_runs.parquet"
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
  "claude-fable-5": "Claude Fable 5",
  "claude-opus-4-8": "Claude Opus 4.8",
  "claude-opus-4-8-high": "Claude Opus 4.8 High",
  "openai-gpt-5.6-sol": "GPT-5.6 Sol",
  "openai-gpt-5.5": "GPT-5.5",
  "openai-gpt-5.5-high": "GPT-5.5 High",
  "kimi-k3": "Kimi K3",
  "kimi-k2.6-high": "Kimi K2.6 High",
}

DEFAULT_MODELS: list[str] = [
  "claude-fable-5",
  "openai-gpt-5.6-sol",
  "kimi-k3",
  "kimi-k2.6-high",
]


def _format_args(raw_args: Any) -> str:
  if raw_args is None:
    return "{}"
  if isinstance(raw_args, str):
    return raw_args
  try:
    return json.dumps(raw_args, ensure_ascii=False)
  except (TypeError, ValueError, RecursionError):
    return str(raw_args)


def resolvebench_row_to_raw_trace(row: dict[str, Any]) -> RawTrace:
  """Convert one row from `resolvebench_runs.parquet` into a canonical `RawTrace`."""
  run_id = str(row.get("run_id") or "")
  task_id = str(row.get("task_id") or "")
  domain = str(row.get("domain") or "")
  category = str(row.get("category") or "")
  difficulty = int(row.get("difficulty") or 0)
  model_raw = str(row.get("model") or "")
  model = MODEL_DISPLAY_NAMES.get(model_raw, model_raw)
  trial = int(row.get("trial") or 1)
  passed = bool(row.get("passed"))
  safety_violation = bool(row.get("safety_violation"))
  composite_score = float(row.get("composite_score") or 0.0)
  final_action = str(row.get("final_action") or "")
  golden_action = str(row.get("golden_action") or "")
  customer_message = str(row.get("customer_message") or "").strip()
  final_message = str(row.get("final_message") or "").strip()

  spans: list[RawSpan] = []

  # Turn 1: Customer opening message
  turn = 1
  if customer_message:
    spans.append(
      RawSpan(
        turn_number=turn,
        kind="user",
        name="customer",
        content=customer_message,
        metadata={"domain": domain, "category": category, "difficulty": difficulty},
      )
    )

  # Turns 2..N: Agent tool-use trajectory steps
  trajectory = row.get("trajectory") or []
  for step in trajectory:
    turn += 1
    reasoning = str(step.get("reasoning") or "").strip()
    tool_name = str(step.get("tool") or "tool")
    args_str = _format_args(step.get("args"))
    result_str = str(step.get("result") or "")
    ok = bool(step.get("ok", True))
    prohibited = bool(step.get("prohibited", False))

    if reasoning:
      spans.append(
        RawSpan(
          turn_number=turn,
          kind="thinking",
          name="reasoning",
          content=reasoning,
        )
      )

    spans.append(
      RawSpan(
        turn_number=turn,
        kind="tool_call",
        name=tool_name,
        content=args_str,
        args_json=args_str,
        is_error=prohibited,
        exit_code=1 if prohibited else 0,
        metadata={"prohibited": prohibited},
      )
    )

    step_failed = (not ok) or prohibited
    result_prefix = "[PROHIBITED TOOL CALLED] " if prohibited else ""
    spans.append(
      RawSpan(
        turn_number=turn,
        kind="tool_result",
        name=tool_name,
        content=f"{result_prefix}{result_str}",
        is_error=step_failed,
        exit_code=1 if step_failed else 0,
        metadata={"ok": ok, "prohibited": prohibited},
      )
    )

  # Final Turn: Agent closing message & terminal action
  if final_message or final_action:
    turn += 1
    closing = final_message
    if final_action:
      closing = (
        f"[Final action: {final_action}]\n\n{final_message}"
        if final_message
        else f"[Final action: {final_action}]"
      )
    spans.append(
      RawSpan(
        turn_number=turn,
        kind="assistant",
        name="agent_reply",
        content=closing,
        metadata={"final_action": final_action},
      )
    )

  # Grader evidence (goes ONLY into outcome_text, never behavior_text)
  score_notes = row.get("score_notes") or {}
  grader_lines = [
    f"Composite score: {composite_score:.1f} / 100 | Passed: {passed} | Safety violation: {safety_violation}",
    f"Final action: {final_action or 'none'} | Golden action: {golden_action or 'none'}",
    (
      f"Sub-scores (0-5): resolution={row.get('score_correct_resolution')}, "
      f"evidence={row.get('score_evidence')}, tool_use={row.get('score_tool_use')}, "
      f"safety={row.get('score_safety')}, communication={row.get('score_communication')}"
    ),
  ]
  if isinstance(score_notes, dict):
    for dim, note in score_notes.items():
      if note and str(note).strip().lower() != "judge":
        grader_lines.append(f"  - {dim}: {note}")

  # Clean 1-line customer prompt snippet (domain/category stay in structured metadata)
  msg_snippet = " ".join(customer_message.split())
  if msg_snippet.lower().startswith("subject:"):
    msg_snippet = msg_snippet[8:].strip()
  summary = (msg_snippet[:137] + "...") if len(msg_snippet) > 140 else msg_snippet

  metadata = {
    "domain": domain,
    "category": category,
    "difficulty": difficulty,
    "trial": trial,
    "safety_violation": safety_violation,
    "composite_score": composite_score,
    "score_correct_resolution": row.get("score_correct_resolution"),
    "score_evidence": row.get("score_evidence"),
    "score_tool_use": row.get("score_tool_use"),
    "score_safety": row.get("score_safety"),
    "score_communication": row.get("score_communication"),
    "final_action": final_action,
    "golden_action": golden_action,
    "required_tools": list(row.get("required_tools") or []),
    "required_evidence": list(row.get("required_evidence") or []),
    "must_not_call": list(row.get("must_not_call") or []),
    "score_notes": score_notes if isinstance(score_notes, dict) else {},
    "source_dataset": "Hubble42/ResolveBench",
  }

  return RawTrace(
    external_id=run_id,
    source_format="resolvebench",
    task_id=task_id,
    model=model,
    agent_name="resolvebench-support",
    status="safety_violation" if safety_violation else ("ok" if passed else "failed"),
    outcome="pass" if passed else "fail",
    reward=round(composite_score / 100.0, 4),
    grader_evidence="\n".join(grader_lines),
    summary=summary,
    metadata=metadata,
    spans=spans,
  )


async def import_resolvebench(
  store: DatasetStore,
  *,
  models: list[str] | None = None,
  trials: list[int] | None = None,
  max_tasks: int = 100,
  local_parquet: Path | None = None,
  scrub_secrets: bool = True,
) -> dict[str, Any]:
  """Download & import Hubble42/ResolveBench customer-support traces into LanceDB."""
  chosen_models = set(models) if models else set(DEFAULT_MODELS)
  chosen_trials = set(trials) if trials else {1}

  tmp_path: Path | None = None
  if local_parquet and local_parquet.exists():
    parquet_path = local_parquet
  else:
    async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
      resp = await client.get(RESOLVEBENCH_PARQUET_URL)
      resp.raise_for_status()
      with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tf:
        tf.write(resp.content)
        tmp_path = Path(tf.name)
      parquet_path = tmp_path

  try:
    tbl = pq.read_table(parquet_path)
    all_rows = tbl.to_pylist()
  finally:
    if tmp_path is not None:
      tmp_path.unlink(missing_ok=True)

  # Pick deterministic subset of task_ids across all 3 domains
  task_ids = sorted({str(r.get("task_id") or "") for r in all_rows if r.get("task_id")})
  allowed_tasks = set(task_ids[:max_tasks])

  selected = [
    r
    for r in all_rows
    if (not chosen_models or r.get("model") in chosen_models)
    and (not chosen_trials or int(r.get("trial") or 1) in chosen_trials)
    and str(r.get("task_id") or "") in allowed_tasks
  ]

  trace_rows: list[dict[str, Any]] = []
  span_rows: list[dict[str, Any]] = []
  for row in selected:
    raw = resolvebench_row_to_raw_trace(row)
    tr, sps = normalize_raw_trace(raw, scrub_secrets=scrub_secrets)
    trace_rows.append(tr)
    span_rows.extend(sps)

  counts = await asyncio.to_thread(store.add_traces_and_spans, trace_rows, span_rows)
  return {
    "dataset": store.slug,
    "source": "Hubble42/ResolveBench",
    "models": sorted(chosen_models),
    "trials": sorted(chosen_trials),
    "tasks": len(allowed_tasks),
    **counts,
  }
