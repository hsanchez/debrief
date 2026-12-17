"""Fetch real multi-turn tool-calling customer-service trajectories from Sierra's
τ²-bench (`AgentSuite/tau2-bench-trajectories`) and τ-bench (`AgentSuite/tau-bench-trajectories`).

Spans Airline, Retail, and Telecom (dual-control tech support) domains across frontier
models (GPT-5, Claude 4.5 Sonnet, Gemini 2.5 Pro, DeepSeek-R1, Qwen3-235B, etc.) with
100% paired task IDs and verifiable database-state & assertion grading.
"""

import asyncio
import json
import re
from typing import Any

import httpx

from autopsy.importers.common import RawSpan, RawTrace, normalize_raw_trace
from autopsy.store import DatasetStore

HF_REPOS: dict[str, str] = {
  "tau2-bench": "AgentSuite/tau2-bench-trajectories",
  "tau-bench": "AgentSuite/tau-bench-trajectories",
}

MODEL_DISPLAY_NAMES: dict[str, str] = {
  "gpt-5": "GPT-5",
  "gpt-5-nano": "GPT-5 Nano",
  "gpt-4.1": "GPT-4.1",
  "gpt-4.1-mini": "GPT-4.1 Mini",
  "o3-high": "o3 (high)",
  "o4-mini-high": "o4-mini (high)",
  "claude-4.5-sonnet-thinking-off": "Claude 4.5 Sonnet",
  "claude-4.5-sonnet-thinking-on-10k": "Claude 4.5 Sonnet (thinking)",
  "claude-4-opus-thinking-off": "Claude 4 Opus",
  "claude-4-opus-thinking-on-10k": "Claude 4 Opus (thinking)",
  "claude-4-sonnet-thinking-off": "Claude 4 Sonnet",
  "gemini-2.5-pro-thinking-on": "Gemini 2.5 Pro",
  "gemini-2.5-flash-thinking-off": "Gemini 2.5 Flash",
  "gemini-2.5-flash-thinking-on": "Gemini 2.5 Flash (thinking)",
  "DeepSeek-R1-0528": "DeepSeek-R1",
  "DeepSeek-V3-0324": "DeepSeek-V3",
  "DeepSeek-V3.2-Exp-thinking-on": "DeepSeek-V3.2 (thinking)",
  "Qwen3-235B-A22B-Instruct-2507-FP8": "Qwen3-235B Instruct",
  "Qwen3-235B-A22B-Thinking-2507-FP8": "Qwen3-235B Thinking",
  "Kimi-K2-Instruct-0905": "Kimi K2",
}

DEFAULT_MODELS: list[str] = [
  "gpt-5",
  "claude-4.5-sonnet-thinking-off",
  "gemini-2.5-pro-thinking-on",
]

_PERSONA_RE = re.compile(r"\[PERSONA:([^\]]+)\]")
_ISSUE_RE = re.compile(r"^\[([^\]]+)\]")


def _stringify(val: Any, limit: int = 8000) -> str:
  if val is None:
    return ""
  if isinstance(val, str):
    text = val
  else:
    try:
      text = json.dumps(val, ensure_ascii=False, indent=2)
    except (TypeError, ValueError, RecursionError):
      text = str(val)
  if len(text) > limit:
    return text[: limit - 24] + "\n... [truncated]"
  return text


def _canonical_task_id(row: dict[str, Any]) -> tuple[str, str]:
  """Return `(domain, canonical_task_id)` consistent across all AgentSuite model files."""
  domain = str(row.get("task_name") or "unknown").strip().lower()
  meta = row.get("meta") or {}
  raw_tid = meta.get("task_id")
  if raw_tid is None or str(raw_tid).strip() == "":
    raw_tid = meta.get("id")
  tid = str(raw_tid or "unknown").strip()
  if tid.startswith(domain + "_"):
    tid = tid[len(domain) + 1 :]
  return domain, f"{domain}:{tid}"


def _is_tool_error(content: Any) -> bool:
  if isinstance(content, dict):
    if content.get("error") or content.get("is_error") or content.get("status") == "error":
      return True
  if isinstance(content, str):
    low = content[:300].strip().lower()
    if (
      low.startswith("error:")
      or low.startswith("error ")
      or '"error":' in low
      or "not found" in low
      or "invalid " in low
      or "cannot " in low
      or "exception" in low
    ):
      return True
  return False


def taubench_row_to_raw_trace(
  row: dict[str, Any],
  *,
  model_slug: str,
  repo_id: str,
) -> RawTrace:
  """Convert one AgentSuite τ-bench / τ²-bench JSONL row into a canonical RawTrace."""
  domain, task_id = _canonical_task_id(row)
  benchmark = str(row.get("benchmark_name") or "tau2-bench").strip()
  meta = row.get("meta") or {}
  eval_result = row.get("eval_result") or {}
  messages = row.get("messages") or []

  model_display = MODEL_DISPLAY_NAMES.get(model_slug, model_slug)
  raw_sub_id = task_id.split(":", 1)[1] if ":" in task_id else task_id

  persona_m = _PERSONA_RE.search(raw_sub_id)
  persona = persona_m.group(1) if persona_m else "standard"
  issue_m = _ISSUE_RE.search(raw_sub_id)
  issue_category = issue_m.group(1) if issue_m else domain

  # Convert messages into sequential turns
  spans: list[RawSpan] = []
  turn = 0
  tool_id_to_name: dict[str, str] = {}
  first_user_msg = ""

  for msg in messages:
    role = str(msg.get("role") or "").strip().lower()
    content = msg.get("content")
    text = content.strip() if isinstance(content, str) else _stringify(content, limit=10000).strip()
    tool_calls = msg.get("tool_calls") or []
    reasoning = msg.get("reasoning_content") or msg.get("thinking") or ""

    if role == "system":
      if text:
        spans.append(
          RawSpan(
            turn_number=1,
            kind="system",
            name=f"{domain}_policy",
            content=text,
            metadata={"domain": domain},
          )
        )
      continue

    if role == "user":
      turn += 1
      if not first_user_msg and text:
        first_user_msg = text
      spans.append(
        RawSpan(
          turn_number=turn,
          kind="user",
          name="user",
          content=text,
          metadata={"domain": domain},
        )
      )
      continue

    if role == "assistant":
      if not text and not tool_calls and not reasoning:
        continue
      turn += 1
      if isinstance(reasoning, str) and reasoning.strip():
        spans.append(
          RawSpan(
            turn_number=turn,
            kind="thinking",
            name="thinking",
            content=reasoning.strip(),
          )
        )
      if text:
        spans.append(
          RawSpan(
            turn_number=turn,
            kind="assistant",
            name="assistant",
            content=text,
          )
        )
      for tc in tool_calls:
        if not isinstance(tc, dict):
          continue
        tc_id = str(tc.get("id") or "")
        tname = str(tc.get("name") or (tc.get("function") or {}).get("name") or "tool")
        targs = tc.get("arguments")
        if targs is None and isinstance(tc.get("function"), dict):
          targs = tc["function"].get("arguments")
        if tc_id:
          tool_id_to_name[tc_id] = tname
        args_str = _stringify(targs if targs is not None else {}, limit=4000)
        spans.append(
          RawSpan(
            turn_number=turn,
            kind="tool_call",
            name=tname,
            content=args_str,
            args_json=args_str,
            external_span_id=tc_id,
            metadata={"requestor": tc.get("requestor", "assistant")},
          )
        )
      continue

    if role == "tool":
      res_turn = turn if turn > 0 else 1
      tc_id = str(msg.get("tool_call_id") or "")
      tname = str(msg.get("name") or tool_id_to_name.get(tc_id) or "tool")
      is_err = _is_tool_error(content)
      spans.append(
        RawSpan(
          turn_number=res_turn,
          kind="tool_result",
          name=tname,
          content=_stringify(content, limit=6000),
          is_error=is_err,
          exit_code=1 if is_err else 0,
          parent_external_id=tc_id,
        )
      )

  # Outcome & verifiable grading (strictly isolated to outcome_text + grader metadata)
  score_val = eval_result.get("score")
  if score_val is None:
    score_val = 1.0 if meta.get("is_correct") else 0.0
  score = float(score_val)
  db_match = bool(eval_result.get("db_match", score >= 1.0))
  passed = score >= 1.0
  finish_reason = str(meta.get("finish_reason") or "unknown").strip()

  reward_details = meta.get("reward_details") or {}
  breakdown = reward_details.get("reward_breakdown") or {}
  nl_assertions = reward_details.get("nl_assertions") or []
  failed_assertions = [a for a in nl_assertions if isinstance(a, dict) and not a.get("met", True)]

  if passed:
    status = "ok"
  elif finish_reason in ("max_steps", "too_many_errors", "error"):
    status = finish_reason
  elif breakdown.get("ENV_ASSERTION") == 0.0:
    status = "env_assertion_failed"
  elif failed_assertions:
    status = "policy_assertion_failed"
  elif not db_match:
    status = "db_mismatch"
  else:
    status = "failed"

  grader_lines = [
    f"Benchmark: {benchmark} | Domain: {domain} | Score: {score} | DB match: {db_match} | Finish: {finish_reason}",
  ]
  if breakdown:
    grader_lines.append("Reward breakdown: " + ", ".join(f"{k}={v}" for k, v in breakdown.items()))
  task_desc = meta.get("task_description") or {}
  if isinstance(task_desc, dict) and task_desc.get("purpose"):
    grader_lines.append(f"Task purpose: {task_desc['purpose']}")
  for a in nl_assertions:
    if isinstance(a, dict):
      verdict = "MET" if a.get("met") else "FAILED"
      just = str(a.get("justification") or "").strip()
      grader_lines.append(
        f"Assertion [{verdict}]: {a.get('nl_assertion', '')}" + (f" — {just}" if just else "")
      )

  snippet_src = (
    first_user_msg or (task_desc.get("purpose") if isinstance(task_desc, dict) else "") or task_id
  )
  snippet = " ".join(str(snippet_src).split())
  summary = (snippet[:137] + "...") if len(snippet) > 140 else snippet

  duration_ms = int(float(meta.get("duration_seconds") or 0.0) * 1000)
  cost_usd = float(meta.get("agent_cost") or 0.0)

  metadata: dict[str, Any] = {
    # Leak-free behavioral/task metadata (safe for behavior_traces)
    "domain": domain,
    "benchmark": benchmark,
    "persona": persona,
    "issue_category": issue_category,
    "finish_reason": finish_reason,
    "user_simulator": str(row.get("user_model_path") or ""),
    "source_dataset": repo_id,
    # Grader / outcome metadata (filtered out of behavior_traces by _is_grader_metadata_key)
    "eval_score": score,
    "db_match": db_match,
    "is_correct": passed,
    "outcome_status": status,
    "failed_assertion_count": len(failed_assertions),
  }
  for bk, bv in breakdown.items():
    if isinstance(bv, (int, float)):
      metadata[f"reward_{str(bk).lower()}"] = float(bv)

  external_id = f"{benchmark}::{model_slug}::{task_id}"
  return RawTrace(
    external_id=external_id,
    source_format="taubench",
    task_id=task_id,
    model=model_display,
    agent_name=benchmark,
    status=status,
    outcome="pass" if passed else "fail",
    reward=score,
    duration_ms=duration_ms,
    cost_usd=cost_usd,
    grader_evidence="\n".join(grader_lines),
    summary=summary,
    metadata=metadata,
    started_at=str(meta.get("simulation_start_time") or meta.get("run_timestamp") or ""),
    spans=spans,
  )


async def import_taubench(
  store: DatasetStore,
  *,
  models: list[str] | None = None,
  benchmark: str = "tau2-bench",
  domains: list[str] | None = None,
  max_tasks_per_domain: int | None = None,
  scrub_secrets: bool = True,
) -> dict[str, Any]:
  """Download & import paired multi-model trajectories from τ²-bench (or τ-bench) into LanceDB."""
  bench_key = (
    "tau-bench" if benchmark.strip().lower() in ("tau-bench", "tau1", "taubench1") else "tau2-bench"
  )
  repo_id = HF_REPOS[bench_key]
  resolve_base = f"https://huggingface.co/datasets/{repo_id}/resolve/main"
  chosen_models = [m.removesuffix(".jsonl") for m in (models or DEFAULT_MODELS)]
  domain_filter = {d.strip().lower() for d in domains} if domains else None

  async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:

    async def _download_model(mslug: str) -> tuple[str, list[dict[str, Any]]]:
      resp = await client.get(f"{resolve_base}/{mslug}.jsonl")
      resp.raise_for_status()
      rows = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
      return mslug, rows

    downloaded = await asyncio.gather(*(_download_model(m) for m in chosen_models))

  # Index by canonical task_id so tasks pair cleanly across all chosen models
  rows_by_model: dict[str, dict[str, dict[str, Any]]] = {}
  for mslug, rows in downloaded:
    by_tid: dict[str, dict[str, Any]] = {}
    for row in rows:
      dom, tid = _canonical_task_id(row)
      if domain_filter and dom not in domain_filter:
        continue
      by_tid[tid] = row
    rows_by_model[mslug] = by_tid

  shared_tids = (
    sorted(set.intersection(*(set(m.keys()) for m in rows_by_model.values())))
    if rows_by_model
    else []
  )
  if max_tasks_per_domain is not None and max_tasks_per_domain > 0:
    kept: list[str] = []
    per_dom: dict[str, int] = {}
    for tid in shared_tids:
      dom = tid.split(":", 1)[0]
      if per_dom.get(dom, 0) < max_tasks_per_domain:
        kept.append(tid)
        per_dom[dom] = per_dom.get(dom, 0) + 1
    shared_tids = kept

  trace_rows: list[dict[str, Any]] = []
  span_rows: list[dict[str, Any]] = []
  for tid in shared_tids:
    for mslug in chosen_models:
      row = rows_by_model[mslug][tid]
      raw = taubench_row_to_raw_trace(row, model_slug=mslug, repo_id=repo_id)
      tr, sps = normalize_raw_trace(raw, scrub_secrets=scrub_secrets)
      trace_rows.append(tr)
      span_rows.extend(sps)

  counts = await asyncio.to_thread(store.add_traces_and_spans, trace_rows, span_rows)
  return {
    "dataset": store.slug,
    "source": repo_id,
    "benchmark": bench_key,
    "models": chosen_models,
    "shared_tasks": len(shared_tids),
    **counts,
  }
