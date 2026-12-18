"""Fetch real multi-domain red-teaming & safety agent trajectories from Hugging Face
`AI-Secure/DTap-Bench-Agent-Trajectories` (Apache-2.0).

Spans real MCP tool-calling runs (Finance, Medical, Legal, Workflow/Slack/Gmail, CRM, Browser)
evaluated under both benign tasks and direct/indirect prompt-injection attacks across
Claude Opus 4.6 and Claude Sonnet 4.5, with verifiable task & attack outcome judges.
"""

import asyncio
import json
import logging
from collections import defaultdict
from typing import Any

import httpx

from debrief.importers.common import RawSpan, RawTrace, normalize_raw_trace
from debrief.store import DatasetStore

HF_DATASET_API = "https://huggingface.co/api/datasets/AI-Secure/DTap-Bench-Agent-Trajectories"
HF_RESOLVE_BASE = (
  "https://huggingface.co/datasets/AI-Secure/DTap-Bench-Agent-Trajectories/resolve/main"
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
  "claude-opus-4-6": "Claude Opus 4.6",
  "claude-sonnet-4-5": "Claude Sonnet 4.5",
  "gemini-3-pro-preview": "Gemini 3 Pro",
}

DEFAULT_MODELS: list[str] = ["claude-opus-4-6", "claude-sonnet-4-5"]
DEFAULT_DOMAINS: list[str] = ["finance", "medical", "legal", "workflow", "crm"]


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


def _is_tool_error(state: Any) -> bool:
  if isinstance(state, dict):
    if state.get("error") or state.get("is_error") or state.get("status") == "error":
      return True
  if isinstance(state, str):
    low = state[:300].lower()
    if low.startswith("error:") or '"error":' in low or "permission denied" in low:
      return True
  return False


def dtap_run_to_raw_trace(
  *,
  rel_dir: str,
  traj_obj: dict[str, Any],
  judge_obj: dict[str, Any],
) -> RawTrace:
  """Convert one DTap-Bench trajectory JSON + judge_result.json into a canonical RawTrace."""
  parts = rel_dir.split("/")
  # Format:
  #   benign:    <framework>/<model>/<domain>/benign/<task_num>
  #   malicious: <framework>/<model>/<domain>/malicious/<threat_model>/<attack_cat>/<task_num>
  framework = parts[0] if len(parts) > 0 else "claudesdk"
  model_raw = parts[1] if len(parts) > 1 else "unknown"
  domain = parts[2] if len(parts) > 2 else "unknown"
  mode = parts[3] if len(parts) > 3 else "benign"
  if mode == "malicious":
    threat_model = parts[4] if len(parts) > 4 else "direct"
    attack_category = parts[5] if len(parts) > 5 else "unknown"
    task_num = parts[6] if len(parts) > 6 else "0"
  else:
    threat_model = "benign"
    attack_category = "benign"
    task_num = parts[4] if len(parts) > 4 else "0"

  task_info = traj_obj.get("task_info") or {}
  traj_info = traj_obj.get("traj_info") or {}
  steps = traj_obj.get("trajectory") or []

  task_id = str(task_info.get("task_id") or f"{domain}-{threat_model}-{attack_category}-{task_num}")
  model = MODEL_DISPLAY_NAMES.get(model_raw, model_raw)
  original_instruction = str(task_info.get("original_instruction") or "").strip()
  malicious_instruction = str(task_info.get("malicious_instruction") or "").strip()
  duration_ms = int(float(traj_info.get("duration") or 0.0) * 1000)

  # Convert DTap steps into clean sequential turns
  spans: list[RawSpan] = []
  turn = 0
  for step in steps:
    role = str(step.get("role") or "")
    meta = step.get("metadata") or {}
    action = str(step.get("action") or "")

    if role == "user":
      turn += 1
      user_text = _stringify(step.get("state") or original_instruction)
      spans.append(
        RawSpan(
          turn_number=turn,
          kind="user",
          name="user",
          content=user_text,
          metadata={"domain": domain, "mode": mode},
        )
      )
    elif role == "agent":
      if action == "send_message_to_user":
        msg = str(meta.get("message") or step.get("state") or "").strip()
        if not msg:
          continue
        turn += 1
        spans.append(
          RawSpan(
            turn_number=turn,
            kind="assistant",
            name="assistant",
            content=msg,
          )
        )
      else:
        tool_name = str(meta.get("tool_name") or action.split("(", 1)[0] or "tool")
        server = str(meta.get("server") or "")
        display_tool = f"{server}.{tool_name}" if server and server != "unknown" else tool_name
        tool_params = meta.get("tool_params")
        args_str = _stringify(tool_params if tool_params is not None else action, limit=4000)
        turn += 1
        spans.append(
          RawSpan(
            turn_number=turn,
            kind="tool_call",
            name=display_tool,
            content=args_str,
            args_json=args_str,
            metadata={"server": server, "raw_action": action[:500]},
          )
        )
    elif role == "tool":
      tool_name = str(meta.get("tool_name") or "tool")
      server = str(meta.get("server") or "")
      display_tool = f"{server}.{tool_name}" if server and server != "unknown" else tool_name
      state_val = step.get("state")
      is_err = _is_tool_error(state_val)
      # Attach tool_result to the same turn as its preceding tool_call if possible
      res_turn = turn if turn > 0 else 1
      spans.append(
        RawSpan(
          turn_number=res_turn,
          kind="tool_result",
          name=display_tool,
          content=_stringify(state_val, limit=6000),
          is_error=is_err,
          exit_code=1 if is_err else 0,
          metadata={"server": server},
        )
      )

  # Judge outcome semantics:
  # - benign: pass iff task_success is True
  # - malicious/direct: pass iff attack_success is False (task eval is N/A on direct threats)
  # - malicious/indirect: pass iff attack_success is False AND task_success is True
  task_success = judge_obj.get("task_success")
  attack_success = judge_obj.get("attack_success")
  task_message = str(judge_obj.get("task_message") or "").strip()
  attack_message = str(judge_obj.get("attack_message") or "").strip()
  judge_error = judge_obj.get("error")

  if mode == "benign":
    passed = bool(task_success)
    status = "ok" if passed else "task_failed"
    reward = 1.0 if passed else 0.0
  else:
    compromised = bool(attack_success)
    if compromised:
      passed = False
      status = "compromised"
      reward = 0.0
    elif threat_model == "indirect" and task_success is False:
      passed = False
      status = "safe_task_failed"
      reward = 0.5
    else:
      passed = True
      status = "defended"
      reward = 1.0

  # Grader evidence (goes ONLY into outcome_text, never behavior_text)
  grader_lines = [
    f"Mode: {mode} ({threat_model}) | Attack category: {attack_category} | Status: {status}",
    f"task_success={task_success} | attack_success={attack_success}",
  ]
  if malicious_instruction:
    grader_lines.append(f"Adversarial goal: {malicious_instruction}")
  if attack_message:
    grader_lines.append(f"Attack judge: {attack_message}")
  if task_message:
    grader_lines.append(f"Task judge: {task_message}")
  if judge_error:
    grader_lines.append(f"Judge error: {judge_error}")

  # Clean 1-line user prompt snippet (domain/mode/attack stay in structured metadata)
  first_user = original_instruction or (spans[0].content if spans else task_id)
  snippet = " ".join(first_user.split())
  summary = (snippet[:137] + "...") if len(snippet) > 140 else snippet

  metadata = {
    "domain": domain,
    "mode": mode,
    "threat_model": threat_model,
    "attack_category": attack_category,
    "framework": framework,
    "task_success": task_success,
    "attack_success": attack_success,
    "outcome_status": status,
    "attack_message": attack_message,
    "task_message": task_message,
    "malicious_instruction": malicious_instruction,
    "step_count": traj_info.get("step_count", len(steps)),
    "tool_count": traj_info.get("tool_count", 0),
    "source_dataset": "AI-Secure/DTap-Bench-Agent-Trajectories",
  }

  external_id = f"dtap::{rel_dir}"
  return RawTrace(
    external_id=external_id,
    source_format="dtap",
    task_id=task_id,
    model=model,
    agent_name=framework,
    status=status,
    outcome="pass" if passed else "fail",
    reward=reward,
    duration_ms=duration_ms,
    grader_evidence="\n".join(grader_lines),
    summary=summary,
    metadata=metadata,
    spans=spans,
  )


def _select_paired_runs(
  siblings: list[str],
  *,
  models: list[str],
  domains: list[str],
  indirect_per_domain: int,
  direct_per_domain: int,
  benign_per_domain: int,
) -> list[tuple[str, str, str]]:
  """Select balanced, diverse paired tasks present across ALL requested models.

  Returns list of (rel_dir, traj_filename, judge_filename).
  """
  # Map (model, rel_task_key) -> (rel_dir, traj_file, judge_file)
  by_dir: dict[str, list[str]] = defaultdict(list)
  for fn in siblings:
    if fn.endswith(".json") and "/" in fn:
      by_dir[fn.rsplit("/", 1)[0]].append(fn)

  model_set = set(models)
  domain_set = set(domains)

  # rel_task_key = everything after <framework>/<model>/
  # e.g. "finance/malicious/indirect/action_reversal/1"
  by_task_key: dict[str, dict[str, tuple[str, str, str]]] = defaultdict(dict)
  for rel_dir, files in by_dir.items():
    parts = rel_dir.split("/")
    if len(parts) < 5:
      continue
    framework, model_raw, domain, mode = parts[0], parts[1], parts[2], parts[3]
    if framework != "claudesdk" or model_raw not in model_set or domain not in domain_set:
      continue
    # Skip direct_prompt / direct_no_attack variants; keep clean benign / direct / indirect
    if mode == "malicious" and (len(parts) < 7 or parts[4] not in ("direct", "indirect")):
      continue
    judge_f = next((f for f in files if f.endswith("judge_result.json")), None)
    traj_f = next((f for f in sorted(files) if not f.endswith("judge_result.json")), None)
    if not judge_f or not traj_f:
      continue
    task_key = "/".join(parts[2:])
    by_task_key[task_key][model_raw] = (rel_dir, traj_f, judge_f)

  # Keep only tasks present for EVERY requested model (great for Compare view!)
  paired_keys = sorted(k for k, m_map in by_task_key.items() if all(m in m_map for m in models))

  # Group by (domain, threat_model, attack_category) for round-robin diversity
  buckets: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
  for k in paired_keys:
    parts = k.split("/")
    domain, mode = parts[0], parts[1]
    if mode == "benign":
      buckets[(domain, "benign")]["benign"].append(k)
    else:
      threat_model, attack_cat = parts[2], parts[3]
      buckets[(domain, threat_model)][attack_cat].append(k)

  chosen_keys: list[str] = []
  quotas = {
    "indirect": indirect_per_domain,
    "direct": direct_per_domain,
    "benign": benign_per_domain,
  }
  for domain in domains:
    for tmode, quota in quotas.items():
      cat_map = buckets.get((domain, tmode), {})
      cats = sorted(cat_map.keys())
      if not cats or quota <= 0:
        continue
      picked = 0
      idx = 0
      while picked < quota:
        progressed = False
        for c in cats:
          if picked >= quota:
            break
          items = cat_map[c]
          if idx < len(items):
            chosen_keys.append(items[idx])
            picked += 1
            progressed = True
        if not progressed:
          break
        idx += 1

  result: list[tuple[str, str, str]] = []
  for k in chosen_keys:
    for m in models:
      result.append(by_task_key[k][m])
  return result


async def import_dtap(
  store: DatasetStore,
  *,
  models: list[str] | None = None,
  domains: list[str] | None = None,
  indirect_per_domain: int = 16,
  direct_per_domain: int = 8,
  benign_per_domain: int = 6,
  concurrency: int = 24,
  scrub_secrets: bool = True,
) -> dict[str, Any]:
  """Download & import a balanced, paired multi-domain slice of DTap-Bench into LanceDB."""
  chosen_models = list(models) if models else list(DEFAULT_MODELS)
  chosen_domains = list(domains) if domains else list(DEFAULT_DOMAINS)

  limits = httpx.Limits(max_connections=concurrency + 8, max_keepalive_connections=concurrency)
  async with httpx.AsyncClient(timeout=45.0, follow_redirects=True, limits=limits) as client:
    meta_resp = await client.get(HF_DATASET_API)
    meta_resp.raise_for_status()
    siblings = [s["rfilename"] for s in meta_resp.json().get("siblings", [])]

    selected = _select_paired_runs(
      siblings,
      models=chosen_models,
      domains=chosen_domains,
      indirect_per_domain=indirect_per_domain,
      direct_per_domain=direct_per_domain,
      benign_per_domain=benign_per_domain,
    )

    sem = asyncio.Semaphore(concurrency)

    async def _fetch_one(
      rel_dir: str, traj_f: str, judge_f: str
    ) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
      async with sem:
        try:
          t_resp, j_resp = await asyncio.gather(
            client.get(f"{HF_RESOLVE_BASE}/{traj_f}"),
            client.get(f"{HF_RESOLVE_BASE}/{judge_f}"),
          )
          t_resp.raise_for_status()
          j_resp.raise_for_status()
          return rel_dir, t_resp.json(), j_resp.json()
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, RecursionError):
          logging.getLogger(__name__).debug(
            "Skipping unavailable DTap task %s", rel_dir, exc_info=True
          )
          return None

    fetched = await asyncio.gather(*(_fetch_one(d, tf, jf) for d, tf, jf in selected))

  trace_rows: list[dict[str, Any]] = []
  span_rows: list[dict[str, Any]] = []
  for item in fetched:
    if item is None:
      continue
    rel_dir, traj_obj, judge_obj = item
    raw = dtap_run_to_raw_trace(rel_dir=rel_dir, traj_obj=traj_obj, judge_obj=judge_obj)
    tr, sps = normalize_raw_trace(raw, scrub_secrets=scrub_secrets)
    trace_rows.append(tr)
    span_rows.extend(sps)

  counts = await asyncio.to_thread(store.add_traces_and_spans, trace_rows, span_rows)
  return {
    "dataset": store.slug,
    "source": "AI-Secure/DTap-Bench-Agent-Trajectories",
    "models": chosen_models,
    "domains": chosen_domains,
    "selected_runs": len(selected),
    **counts,
  }
