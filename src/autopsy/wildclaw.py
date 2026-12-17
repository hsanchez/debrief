"""Fetch real multi-turn agent trajectories from Hugging Face `internlm/WildClawBench-Trajectories` (MIT)."""

import asyncio
import json
from typing import Any

import httpx

from autopsy.importers.common import normalize_raw_trace
from autopsy.importers.openclaw import parse_openclaw_jsonl
from autopsy.store import DatasetStore

HF_BASE = "https://huggingface.co/datasets/internlm/WildClawBench-Trajectories/resolve/main"

AVAILABLE_RUNS: list[str] = [
  "openclaw-qwen3.8-27b",
  "openclaw-claude-fable-5",
  "openclaw-gpt-5.6-sol",
  "openclaw-claude-opus-4.8-thinking",
  "openclaw-qwen3.8-max",
  "openclaw-grok-4.5",
  "openclaw-glm-5.2",
  "openclaw-kimi-k3",
  "openclaw-kimi-k2.7-code",
  "openclaw-muse-spark-1.1",
  "openclaw-hy3",
  "openclaw-intern-s2-preview-397b",
]

DEFAULT_RUNS: list[str] = [
  "openclaw-qwen3.8-27b",
  "openclaw-claude-fable-5",
  "openclaw-gpt-5.6-sol",
]


async def import_wildclawbench(
  store: DatasetStore,
  *,
  runs: list[str] | None = None,
  max_tasks_per_run: int = 20,
  concurrency: int = 12,
  scrub_secrets: bool = True,
) -> dict[str, Any]:
  """Download & import real OpenClaw trajectories from internlm/WildClawBench-Trajectories."""
  chosen_runs = runs or DEFAULT_RUNS
  sem = asyncio.Semaphore(concurrency)

  async with httpx.AsyncClient(timeout=45.0, follow_redirects=True) as client:
    # 1. Fetch metadata index JSONL for each requested model run
    index_items: list[dict[str, Any]] = []
    for run_name in chosen_runs:
      url = f"{HF_BASE}/data/{run_name}.jsonl"
      resp = await client.get(url)
      resp.raise_for_status()
      rows = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
      # Keep tasks in deterministic order so all models share the exact same task_ids for Side-by-Side Compare!
      rows.sort(key=lambda r: r.get("task_id", ""))
      index_items.extend(rows[:max_tasks_per_run])

    # 2. Fetch raw trajectory JSONL files concurrently
    async def _fetch_one(
      meta: dict[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
      trace_rel = meta.get("trace")
      if not trace_rel:
        return None
      async with sem:
        r = await client.get(f"{HF_BASE}/{trace_rel}")
        if r.status_code != 200:
          return None
        parsed_lines = []
        for ln in r.text.splitlines():
          ln = ln.strip()
          if not ln:
            continue
          try:
            parsed_lines.append(json.loads(ln))
          except json.JSONDecodeError:
            continue
        raws = parse_openclaw_jsonl(parsed_lines, source_name=trace_rel, run_meta=meta)
        if not raws:
          return None
        return normalize_raw_trace(raws[0], scrub_secrets=scrub_secrets)

    results = await asyncio.gather(*[_fetch_one(m) for m in index_items])

  trace_rows: list[dict[str, Any]] = []
  span_rows: list[dict[str, Any]] = []
  for item in results:
    if item is None:
      continue
    tr, sps = item
    trace_rows.append(tr)
    span_rows.extend(sps)

  counts = await asyncio.to_thread(store.add_traces_and_spans, trace_rows, span_rows)
  return {
    "dataset": store.slug,
    "source": "internlm/WildClawBench-Trajectories",
    "runs": chosen_runs,
    "max_tasks_per_run": max_tasks_per_run,
    **counts,
  }
