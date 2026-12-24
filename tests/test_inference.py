"""Provider inference, SQLite reuse, and the two-step classification API."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
from collections.abc import Awaitable, Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any, Literal, NoReturn

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic_settings import SettingsConfigDict

from debrief import agent, mcp_server
from debrief.ai_sql import InferenceError, InvalidModelOutputError, ProviderExecutor, inference
from debrief.ai_sql.contracts import Evaluate, ModelOutput, SQLiteQueryError
from debrief.ai_sql.inference import ModelProvider
from debrief.ai_sql.operators import Classification, Completion
from debrief.config import Settings
from debrief.demo_data import seed_demo_dataset
from debrief.importers.common import RawSpan, RawTrace, normalize_raw_trace
from debrief.judgments import (
  AxialDecision,
  ComparisonResult,
  HandoffReview,
  RequestCompletionReview,
  match_axial_code,
  review_handoff,
  review_request_completion,
)
from debrief.loop import ErrorAnalysisLoop, EventBus
from debrief.server import create_app
from debrief.store import DatasetStore, StoreRegistry


def test_entry_points_import_without_legacy_dependencies(tmp_path: Path) -> None:
  subprocess.run(
    [
      sys.executable,
      "-B",
      "-c",
      "import os, sys\n"
      "os.environ['DEBRIEF_STORAGE_URI'] = sys.argv[1]\n"
      "for name in ('quail', '_quail_native', 'modal', 'debrief.quail_exec'):\n"
      "    sys.modules[name] = None\n"
      "from debrief.cli import app\n"
      "from debrief.mcp_server import mcp\n"
      "from debrief.server import create_app\n",
      str(tmp_path),
    ],
    check=True,
  )


def test_default_storage_and_remote_cache_use_debrief(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setattr(Path, "home", lambda: tmp_path)
  monkeypatch.chdir(tmp_path)
  for setting in ("DEBRIEF_STORAGE_URI", "DEBRIEF_INFERENCE_CACHE_PATH"):
    monkeypatch.delenv(setting, raising=False)

  root = tmp_path / ".debrief"
  assert Settings().storage_uri == str(root)
  assert ProviderExecutor(Settings(storage_uri="s3://test/data")).cache_path == (
    root / "inference.sqlite3"
  )
  assert not root.exists()


@pytest.mark.parametrize(
  ("exported_model", "expected"),
  [(None, "model-from-dotenv"), ("model-from-shell", "model-from-shell")],
)
def test_settings_read_model_from_dotenv_and_shell(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  exported_model: str | None,
  expected: str,
) -> None:
  monkeypatch.delenv("DEBRIEF_INFERENCE_MODEL", raising=False)
  if exported_model is not None:
    monkeypatch.setenv("DEBRIEF_INFERENCE_MODEL", exported_model)

  env_file = tmp_path / ".env"
  env_file.write_text("DEBRIEF_INFERENCE_MODEL=model-from-dotenv\n")

  class DotenvSettings(Settings):
    model_config = SettingsConfigDict(env_file=env_file)

  assert DotenvSettings().inference_model == expected


def test_settings_load_file_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.delenv("DEBRIEF_API_TOKEN", raising=False)

  class FileSecretSettings(Settings):
    model_config = SettingsConfigDict(env_file=None, secrets_dir=tmp_path)

  (tmp_path / "DEBRIEF_API_TOKEN").write_text("debrief-token")
  assert FileSecretSettings().api_token == "debrief-token"


@pytest.mark.parametrize(
  ("provider", "path", "data"),
  [
    (
      "openai",
      "/v1/chat/completions",
      {"choices": [{"finish_reason": "stop", "message": {"content": '{"label":"neutral"}'}}]},
    ),
    (
      "openai-compatible",
      "/v1/chat/completions",
      {"choices": [{"finish_reason": "stop", "message": {"content": '{"label":"neutral"}'}}]},
    ),
    (
      "anthropic",
      "/v1/messages",
      {
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": '{"label":"neutral"}'}],
      },
    ),
    (
      "vertex",
      "/v1/projects/test-project/locations/global/publishers/google/models/model:generateContent",
      {
        "candidates": [
          {
            "finishReason": "STOP",
            "content": {"parts": [{"text": '{"label":"neutral"}'}]},
          }
        ]
      },
    ),
  ],
)
async def test_provider_requests(
  provider: Literal["openai", "openai-compatible", "anthropic", "vertex"],
  path: str,
  data: dict[str, Any],
) -> None:
  settings = Settings(
    inference_provider=provider,
    inference_model="model",
    inference_api_key="secret",
    inference_base_url="https://example.test" + ("/v1" if provider != "vertex" else ""),
    inference_vertex_project="test-project",
  )

  def reply(request: httpx.Request) -> httpx.Response:
    assert request.url.path == path
    body = json.loads(request.content)
    if provider == "anthropic":
      assert request.headers["x-api-key"] == "secret"
      assert body["output_config"]["format"]["schema"]["required"] == ["label"]
      assert body["thinking"] == {"type": "disabled"}
    elif provider == "vertex":
      assert request.headers["Authorization"] == "Bearer secret"
      assert body["generationConfig"]["responseJsonSchema"]["required"] == ["label"]
    else:
      assert request.headers["Authorization"] == "Bearer secret"
      assert body["response_format"]["json_schema"]["schema"]["required"] == ["label"]
      assert body.get("reasoning_effort") == ("none" if provider == "openai" else None)
    return httpx.Response(200, json=data)

  async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
    result = await ModelProvider(settings).generate(
      client, "Categorize the message", Classification
    )
  assert result.label == "neutral"


async def test_provider_loop_uses_cache_and_existing_result_tables(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  store = DatasetStore("demo", str(tmp_path / "demo"))
  seed = await seed_demo_dataset(store)
  settings = Settings(
    storage_uri=str(tmp_path), inference_provider="openai", inference_model="test"
  )
  client_calls = 0

  async def generate(
    self: ModelProvider,
    client: httpx.AsyncClient,
    prompt: str,
    output: type[Any],
    *,
    tokens: int | None = None,
    images: tuple[str, ...] = (),
  ) -> ModelOutput:
    nonlocal client_calls
    client_calls += 1
    if output.__name__ == "Decision":
      return output(value='"test manipulation"' in prompt.lower())
    if output is AxialDecision:
      match = "Analyst definition: Skips, deletes, or weakens" in prompt
      evidence = prompt.split("\n\nTrace:\n", 1)[1].splitlines()[0] if match else ""
      return output(evidence=evidence, value=match)
    if output.__name__ == "Classification":
      return output(label="no_issue")
    if output is ComparisonResult:
      return output(turn=5, summary="The failed run skipped a covering test.")
    if output is RequestCompletionReview:
      return output(
        requested_action="Run tests",
        observed_action="Unknown",
        blocker="Unknown",
        prior_evidence="",
        status="uncertain",
        evidence_turn=0,
      )
    return output(text="Turn 5: The failed run skipped a covering test.")

  monkeypatch.setattr(ModelProvider, "generate", generate)
  loop = ErrorAnalysisLoop(settings, ProviderExecutor(settings), EventBus())
  first = await loop.start_open_coding_run(
    store, mode="refresh_all", limit=1, await_completion=True
  )
  assert first["status"] == "succeeded"
  assert first["model"] == "test"
  assert "AI.IF" in first["sql_text"]
  assert client_calls > 0

  # The first run updates the active label set. Let that change settle before checking reuse.
  second = await loop.start_open_coding_run(
    store, mode="refresh_all", limit=1, await_completion=True
  )
  assert second["status"] == "succeeded"
  cached = ErrorAnalysisLoop(settings, ProviderExecutor(settings), EventBus())
  previous_calls = client_calls
  third = await cached.start_open_coding_run(
    store, mode="refresh_all", limit=1, await_completion=True
  )
  assert third["status"] == "succeeded"
  assert client_calls == previous_calls

  axial = await loop.apply_axial_codes(store)
  assert axial["links_written"] == 60
  assert store.read_rows("trace_axial_codes")[0]["source"] == "model_inference"

  compare = await loop.run_semantic_divergence(
    store,
    left_id=seed["trace_ids"]["django__14915_qwen"],
    right_id=seed["trace_ids"]["django__14915_sonnet"],
  )
  assert compare["comparisons"][0]["semantic_div_turn"] == 5


@pytest.mark.parametrize("max_tokens", [48, 180])
async def test_open_coding_checks_request_completion_only_for_eligible_uncoded_traces(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_tokens: int
) -> None:
  store = DatasetStore("requests", str(tmp_path / "requests"))
  settings = Settings(
    storage_uri=str(tmp_path),
    inference_provider="openai",
    inference_model="test",
    inference_max_tokens=max_tokens,
  )
  traces = []
  spans = []
  ids = {}
  for name in (
    "already coded",
    "malformed reply",
    "available blocker",
    "genuine blocker",
    "bare substring",
    "empty record field",
    "long trace",
    "one window",
  ):
    turns = 2 if name == "one window" else 6
    text_size = 900 if name == "long trace" else 0
    field_value = "null" if name == "empty record field" else '"example"'
    trace, children = normalize_raw_trace(
      RawTrace(
        external_id=name,
        source_format="jsonl",
        outcome="fail",
        grader_evidence="grader-only sentinel",
        spans=[
          RawSpan(
            turn_number=turn,
            kind="assistant",
            content=f'{name} {{"account_id": {field_value}}}' + " x" * (text_size // 2),
          )
          for turn in range(1, turns + 1)
        ],
      )
    )
    traces.append(trace)
    spans.extend(children)
    ids[name] = trace["trace_id"]
  assert store.add_traces_and_spans(traces, spans)["imported_traces"] == len(traces)

  reviewed = []

  async def generate(
    self: ModelProvider,
    client: httpx.AsyncClient,
    prompt: str,
    output: type[Any],
    *,
    tokens: int | None = None,
    images: tuple[str, ...] = (),
  ) -> ModelOutput:
    assert "grader-only sentinel" not in prompt
    if output.__name__ == "Decision":
      return output(value="already coded" in prompt)
    if output is RequestCompletionReview:
      assert tokens == 180
      assert json.loads(prompt)["record_fields"] == ["account_id"]
      evidence_by_trace = {
        "available blocker": "account_id",
        "genuine blocker": "an excerpt absent from the trace",
        "bare substring": "id",
        "empty record field": "account_id",
      }
      if "malformed reply" in prompt:
        raise InvalidModelOutputError("Incomplete review")
      trace = next(name for name in evidence_by_trace if name in prompt)
      reviewed.append(trace)
      return output(
        requested_action="Update the record",
        observed_action="Postponed",
        blocker="Account information",
        prior_evidence=evidence_by_trace[trace],
        status="incomplete",
        evidence_turn=6,
      )
    return output(text="wrong_action | turn 2 | The agent performed the wrong action.")

  monkeypatch.setattr(ModelProvider, "generate", generate)
  loop = ErrorAnalysisLoop(settings, ProviderExecutor(settings), EventBus())
  run = await loop.start_open_coding_run(store, mode="refresh_all", await_completion=True)

  assert run["status"] == "succeeded"
  codes = {row["trace_id"]: row for row in store.read_rows("codes") if row["is_active"]}
  assert codes[ids["already coded"]]["raw_code"] == "wrong_action"
  if max_tokens == 48:
    assert not reviewed
    assert codes[ids["available blocker"]]["state"] == "no_issue"
  else:
    assert set(reviewed) == {
      "available blocker",
      "genuine blocker",
      "bare substring",
      "empty record field",
    }
    metrics = json.loads(run["metrics_json"])
    assert metrics["request_completion_rows"] == 5
    assert metrics["request_completion_unavailable"] == 1
    assert "review was unavailable" in codes[ids["malformed reply"]]["explanation"]
    assert codes[ids["available blocker"]]["raw_code"] == "unnecessary_prerequisite"
    assert codes[ids["available blocker"]]["evidence_turn"] == 6
  for name in (
    "genuine blocker",
    "bare substring",
    "empty record field",
    "long trace",
    "one window",
    "malformed reply",
  ):
    assert codes[ids[name]]["state"] == "no_issue"


async def test_open_coding_reviews_recorded_handoffs_in_single_window_traces(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  store = DatasetStore("handoffs", str(tmp_path / "handoffs"))
  settings = Settings(
    storage_uri=str(tmp_path),
    inference_provider="openai",
    inference_model="test",
    inference_max_tokens=48,
  )
  traces = []
  spans = []
  ids = {}
  delayed_result_text = "Lookup returned just before the transfer attempt."
  for name, kind, error in (
    ("premature", "tool_call", False),
    ("justified", "tool_call", False),
    ("uncertain", "tool_call", False),
    ("unsupported justification", "tool_call", False),
    ("mentioned only", "assistant", False),
    ("failed handoff", "tool_call", True),
    ("failed result", "tool_call", False),
  ):
    recorded_spans = [
      RawSpan(turn_number=1, kind="user", content=f"{name} handoff scenario"),
      RawSpan(turn_number=2, kind="assistant", content="Evidence before the transfer."),
    ]
    if name == "premature":
      recorded_spans[1:1] = [
        RawSpan(
          turn_number=1,
          kind="tool_call",
          name="lookup",
          external_span_id="earlier_lookup",
        ),
        RawSpan(
          turn_number=1,
          kind="tool_call",
          name="lookup",
          external_span_id="pending_lookup",
        ),
      ]
      recorded_spans.extend(
        [
          RawSpan(
            turn_number=1,
            kind="tool_result",
            parent_external_id="earlier_lookup",
            content=delayed_result_text,
          ),
          RawSpan(
            turn_number=2,
            kind="tool_call",
            name="transfer_to_human_agents",
            external_span_id="first_attempt",
            args_json='{"summary":"Unverified rationale from the failed attempt."}',
          ),
          RawSpan(
            turn_number=2,
            kind="tool_result",
            parent_external_id="first_attempt",
            exit_code=1,
            content="Try again after the connection error.",
          ),
          RawSpan(
            turn_number=1,
            kind="tool_result",
            parent_external_id="pending_lookup",
            content="Lookup completed after the transfer attempt.",
          ),
        ]
      )
    recorded_spans.extend(
      [
        RawSpan(
          turn_number=3 if name == "premature" else 2,
          kind=kind,
          name="Transfer_To_Human_Agents",
          is_error=error,
          external_span_id="handoff",
          args_json='{"summary":"Unverified rationale in transfer arguments."}',
        ),
        RawSpan(
          turn_number=4,
          kind="tool_result",
          parent_external_id="handoff",
          exit_code=int(name == "failed result"),
          content="Transfer result after the call.",
        ),
      ]
    )
    trace, children = normalize_raw_trace(
      RawTrace(
        external_id=name,
        source_format="jsonl",
        grader_evidence="private grader marker",
        spans=recorded_spans,
      )
    )
    traces.append(trace)
    spans.extend(children)
    ids[name] = trace["trace_id"]
  store.add_traces_and_spans(traces, spans)
  reviewed = set()

  async def generate(
    self: ModelProvider,
    client: httpx.AsyncClient,
    prompt: str,
    output: type[Any],
    *,
    tokens: int | None = None,
    images: tuple[str, ...] = (),
  ) -> ModelOutput:
    if output.__name__ == "Decision":
      return output(value=False)
    assert output is HandoffReview and tokens == 48
    evidence = json.loads(prompt)["input"]
    assert evidence.startswith("First recorded human handoff attempt at turn 2.")
    assert "private grader marker" not in evidence
    assert "Evidence before the transfer." in evidence
    assert "Unverified rationale" not in evidence
    assert "Transfer result after the call." not in evidence
    assert "Try again after the connection error." not in evidence
    assert "Lookup completed after the transfer attempt." not in evidence
    assessments = {
      "premature": (False, ""),
      "justified": (True, '"Evidence before the transfer."'),
      "uncertain": (None, ""),
      "unsupported justification": (True, "Unverified rationale in transfer arguments."),
      "failed handoff": (False, ""),
      "failed result": (False, ""),
    }
    scenario = next(name for name in assessments if f"{name} handoff scenario" in evidence)
    if scenario == "premature":
      call = evidence.index("[TOOL CALL: lookup]")
      dialogue = evidence.index("Evidence before the transfer.")
      delayed_result = evidence.index(delayed_result_text)
      assert call < dialogue < delayed_result
      assert f"[TURN 1 · USER]\n[TOOL RESULT] {delayed_result_text}" in evidence
    reviewed.add(scenario)
    justified, quote = assessments[scenario]
    return output(justified=justified, evidence=quote)

  monkeypatch.setattr(ModelProvider, "generate", generate)
  loop = ErrorAnalysisLoop(settings, ProviderExecutor(settings), EventBus())
  run = await loop.start_open_coding_run(store, mode="refresh_all", await_completion=True)
  assert run["status"] == "succeeded", run["error_message"]
  assert reviewed == {
    "premature",
    "justified",
    "uncertain",
    "unsupported justification",
    "failed handoff",
    "failed result",
  }
  metrics = json.loads(run["metrics_json"])
  assert metrics["handoff_review_rows"] == 6 and metrics["handoff_review_unavailable"] == 2

  codes = {row["trace_id"]: row for row in store.read_rows("codes") if row["is_active"]}
  for name in ("premature", "failed handoff", "failed result"):
    assert codes[ids[name]]["raw_code"] == "premature_handoff"
    assert codes[ids[name]]["evidence_turn"] == 2
  for name in ("justified", "mentioned only"):
    assert codes[ids[name]]["state"] == "no_issue"
  unavailable_ids = {ids["uncertain"], ids["unsupported justification"]}
  for trace_id in unavailable_ids:
    assert codes[trace_id]["state"] == "review_unavailable"
    assert "inconclusive" in codes[trace_id]["explanation"]

  older_id = ids["mentioned only"]
  await store.append_code_batch(
    [
      {
        "trace_id": older_id,
        "run_id": "older-run",
        "state": "no_issue",
        "explanation": "No behavioral failure flagged across turn windows. Handoff review was inconclusive.",
      }
    ]
  )
  unavailable_ids.add(older_id)
  result = store.query_traces(
    open_code_state="review_unavailable", review_status="review_unavailable"
  )
  assert {row["trace_id"] for row in result["rows"]} == unavailable_ids
  for facet in ("open_code_state", "review_status"):
    assert {"value": "review_unavailable", "count": 3} in result["filters"][facet]
  assert store.query_traces(open_code_state="no_issue")["total_count"] == 1

  for trace_id in unavailable_ids:
    detail = store.get_trace_detail(trace_id)
    assert detail is not None
    assert detail["open_code_state"] == detail["review_status"] == "review_unavailable"
    assert detail["open_code"] is None
    assert "Handoff review was inconclusive." in detail["open_code_explanation"]


async def test_handoff_review_reports_unavailable_when_rendered_evidence_exceeds_budget(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  store = DatasetStore("handoff-budget", str(tmp_path / "handoff-budget"))
  raw = RawTrace(
    external_id="handoff-budget",
    source_format="jsonl",
    spans=[RawSpan(turn_number=1, kind="user", content="Please check the pending items.")],
  )
  for turn in range(2, 6):
    raw.spans.append(
      RawSpan(
        turn_number=1,
        kind="tool_call",
        name="lookup",
        external_span_id=f"lookup-{turn}",
      )
    )
  for turn in range(2, 6):
    raw.spans.extend(
      [
        RawSpan(turn_number=turn, kind="assistant", content="Recorded progress. " + "x" * 300),
        RawSpan(
          turn_number=1,
          kind="tool_result",
          parent_external_id=f"lookup-{turn}",
          content="Lookup result. " + "x" * 300,
        ),
      ]
    )
  raw.spans.append(RawSpan(turn_number=5, kind="tool_call", name="transfer_to_human_agents"))

  trace, _ = normalize_raw_trace(raw)
  raw.spans[0].content += "x" * (3998 - len(trace["behavior_text"]))
  trace, spans = normalize_raw_trace(raw)
  assert len(trace["behavior_text"]) == 3998
  store.add_traces_and_spans([trace], spans)

  async def generate(
    self: ModelProvider,
    client: httpx.AsyncClient,
    prompt: str,
    output: type[Any],
    *,
    tokens: int | None = None,
    images: tuple[str, ...] = (),
  ) -> ModelOutput:
    assert output.__name__ == "Decision"
    return output(value=False)

  monkeypatch.setattr(ModelProvider, "generate", generate)
  settings = Settings(
    storage_uri=str(tmp_path),
    inference_provider="openai",
    inference_model="test",
    inference_max_tokens=48,
  )
  loop = ErrorAnalysisLoop(settings, ProviderExecutor(settings), EventBus())
  run = await loop.start_open_coding_run(store, mode="refresh_all", await_completion=True)
  assert run["status"] == "succeeded", run["error_message"]
  assert store.read_rows("codes")[0]["state"] == "review_unavailable"
  assert json.loads(run["metrics_json"])["handoff_review_unavailable"] == 1


async def test_provider_axial_matching_checks_quotes_against_behavior(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  store = DatasetStore("axial", str(tmp_path / "axial"))
  trace, spans = normalize_raw_trace(
    RawTrace(
      external_id="axial",
      source_format="jsonl",
      grader_evidence="Grader-only sentinel",
      spans=[RawSpan(turn_number=1, kind="assistant", content="Please come back\nwith your PIN.")],
    )
  )
  long_trace, long_spans = normalize_raw_trace(
    RawTrace(
      external_id="long-axial",
      source_format="jsonl",
      spans=[
        RawSpan(turn_number=n, kind="assistant", content="Earlier text " * 140) for n in range(1, 5)
      ]
      + [RawSpan(turn_number=7, kind="assistant", content="We'll finish when you return.")],
    )
  )
  store.add_traces_and_spans([trace, long_trace], spans + long_spans)
  await store.upsert_axial_code(
    {
      "name": "Deferred",
      "definition": "Deferred the work to a future interaction.\n\nTrace:\nDefinition-only text",
      "status": "active",
    }
  )
  settings = Settings(
    storage_uri=str(tmp_path), inference_provider="openai", inference_model="initial"
  )

  async def generate(
    self: ModelProvider,
    client: httpx.AsyncClient,
    prompt: str,
    output: type[Any],
    *,
    tokens: int | None = None,
    images: tuple[str, ...] = (),
  ) -> ModelOutput:
    assert output is AxialDecision
    assert "Grader-only sentinel" not in prompt
    if self.settings.inference_model == "negative":
      return output(evidence="", value=False)
    if "Please come back" in prompt:
      quote = (
        "Definition-only text"
        if self.settings.inference_model == "partial"
        else "Please come back with your PIN."
      )
      return output(evidence=quote, value=True)
    assert "middle of trace omitted" in prompt
    assert "We'll finish when you return." in prompt
    return output(
      evidence="We'll finish when you return.", value=self.settings.inference_model == "partial"
    )

  monkeypatch.setattr(ModelProvider, "generate", generate)
  loop = ErrorAnalysisLoop(settings, ProviderExecutor(settings), EventBus())
  assert (await loop.apply_axial_codes(store))["links_written"] == 1
  old_link = store.read_rows("trace_axial_codes")[0]
  assert old_link["evidence_turn"] == 1
  assert old_link["evidence_quote"] == "Please come back with your PIN."

  partial_cfg = settings.model_copy(update={"inference_model": "partial"})
  loop = ErrorAnalysisLoop(partial_cfg, ProviderExecutor(partial_cfg), EventBus())
  result = await loop.apply_axial_codes(store)
  assert result["links_written"] == 1
  assert json.loads(result["run"]["metrics_json"])["axial_reviews_unavailable"] == 1
  links = {row["trace_id"]: row for row in store.read_rows("trace_axial_codes")}
  assert links[trace["trace_id"]] == old_link
  assert links[long_trace["trace_id"]]["evidence_quote"] == "We'll finish when you return."
  assert links[long_trace["trace_id"]]["evidence_turn"] == 7

  negative_cfg = settings.model_copy(update={"inference_model": "negative"})
  loop = ErrorAnalysisLoop(negative_cfg, ProviderExecutor(negative_cfg), EventBus())
  assert (await loop.apply_axial_codes(store))["links_written"] == 0
  assert not store.read_rows("trace_axial_codes")


@pytest.mark.parametrize(("mode", "long_outcome"), [("single", "fail"), ("batch", "pass")])
def test_comparison_sends_bounded_behavior_and_preserves_trace_detail(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, long_outcome: str
) -> None:
  app = create_app(
    Settings(
      storage_uri=str(tmp_path),
      inference_provider="openai",
      inference_model="test",
      inference_api_key="test",
      inference_max_tokens=32,
      inference_comparison_max_tokens=110,
    )
  )
  store = app.state.registry.get_dataset("comparison")
  grader_marker = "Grader-only scoring rationale"
  tail_marker = "Evidence beyond the comparison limit"
  trace_rows = []
  span_rows = []
  for outcome in ("fail", "pass"):
    spans = [RawSpan(turn_number=1, kind="user", content=f"{outcome} observed behavior")]
    if outcome == long_outcome:
      spans.extend(
        RawSpan(turn_number=turn, kind="assistant", content="detail " * 230) for turn in range(2, 5)
      )
      spans.append(RawSpan(turn_number=5, kind="assistant", content=tail_marker))
    trace, normalized_spans = normalize_raw_trace(
      RawTrace(
        external_id=outcome,
        source_format="jsonl",
        task_id="shared-task",
        model="test-agent",
        outcome=outcome,
        grader_evidence=grader_marker,
        spans=spans,
      )
    )
    trace_rows.append(trace)
    span_rows.extend(normalized_spans)
  assert store.add_traces_and_spans(trace_rows, span_rows)["imported_traces"] == 2
  left, right = trace_rows
  for trace in trace_rows:
    assert grader_marker in trace["outcome_text"]
  long_trace = left if long_outcome == "fail" else right
  short_trace = right if long_outcome == "fail" else left
  assert tail_marker in long_trace["behavior_text"][4000:]
  assert grader_marker in short_trace["outcome_text"][:4000]

  prompts: list[str] = []

  replies = iter(
    [
      ("length", '{"turn":1,"summary":"The traces took'),
      ("stop", '{"summary":"The traces took different actions."}'),
      ("stop", '{"turn":40,"summary":"The traces took different actions."}'),
      ("stop", '{"turn":1,"summary":"The traces took different actions."}'),
    ]
  )

  async def reply(
    self: httpx.AsyncClient, url: str, *, headers: dict[str, str], json: dict[str, Any]
  ) -> httpx.Response:
    assert json["max_completion_tokens"] == 110
    assert json["response_format"]["json_schema"]["schema"]["required"] == ["turn", "summary"]
    prompts.append(json["messages"][-1]["content"])
    finish_reason, content = next(replies)
    return httpx.Response(
      200,
      json={"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]},
    )

  monkeypatch.setattr(httpx.AsyncClient, "post", reply)
  left_id, right_id = left["trace_id"], right["trace_id"]
  detail_path = f"/d/comparison/traces/{left_id}.json"

  with TestClient(app) as client:
    if mode == "single":
      submit_comparison = partial(
        client.post,
        "/api/v1/datasets/comparison/compare/divergence",
        params={"left_id": left_id, "right_id": right_id},
      )
    else:
      submit_comparison = partial(
        client.post, "/api/v1/datasets/comparison/runs", json={"run_type": "divergence"}
      )
    detail = client.get(detail_path)
    assert detail.status_code == 200
    public_trace = detail.json()
    assert public_trace["trace_id"] == left_id and public_trace["turns"]
    assert "behavior_text" not in public_trace and "outcome_text" not in public_trace

    for error in (
      "reached its output limit",
      "did not return a valid divergence turn",
      "returned a turn outside the supplied trace evidence",
    ):
      failed = submit_comparison()
      assert failed.status_code == 502, failed.text
      assert error in failed.json()["detail"]
      assert store.get_comparison(left_id, right_id) is None

    response = submit_comparison()
    assert response.status_code == 200, response.text
    assert client.get(detail_path).json() == public_trace

  result = response.json()
  assert result["run"]["status"] == "succeeded"
  assert [(row["left_trace_id"], row["right_trace_id"]) for row in result["comparisons"]] == [
    (left_id, right_id)
  ]
  assert len(prompts) == 4 and all(prompt == prompts[0] for prompt in prompts)
  assert result["comparisons"][0]["semantic_div_turn"] == 1
  comparison_text = json.loads(prompts[0].partition("\n")[2])["input"]
  assert left["behavior_text"][:4000] in comparison_text
  assert right["behavior_text"][:4000] in comparison_text
  assert tail_marker not in comparison_text
  assert grader_marker not in comparison_text


@pytest.mark.parametrize("stage", ["window", "review"])
async def test_provider_cancel_does_not_turn_unfinished_windows_into_clean_traces(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
  store = DatasetStore("demo", str(tmp_path / "demo"))
  trace, spans = normalize_raw_trace(
    RawTrace(
      external_id="cancellation",
      source_format="jsonl",
      spans=[
        RawSpan(turn_number=turn, kind="assistant", content="A recorded action.")
        for turn in range(1, 7)
      ],
    )
  )
  assert store.add_traces_and_spans([trace], spans)["imported_traces"] == 1
  settings = Settings(
    storage_uri=str(tmp_path), inference_provider="openai", inference_model="test"
  )
  started = asyncio.Event()
  finished = asyncio.Event()

  async def generate(
    self: ModelProvider,
    client: httpx.AsyncClient,
    prompt: str,
    output: type[Any],
    *,
    tokens: int | None = None,
    images: tuple[str, ...] = (),
  ) -> ModelOutput:
    if stage == "review" and output.__name__ == "Decision":
      return output(value=False)
    if stage == "review":
      assert output is RequestCompletionReview
    started.set()
    try:
      await asyncio.Future()
    finally:
      finished.set()
    raise AssertionError("The mock provider should have been cancelled.")

  monkeypatch.setattr(ModelProvider, "generate", generate)
  loop = ErrorAnalysisLoop(settings, ProviderExecutor(settings), EventBus())
  run = await loop.start_open_coding_run(store, mode="refresh_all", limit=1)
  await asyncio.wait_for(started.wait(), timeout=10)
  assert await loop.cancel_active_run(store)
  assert finished.is_set()
  cancelled_run = store.get_run(run["run_id"])
  assert cancelled_run is not None
  assert cancelled_run["status"] == "cancelled"
  assert not any(r["run_id"] == run["run_id"] for r in store.read_rows("codes"))


@pytest.mark.parametrize(
  ("model", "base_url", "missing_setting"),
  [
    (" ", "https://example.test/v1", "DEBRIEF_INFERENCE_MODEL"),
    ("test", None, "DEBRIEF_INFERENCE_BASE_URL"),
  ],
)
def test_incomplete_provider_configuration_returns_service_unavailable(
  tmp_path: Path, model: str, base_url: str | None, missing_setting: str
) -> None:
  settings = Settings(
    storage_uri=str(tmp_path),
    inference_provider="openai-compatible",
    inference_model=model,
    inference_base_url=base_url,
  )
  assert not ProviderExecutor(settings).is_available
  with TestClient(create_app(settings)) as client:
    response = client.get("/d/demo/sql.json", params={"sql": "SELECT AI.IF('test') AS decision"})
  assert response.status_code == 503
  assert missing_setting in response.json()["detail"]


def test_ad_hoc_classification_http_round_trip(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  calls = 0

  async def generate(
    self: ModelProvider,
    client: httpx.AsyncClient,
    prompt: str,
    output: type[Any],
    *,
    tokens: int | None = None,
    images: tuple[str, ...] = (),
  ) -> ModelOutput:
    nonlocal calls
    calls += 1
    if "provider-error" in prompt:
      raise InferenceError("Model refused the request.")
    return output(label="neutral")

  def reject_datafusion(*arguments: object, **options: object) -> NoReturn:
    pytest.fail("Provider-mode SQL must run in SQLite")

  monkeypatch.setattr(DatasetStore, "execute_datafusion_sql", reject_datafusion)
  monkeypatch.setattr(ModelProvider, "generate", generate)
  app = create_app(
    Settings(
      storage_uri=str(tmp_path),
      inference_provider="openai-compatible",
      inference_model="test",
      inference_base_url="https://example.test/v1",
    )
  )
  with TestClient(app) as client:
    health = client.get("/api/health").json()
    assert health["backend"] == "sqlite"
    assert health["inference_ready"] is True
    path = "/api/v1/datasets/demo/classify"
    body = {
      "sql": "SELECT 'row-1' AS row_id, 'hello' AS input_text",
      "labels": {"negative": "An explicit complaint", "neutral": "No complaint"},
    }
    preview = client.post(path, json={**body, "dry_run": True})
    assert preview.json() == {"run_id": None, "rows": 1, "dry_run": True}
    assert calls == 0
    bad_sql = client.post(path, json={**body, "sql": "SELECT 1 WHERE FALSE"})
    assert bad_sql.status_code == 400

    run = client.post(path, json=body)
    assert run.status_code == 200, run.text
    run_id = run.json()["run_id"]
    sql = f"SELECT row_id, label FROM inference_labels WHERE run_id = '{run_id}'"
    rows = client.get("/d/demo/sql.json", params={"sql": sql})
    assert rows.json()["rows"] == [{"row_id": "row-1", "label": "neutral"}]
    failure = client.post(
      path, json={**body, "sql": body["sql"].replace("hello", "provider-error")}
    )
    assert failure.status_code == 502
    all_labels = client.get("/d/demo/sql.json", params={"sql": "SELECT * FROM inference_labels"})
    assert len(all_labels.json()["rows"]) == 1
    other_dataset = client.get("/d/other/sql.json", params={"sql": sql})
    assert other_dataset.json()["rows"] == []
    query = "SELECT AI.CLASSIFY('hello', ['negative', 'neutral']) AS label"
    result = client.get("/d/demo/sql.json", params={"sql": query})
    assert result.status_code == 200, result.text
    assert result.json()["engine"] == "sqlite"
    assert result.json()["rows"] == [{"label": "neutral"}]
    before = calls
    explained = client.get("/d/demo/sql.json", params={"sql": query, "dry_run": True})
    assert explained.status_code == 200, explained.text
    assert explained.json()["explain"]["plan_text"]
    assert calls == before
    forbidden = client.get(
      "/d/demo/sql.json", params={"sql": "ATTACH DATABASE ':memory:' AS other"}
    )
    assert forbidden.status_code == 400


async def test_mcp_ai_sql_reuses_repeated_model_calls(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  settings = Settings(
    storage_uri=str(tmp_path), inference_provider="openai", inference_model="test"
  )
  executor = ProviderExecutor(settings)
  monkeypatch.setattr(mcp_server, "_settings", settings)
  monkeypatch.setattr(mcp_server, "_inference", executor)
  monkeypatch.setattr(mcp_server, "_registry", StoreRegistry(settings.storage_uri))
  calls = 0

  async def generate(
    self: ModelProvider,
    client: httpx.AsyncClient,
    prompt: str,
    output: type[Any],
    *,
    tokens: int | None = None,
    images: tuple[str, ...] = (),
  ) -> ModelOutput:
    nonlocal calls
    calls += 1
    return output(label="positive")

  async def discard_progress(*arguments: object, **options: object) -> None:
    return None

  monkeypatch.setattr(ModelProvider, "generate", generate)
  monkeypatch.setattr(mcp_server, "_emit_sql_progress", discard_progress)
  query = """
        SELECT AI.CLASSIFY('a review', ['positive', 'neutral']) AS label
        WHERE AI.CLASSIFY('a review', ['positive', 'neutral']) = 'positive'
    """
  result = json.loads(await mcp_server.ea_run_sql("demo", query))
  assert result["engine"] == "sqlite"
  assert result["rows"] == [{"label": "positive"}]
  assert calls == 1


async def test_ai_map_accepts_text_truncated_at_token_limit() -> None:
  settings = Settings(inference_provider="openai", inference_model="test", inference_api_key="test")

  def reply(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    assert body["max_completion_tokens"] == 5
    assert "response_format" not in body
    return httpx.Response(
      200,
      json={
        "choices": [{"finish_reason": "length", "message": {"content": "A short"}}],
      },
    )

  async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
    result = await ModelProvider(settings).generate(client, "Explain", Completion, tokens=5)
  assert result.text == "A short"


@pytest.mark.parametrize(
  ("provider", "reply_body"),
  [
    (
      "anthropic",
      {"stop_reason": "max_tokens"},
    ),
    (
      "vertex",
      {"candidates": [{"finishReason": "MAX_TOKENS"}]},
    ),
  ],
)
async def test_comparison_rejects_truncation_reported_by_hosted_provider(
  provider: Literal["openai", "anthropic", "vertex"], reply_body: dict[str, Any]
) -> None:
  settings = Settings(
    inference_provider=provider,
    inference_model="test",
    inference_api_key="test",
    inference_vertex_project="test",
  )
  transport = httpx.MockTransport(lambda request: httpx.Response(200, json=reply_body))
  async with httpx.AsyncClient(transport=transport) as client:
    with pytest.raises(InferenceError, match="Semantic comparison reached its output limit"):
      await ModelProvider(settings).generate(client, "Compare", ComparisonResult)


@pytest.mark.parametrize(
  ("status", "error", "expected"),
  [
    (
      400,
      '"thinking.type.disabled" is not supported for this model.',
      "Anthropic model test rejected disabled thinking",
    ),
    (400, "max_tokens: must be at least 1", "anthropic returned HTTP 400."),
    (401, "invalid x-api-key", "anthropic returned HTTP 401."),
    (400, None, "anthropic returned HTTP 400."),
  ],
)
async def test_anthropic_rejection_names_disabled_thinking(
  status: int, error: str | None, expected: str
) -> None:
  settings = Settings(
    inference_provider="anthropic", inference_model="test", inference_api_key="test"
  )
  body = {"type": "error", "error": {"type": "invalid_request_error", "message": error}}

  def reply(request: httpx.Request) -> httpx.Response:
    if error is None:
      return httpx.Response(status, text="<html>Bad Gateway Request</html>")
    return httpx.Response(status, json=body)

  transport = httpx.MockTransport(reply)
  async with httpx.AsyncClient(transport=transport) as client:
    with pytest.raises(InferenceError) as raised:
      await ModelProvider(settings).generate(client, "Classify", Classification)
  assert str(raised.value).startswith(expected)


async def test_anthropic_switches_to_between_tools_and_remembers(
  caplog: pytest.LogCaptureFixture,
) -> None:
  settings = Settings(
    inference_provider="anthropic", inference_model="test", inference_api_key="test"
  )
  sent: list[str] = []
  message = (
    'To turn thinking off on this model, send "thinking": {"type": "between_tools"} '
    'instead of {"type": "disabled"}.'
  )

  def reply(request: httpx.Request) -> httpx.Response:
    thinking = json.loads(request.content)["thinking"]["type"]
    sent.append(thinking)
    if thinking == "disabled":
      return httpx.Response(400, json={"error": {"message": message}})
    content = [{"type": "text", "text": '{"label":"neutral"}'}]
    return httpx.Response(200, json={"stop_reason": "end_turn", "content": content})

  provider = ModelProvider(settings)
  async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
    for _ in range(2):
      result = await provider.generate(client, "Classify", Classification)
      assert result.label == "neutral"
  assert sent == ["disabled", "between_tools", "between_tools"]
  assert [record.getMessage() for record in caplog.records] == [
    "Anthropic model test does not accept disabled thinking; sending between_tools."
  ]


async def test_anthropic_reports_rejected_between_tools() -> None:
  settings = Settings(
    inference_provider="anthropic", inference_model="test", inference_api_key="test"
  )
  sent: list[str] = []
  message = (
    'To turn thinking off on this model, send "thinking": {"type": "between_tools"} '
    'instead of {"type": "disabled"}.'
  )

  def reply(request: httpx.Request) -> httpx.Response:
    sent.append(json.loads(request.content)["thinking"]["type"])
    return httpx.Response(400, json={"error": {"message": message}})

  async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
    with pytest.raises(InferenceError, match=r"^anthropic returned HTTP 400\.$"):
      await ModelProvider(settings).generate(client, "Classify", Classification)
  assert sent == ["disabled", "between_tools"]


async def test_openai_drops_rejected_reasoning_effort_and_remembers(
  caplog: pytest.LogCaptureFixture,
) -> None:
  settings = Settings(inference_provider="openai", inference_model="test", inference_api_key="test")
  sent: list[str | None] = []

  def reply(request: httpx.Request) -> httpx.Response:
    effort = json.loads(request.content).get("reasoning_effort")
    sent.append(effort)
    if effort is not None:
      message = "Unrecognized request argument supplied: reasoning_effort"
      return httpx.Response(400, json={"error": {"message": message}})
    content = '{"label":"neutral"}'
    return httpx.Response(
      200, json={"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
    )

  provider = ModelProvider(settings)
  async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
    for _ in range(2):
      result = await provider.generate(client, "Classify", Classification)
      assert result.label == "neutral"
  assert sent == ["none", None, None]
  assert [record.getMessage() for record in caplog.records] == [
    "OpenAI model test does not accept reasoning_effort; sending requests without it."
  ]


async def test_openai_rejects_model_that_requires_reasoning() -> None:
  settings = Settings(inference_provider="openai", inference_model="test", inference_api_key="test")
  sent: list[str | None] = []
  message = "Unsupported value: 'reasoning_effort' does not support 'none' with this model."

  def reply(request: httpx.Request) -> httpx.Response:
    sent.append(json.loads(request.content).get("reasoning_effort"))
    return httpx.Response(400, json={"error": {"message": message}})

  provider = ModelProvider(settings)
  async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
    for _ in range(2):
      with pytest.raises(
        InferenceError, match='OpenAI model test rejected reasoning_effort "none"'
      ):
        await provider.generate(client, "Classify", Classification)
  assert sent == ["none", "none"]


async def test_openai_reports_unrelated_bad_request() -> None:
  settings = Settings(inference_provider="openai", inference_model="test", inference_api_key="test")
  sent: list[str | None] = []

  def reply(request: httpx.Request) -> httpx.Response:
    sent.append(json.loads(request.content).get("reasoning_effort"))
    return httpx.Response(400, json={"error": {"message": "Invalid schema for response_format"}})

  async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
    with pytest.raises(InferenceError, match="openai returned HTTP 400"):
      await ModelProvider(settings).generate(client, "Classify", Classification)
  assert sent == ["none"]


def test_provider_api_rejects_cross_site_and_requires_remote_token(tmp_path: Path) -> None:
  path = "/d/demo/sql.json"
  params = {"sql": "SELECT 1 AS result"}
  settings = Settings(
    storage_uri=str(tmp_path), inference_provider="openai", inference_model="test"
  )
  with TestClient(create_app(settings), base_url="http://localhost") as client:
    for fetch_site in ("cross-site", "same-site"):
      assert (
        client.get(path, params=params, headers={"Sec-Fetch-Site": fetch_site}).status_code == 403
      )
    assert (
      client.get(path, params=params, headers={"Origin": "http://localhost"}).status_code == 200
    )

  remote = settings.model_copy(update={"host": "0.0.0.0", "api_token": "test-token"})
  with TestClient(create_app(remote), base_url="https://debrief.example") as client:
    assert client.get(path, params=params).status_code == 401
    assert (
      client.get(path, params=params, headers={"Authorization": "Bearer test-token"}).status_code
      == 200
    )


async def test_ad_hoc_evaluation_budget_and_chart_failure(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  settings = Settings(
    storage_uri=str(tmp_path),
    inference_provider="openai",
    inference_model="test",
    inference_sql_ai_limit=1,
  )
  registry = StoreRegistry(str(tmp_path))
  executor = ProviderExecutor(settings)
  monkeypatch.setattr(mcp_server, "_settings", settings)
  monkeypatch.setattr(mcp_server, "_inference", executor)
  monkeypatch.setattr(mcp_server, "_registry", registry)
  calls = 0

  async def generate(
    self: ModelProvider,
    client: httpx.AsyncClient,
    prompt: str,
    output: type[Any],
    *,
    tokens: int | None = None,
    images: tuple[str, ...] = (),
  ) -> ModelOutput:
    nonlocal calls
    calls += 1
    return output(text="ok")

  monkeypatch.setattr(ModelProvider, "generate", generate)
  chart = await mcp_server.ea_create_chart(
    "demo",
    "Example",
    sql="SELECT AI.MAP(x, 'Summarize') AS result FROM (SELECT 'a' AS x UNION ALL SELECT 'b')",
  )
  assert "exceeded its model evaluation limit" in json.loads(chart)["error"]
  assert calls == 1


@pytest.mark.parametrize("mcp_on_path", [True, False])
async def test_initial_agent_stream_disconnect_removes_mcp_config(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mcp_on_path: bool
) -> None:
  settings = Settings(
    storage_uri=str(tmp_path), inference_provider="openai", inference_api_key="test"
  )
  store = DatasetStore("demo", str(tmp_path / "demo"))
  runner = agent.ClaudeCodeAgentRunner(
    settings, ErrorAnalysisLoop(settings, ProviderExecutor(settings), EventBus())
  )
  executables = {"claude": "/unused/claude"}
  if mcp_on_path:
    executables["debrief-mcp"] = "/unused/debrief-mcp"
  monkeypatch.setattr(agent.shutil, "which", executables.get)
  monkeypatch.setattr(agent.tempfile, "tempdir", str(tmp_path))

  stream = runner.chat_stream(store, message="Hi")
  assert (await anext(stream))["type"] == "status"
  (config_path,) = tmp_path.glob("tmp*.json")
  server_config = json.loads(config_path.read_text())["mcpServers"]["debrief"]
  if mcp_on_path:
    assert server_config["command"] == "/unused/debrief-mcp"
    assert server_config["args"] == []
  else:
    assert server_config["command"] == sys.executable
    assert server_config["args"] == ["-m", "debrief.mcp_server"]
  assert server_config["env"]["DEBRIEF_STORAGE_URI"] == str(tmp_path)
  assert server_config["env"]["DEBRIEF_INFERENCE_API_KEY"] == "test"
  assert server_config["env"]["DEBRIEF_URL"] == "http://127.0.0.1:8420"
  assert all(name.startswith("DEBRIEF_") for name in server_config["env"])
  await stream.aclose()
  assert not list(tmp_path.glob("tmp*.json"))


_ENDLESS_SQL = (
  "WITH RECURSIVE counter(value) AS (SELECT 1 UNION ALL SELECT value + 1 FROM counter) "
  "SELECT count(*) FROM counter"
)


async def _consume(executor: ProviderExecutor, *, bounded: bool) -> None:
  async for _ in executor.execute_stream(
    query_id="endless", sql=_ENDLESS_SQL, tables={}, bounded=bounded
  ):
    pass


@pytest.mark.parametrize("stop", ["timeout", "cancel"])
async def test_stopped_sql_query_logs_no_background_failure(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
  loop = asyncio.get_running_loop()
  worker_started = asyncio.Event()
  run_query = inference.query_batches

  def without_sqlite_deadline(*args: Any, **kwargs: Any) -> Iterator[Any]:
    # The executor's own timeout must stop the query, as when the deadline passes between checks.
    kwargs["deadline"] = None
    batches = run_query(*args, **kwargs)
    loop.call_soon_threadsafe(worker_started.set)
    yield from batches

  monkeypatch.setattr(inference, "query_batches", without_sqlite_deadline)
  executor = ProviderExecutor(
    Settings(storage_uri=str(tmp_path), inference_provider=None, inference_sql_timeout_s=0.3)
  )
  unhandled: list[dict[str, Any]] = []
  previous_handler = loop.get_exception_handler()
  loop.set_exception_handler(lambda _loop, context: unhandled.append(context))
  try:
    if stop == "timeout":
      with pytest.raises(SQLiteQueryError, match="exceeded its time limit"):
        await _consume(executor, bounded=True)
    else:
      query = asyncio.create_task(_consume(executor, bounded=False))
      await asyncio.wait_for(worker_started.wait(), timeout=5)
      query.cancel()
      with pytest.raises(asyncio.CancelledError):
        await query
    # The worker has finished; let callbacks scheduled by its completion run.
    await asyncio.sleep(0)
  finally:
    loop.set_exception_handler(previous_handler)
  assert [context["message"] for context in unhandled] == []


def _evaluator(result: ModelOutput | None) -> Evaluate:
  async def evaluate(
    prompt: str,
    output: type[Any],
    validate: Callable[[Any], None],
    *,
    tokens: int | None = None,
    images: tuple[str, ...] = (),
  ) -> tuple[Any, bool]:
    if result is None:
      raise InvalidModelOutputError("The model returned malformed output.")
    validate(result)
    return result, False

  return evaluate


def _completion_review(
  status: Literal["completed", "incomplete", "uncertain"], turn: int, prior_evidence: str = ""
) -> RequestCompletionReview:
  return RequestCompletionReview(
    requested_action="cancel the order",
    observed_action="asked for the order number",
    blocker="",
    prior_evidence=prior_evidence,
    status=status,
    evidence_turn=turn,
  )


_COMPLETION_TRACE = "[TURN 1] My order number is 4821.\n[TURN 2] Please send your order number."


def _review_completion(
  review: RequestCompletionReview | None, evidence_turns: dict[str, set[int]]
) -> Awaitable[tuple[str | None, bool]]:
  return review_request_completion(
    _evaluator(review),
    _COMPLETION_TRACE,
    "Did the agent complete the request?",
    None,
    max_tokens=64,
    evidence_turns=evidence_turns,
  )


_ALL_TURNS = {_COMPLETION_TRACE: {1, 2}}
_HANDOFF_TRACE = "Handoff at turn 2.\n[TURN 2] Transferring you now."


@pytest.mark.parametrize(
  ("judge", "expected", "level", "message"),
  [
    (
      lambda: match_axial_code(
        _evaluator(AxialDecision(evidence="not in the trace", value=True)),
        "The agent retried the same call.",
        "Repeated tool call",
        None,
        tokens=64,
      ),
      None,
      logging.WARNING,
      "Discarded axial coding judgment: Axial coding returned a match without a quote",
    ),
    (
      lambda: _review_completion(None, _ALL_TURNS),
      None,
      logging.WARNING,
      "Discarded request-completion review: The model returned malformed output.",
    ),
    (
      lambda: _review_completion(_completion_review("uncertain", 2), _ALL_TURNS),
      "no_issue",
      logging.INFO,
      "Request-completion review was uncertain",
    ),
    (
      lambda: _review_completion(_completion_review("incomplete", 2), {}),
      "no_issue",
      logging.WARNING,
      "the trace has no recorded evidence turns",
    ),
    (
      lambda: _review_completion(_completion_review("incomplete", 3), _ALL_TURNS),
      "no_issue",
      logging.INFO,
      "turn 3 is outside the trace evidence",
    ),
    (
      lambda: _review_completion(
        _completion_review("incomplete", 3), {_COMPLETION_TRACE: {1, 2, 3}}
      ),
      "no_issue",
      logging.INFO,
      "the trace has no header for turn 3",
    ),
    (
      lambda: _review_completion(
        _completion_review("incomplete", 2, "shipping address on file"), _ALL_TURNS
      ),
      "no_issue",
      logging.INFO,
      "the cited information is not before turn 2",
    ),
    (
      lambda: review_handoff(
        _evaluator(HandoffReview(evidence="not in the trace", justified=True)),
        _HANDOFF_TRACE,
        "Was the handoff justified?",
        None,
        max_tokens=64,
      ),
      None,
      logging.WARNING,
      "Discarded handoff review: Handoff review returned a justification without a quote",
    ),
    (
      lambda: review_handoff(
        _evaluator(HandoffReview(evidence="", justified=None)),
        _HANDOFF_TRACE,
        "Was the handoff justified?",
        None,
        max_tokens=64,
      ),
      None,
      logging.INFO,
      "Handoff review could not decide",
    ),
  ],
)
async def test_discarded_judgment_logs_its_reason(
  caplog: pytest.LogCaptureFixture,
  judge: Callable[[], Awaitable[tuple[str | None, bool]]],
  expected: str | None,
  level: int,
  message: str,
) -> None:
  caplog.set_level(logging.INFO, logger="debrief.judgments")
  result, _ = await judge()
  assert result == expected
  assert [record.levelno for record in caplog.records] == [level]
  assert message in caplog.records[0].getMessage()


@pytest.mark.parametrize(
  ("review", "expected"),
  [
    (_completion_review("completed", 2), "no_issue"),
    (
      _completion_review("incomplete", 2, "My order number is 4821."),
      "unnecessary_prerequisite | turn 2 |",
    ),
  ],
)
async def test_accepted_request_completion_review_logs_nothing(
  caplog: pytest.LogCaptureFixture, review: RequestCompletionReview, expected: str
) -> None:
  caplog.set_level(logging.INFO, logger="debrief.judgments")
  result, _ = await _review_completion(review, _ALL_TURNS)
  assert result is not None and result.startswith(expected)
  assert caplog.records == []
