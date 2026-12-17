"""Fixtures that exercise the real SQLite workflows with deterministic model replies."""

from pathlib import Path
from typing import Any

import httpx
import pytest

from autopsy.ai_sql.contracts import ModelOutput
from autopsy.ai_sql.inference import ModelProvider
from autopsy.ai_sql.operators import Classification, Completion, Decision
from autopsy.config import Settings
from autopsy.workflow_inference import AxialDecision, ComparisonResult


@pytest.fixture
def mocked_provider_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
  async def generate(
    self: ModelProvider,
    client: httpx.AsyncClient,
    prompt: str,
    output: type[Any],
    *,
    tokens: int | None = None,
    images: tuple[str, ...] = (),
  ) -> ModelOutput:
    if output is Decision:
      return output(value=True)
    if output is Classification:
      return output(label="other_new_issue")
    if output is Completion:
      return output(
        text="blind_retry_loop | turn 4 | Repeated failing command without fixing stderr."
      )
    if output is AxialDecision:
      trace = prompt.split("\n\nTrace:\n", 1)[1]
      excerpt = next(line for line in trace.splitlines() if line.startswith("[TURN "))
      return output(evidence=excerpt, value=True)
    if output is ComparisonResult:
      return output(turn=5, summary="The failed trace bypassed a covering test.")
    raise AssertionError(f"Unexpected model response type: {output.__name__}")

  monkeypatch.setattr(ModelProvider, "generate", generate)
  return Settings(
    storage_uri=str(tmp_path),
    inference_provider="openai",
    inference_model="test",
    inference_max_tokens=96,
  )
