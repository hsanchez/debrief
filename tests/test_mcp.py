"""Smoke tests for the Claude Code plugin MCP server tools and manifest."""

import json
from pathlib import Path

import pytest

from autopsy import mcp_server
from autopsy.ai_sql import ProviderExecutor
from autopsy.config import Settings
from autopsy.demo_data import seed_demo_dataset
from autopsy.loop import ErrorAnalysisLoop, EventBus
from autopsy.store import StoreRegistry


def test_claude_plugin_manifest_valid() -> None:
  root = Path(__file__).resolve().parents[1]
  manifest = json.loads((root / ".claude-plugin" / "plugin.json").read_text())
  assert manifest["name"] == "autopsy"
  assert manifest["displayName"] == "Debrief"
  launcher = json.loads((root / ".mcp.json").read_text())["mcpServers"]["autopsy"]
  assert launcher["command"] == "uv"
  assert "${CLAUDE_PLUGIN_ROOT}" in launcher["args"]
  assert "--isolated" in launcher["args"]
  assert launcher["args"][-1] == "debrief-mcp"
  assert (root / "skills" / "error-analysis" / "SKILL.md").exists()
  assert (root / "skills" / "sqlite-ai-sql" / "SKILL.md").exists()


def test_mcp_viewer_url_accepts_both_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.delenv("DEBRIEF_URL", raising=False)
  monkeypatch.setenv("AUTOPSY_URL", "http://legacy.example/")
  assert mcp_server._remote_base() == "http://legacy.example"
  monkeypatch.setenv("DEBRIEF_URL", "  ")
  assert mcp_server._remote_base() == "http://legacy.example"
  monkeypatch.setenv("DEBRIEF_URL", "http://debrief.example/")
  assert mcp_server._remote_base() == "http://debrief.example"


async def test_mcp_tools_end_to_end(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocked_provider_settings: Settings
) -> None:
  settings = mocked_provider_settings
  reg = StoreRegistry(str(tmp_path))
  executor = ProviderExecutor(settings)
  monkeypatch.setattr(mcp_server, "_settings", settings)
  monkeypatch.setattr(mcp_server, "_registry", reg)
  monkeypatch.setattr(mcp_server, "_inference", executor)
  monkeypatch.setattr(mcp_server, "_loop", ErrorAnalysisLoop(settings, executor, EventBus()))
  monkeypatch.delenv("DEBRIEF_URL", raising=False)
  monkeypatch.delenv("AUTOPSY_URL", raising=False)
  ds = reg.create_dataset("mcp-demo")
  await seed_demo_dataset(ds)

  datasets = json.loads(mcp_server.ea_list_datasets())
  assert any(d["slug"] == "mcp-demo" for d in datasets["datasets"])

  traces = json.loads(mcp_server.ea_list_traces("mcp-demo", outcome="fail"))
  assert traces["total_count"] >= 30

  run_res = json.loads(await mcp_server.ea_start_open_coding("mcp-demo", mode="uncoded_first"))
  assert run_res["status"] == "succeeded"

  ax = json.loads(await mcp_server.ea_propose_axial_codes("mcp-demo"))
  assert len(ax["axial_codes"]) >= 3

  applied = json.loads(await mcp_server.ea_apply_axial_codes("mcp-demo"))
  assert applied["links_written"] >= 1

  sql = json.loads(
    await mcp_server.ea_run_sql("mcp-demo", "SELECT AI.IF('Check this trace') AS matched")
  )
  assert sql["engine"] == "sqlite"
  assert sql["rows"] == [{"matched": 1}]

  behavior = json.loads(
    await mcp_server.ea_run_sql("mcp-demo", "SELECT COUNT(*) AS n FROM behavior_traces")
  )
  assert behavior["rows"] == [{"n": 60}]

  progress: list[dict] = []

  async def capture_progress(dataset: str, payload: dict) -> None:
    progress.append(payload)

  monkeypatch.setattr(mcp_server, "_emit_sql_progress", capture_progress)
  invalid = json.loads(
    await mcp_server.ea_run_sql("mcp-demo", "SELECT missing FROM behavior_traces")
  )
  assert "no such column" in invalid["error"]
  assert progress[-1]["status"] == "error"
  assert progress[-1]["total_rows"] == 0

  monkeypatch.setattr(
    mcp_server, "_settings", Settings(storage_uri=str(tmp_path), inference_provider=None)
  )
  monkeypatch.setattr(mcp_server.httpx, "post", lambda *args, **kwargs: None)
  chart = json.loads(
    await mcp_server.ea_create_chart(
      "mcp-demo",
      "Recorded counts",
      sql="SELECT 7 AS count, 'failure' AS axial_code",
    )
  )
  assert chart["chart"]["mosaic_spec"]["plot"][0]["data"] == [{"count": 7, "axial_code": "failure"}]
  broken_chart = json.loads(
    await mcp_server.ea_create_chart(
      "mcp-demo",
      "Broken query",
      sql="SELECT missing FROM spans",
    )
  )
  assert "error" in broken_chart
