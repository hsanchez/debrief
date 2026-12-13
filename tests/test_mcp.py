"""Smoke tests for the Claude Code plugin MCP server tools and manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fake_quail import FakeQuailExecutor

from autopsy import mcp_server
from autopsy.config import Settings
from autopsy.demo_data import seed_demo_dataset
from autopsy.loop import ErrorAnalysisLoop, EventBus
from autopsy.store import StoreRegistry


def test_claude_plugin_manifest_valid() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / ".claude-plugin" / "plugin.json").read_text())
    assert manifest["name"] == "autopsy"
    assert (root / ".mcp.json").exists()
    assert (root / "skills" / "error-analysis" / "SKILL.md").exists()
    assert (root / "skills" / "quail-sql-traces" / "SKILL.md").exists()


@pytest.mark.asyncio
async def test_mcp_tools_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(storage_uri=str(tmp_path), inference_provider=None)
    reg = StoreRegistry(str(tmp_path))
    monkeypatch.setattr(mcp_server, "_registry", reg)
    monkeypatch.setattr(mcp_server, "_loop", ErrorAnalysisLoop(cfg, FakeQuailExecutor(cfg), EventBus()))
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
