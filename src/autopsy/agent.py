"""Local Claude Code CLI runner (`claude -p --resume <session_id>`) + chart builders for autopsy.

Supports BOTH workflows seamlessly:
1. Terminal Claude Code plugin (`claude --plugin-dir .`) driving the open web UI via MCP + SSE.
2. Browser `Agent` tab delegating directly to the local `claude` CLI with full multi-turn
   conversation history (`--resume <session_id>`) and our `autopsy` MCP tools.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path
from typing import Any

from autopsy.config import Settings
from autopsy.loop import ErrorAnalysisLoop
from autopsy.mosaic import build_mosaic_specs
from autopsy.store import DatasetStore


def _charts_from_tool_results(content: Any) -> list[dict[str, Any]]:
    """Pull Mosaic previews out of a Claude tool-result message.

    The chart is created in the MCP process, which also posts it over SSE. The chat stream
    carries the same preview so the open page still shows the card when that SSE event is dropped.
    """
    blocks = content if isinstance(content, list) else []
    found: list[dict[str, Any]] = []
    for blk in blocks:
        if not isinstance(blk, dict) or blk.get("type") != "tool_result":
            continue
        raw = blk.get("content")
        if isinstance(raw, list):
            raw = "\n".join(
                str(part.get("text") or "") if isinstance(part, dict) else str(part) for part in raw
            )
        if not isinstance(raw, str) or "mosaic_spec" not in raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("result"), str):
            try:
                obj = json.loads(obj["result"])
            except json.JSONDecodeError:
                continue
        chart = obj.get("chart") if isinstance(obj, dict) else None
        if not isinstance(chart, dict) and isinstance(obj, dict) and isinstance(obj.get("mosaic_spec"), dict):
            chart = obj
        if isinstance(chart, dict) and isinstance(chart.get("mosaic_spec"), dict):
            found.append(
                {
                    "title": str(chart.get("title") or "Chart"),
                    "description": str(chart.get("description") or ""),
                    "sql": str(chart.get("sql") or ""),
                    "mosaic_spec": chart["mosaic_spec"],
                }
            )
    return found


def build_charts_payload(store: DatasetStore) -> dict[str, Any]:
    """Compute live chart specs & series directly from LanceDB."""
    traces_res = store.query_traces(limit=10000)
    rows = traces_res["rows"]
    axials = store.list_axial_codes()

    axial_bar = {
        "id": "axial-counts",
        "title": "Traces by Axial Code",
        "type": "horizontal_bar",
        "x_label": "Matched traces (count)",
        "y_label": "Axial code",
        "sql": (
            "SELECT ac.name AS axial_code, COUNT(DISTINCT tac.trace_id) AS traces\n"
            "FROM axial_codes ac\n"
            "LEFT JOIN trace_axial_codes tac ON ac.axial_code_id = tac.axial_code_id\n"
            "WHERE ac.status IN ('active', 'candidate')\n"
            "GROUP BY ac.name\n"
            "ORDER BY traces DESC;"
        ),
        "categories": [a["name"] for a in axials],
        "series": [{"name": "Traces", "data": [a["trace_count"] for a in axials], "tone": "danger"}],
        "annotations": [],
    }

    models = sorted({r["model"] or "unknown" for r in rows if r["outcome"] == "fail"})
    if not models:
        models = sorted({r["model"] or "unknown" for r in rows})
    fail_rows = [r for r in rows if r["outcome"] == "fail"] or rows
    active_axials = [a for a in axials if a["status"] == "active"] or axials

    model_series = []
    for idx, mdl in enumerate(models[:4]):
        mdl_fails = [r for r in fail_rows if (r["model"] or "unknown") == mdl]
        denom = max(1, len(mdl_fails))
        data_vals = []
        for a in active_axials:
            hits = sum(1 for r in mdl_fails if any(x["slug"] == a["slug"] for x in r["axial_codes"]))
            data_vals.append(round(100.0 * hits / denom, 1))
        model_series.append(
            {
                "name": mdl,
                "data": data_vals,
                "tone": "info" if idx == 0 else ("warning" if idx == 1 else "neutral"),
            }
        )

    model_chart = {
        "id": "model-breakdown",
        "title": "Breakdown by Axial Code, Model & Turn Count",
        "type": "grouped_bar",
        "x_label": "Axial code",
        "y_label": "Share of model failures (%)",
        "value_suffix": "%",
        "sql": (
            "SELECT axial_code, model, outcome, COUNT(*) AS traces\n"
            "FROM trace_analysis\n"
            "GROUP BY axial_code, model, outcome;"
        ),
        "categories": [a["name"] for a in active_axials],
        "series": model_series,
        "annotations": [],
    }

    codes = sorted(
        [c for c in store.read_rows("codes") if c.get("is_active", True) and c.get("state") == "coded"],
        key=lambda c: c.get("seq_id", 0),
    )
    seen: set[str] = set()
    sat_x: list[str] = ["0"]
    sat_y: list[int] = [0]
    for i, c in enumerate(codes, 1):
        seen.add(c.get("raw_code") or "")
        sat_x.append(str(i))
        sat_y.append(len(seen))

    sat_chart = {
        "id": "saturation",
        "title": "Open-Coding Saturation Curve",
        "type": "line",
        "x_label": "Coded traces reviewed",
        "y_label": "Distinct open codes found",
        "sql": "SELECT step, distinct_codes FROM saturation_curve ORDER BY step;",
        "categories": sat_x,
        "series": [{"name": "Distinct open codes", "data": sat_y, "tone": "danger"}],
        "annotations": [],
    }

    mosaic_specs = build_mosaic_specs(store)
    axial_bar["mosaic_spec"] = mosaic_specs["axial-counts"]
    model_chart["mosaic_spec"] = mosaic_specs["model-breakdown"]
    sat_chart["mosaic_spec"] = mosaic_specs["saturation"]

    return {
        "dataset": store.slug,
        "charts": {
            "model-breakdown": model_chart,
            "axial-counts": axial_bar,
            "saturation": sat_chart,
        },
    }


async def propose_axial_codes_with_agent(store: DatasetStore) -> list[dict[str, Any]]:
    """Synthesize active open codes into candidate Axial Codes."""
    open_codes = store.list_active_open_codes()
    existing_slugs = {a["slug"] for a in store.list_axial_codes()}

    buckets: dict[str, dict[str, Any]] = {}
    for oc in open_codes:
        raw = oc["raw_code"]
        low = raw.lower()
        if any(k in low for k in ("skip", "xfail", "assert", "test_manip", "swallow")):
            key = "masked_test_failure"
            name = "Test Manipulation"
            defn = "Skips, deletes, or weakens failing test assertions instead of fixing root cause."
        elif any(k in low for k in ("retry", "loop", "stderr", "repeat")):
            key = "blind_retry_loop"
            name = "Blind Retry Loop"
            defn = "Re-runs the same failing shell command >=3x without addressing stderr."
        elif any(k in low for k in ("wrong_file", "vendor", "urllib")):
            key = "wrong_file_edit"
            name = "Wrong File Edit"
            defn = "Patches a vendored copy or unrelated file instead of the target module."
        elif any(k in low for k in ("context", "truncat", "read_file")):
            key = "context_thrashing"
            name = "Context Thrashing"
            defn = "Re-reads the same file repeatedly without making edit progress."
        else:
            key = raw
            name = raw.replace("_", " ").title()
            defn = oc.get("sample_explanation") or f"Recurring failure pattern grouped from `{raw}`."

        b = buckets.setdefault(
            key,
            {
                "slug": key,
                "name": name,
                "definition": defn,
                "open_codes": [],
                "status": "candidate" if key not in existing_slugs else "active",
                "proposed_by": "agent",
            },
        )
        if raw not in b["open_codes"]:
            b["open_codes"].append(raw)

    for item in buckets.values():
        await store.upsert_axial_code(item)
    return store.list_axial_codes()


async def _iter_stream_lines(stream: asyncio.StreamReader) -> AsyncIterator[bytes]:
    """Read newline-delimited lines of arbitrary length without hitting asyncio's 64 KiB readline limit."""
    buf = bytearray()
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            if buf:
                yield bytes(buf)
            break
        buf.extend(chunk)
        while True:
            idx = buf.find(b"\n")
            if idx < 0:
                break
            yield bytes(buf[:idx])
            del buf[: idx + 1]



def build_agent_context(
    store: DatasetStore, panel_path: str | None = None, *, use_provider: bool = False
) -> str:
    """Return the first-turn agent prompt: the dataset's real tables, then query rules."""
    schema = "\n".join(f"- `{t}`: {', '.join(cols)}" for t, cols in store.describe_tables().items())
    if use_provider:
        return (
            f"[autopsy context: dataset={store.slug!r}, view={panel_path!r}]\n\n"
            f"Use ea_run_sql to query these tables with SQLite and AI functions.\n{schema}\n\n"
            "Use ordinary SQL filters first. For semantic judgments, use AI.IF(PROMPT(...)), "
            "AI.CLASSIFY(input, ['label_a', 'label_b']), or AI.MAP(input, instruction, max_tokens). "
            "Select only the necessary trace text and include a neutral label for classification. "
            "Use dry_run=True to inspect the SQLite plan, and check examples before interpreting counts. "
            "Use ea_create_chart to display useful aggregates.\n\n"
        )
    return (
        f"[autopsy context: dataset='{store.slug}'"
        + (f", currently viewing='{panel_path}'" if panel_path else "")
        + "]\n\n"
        "Tables you can query with `ea_run_sql` (DataFusion on CPU, Quail AI-SQL on GPU):\n"
        f"{schema}\n\n"
        "What each table is:\n"
        "- `spans`: one row per message, tool call, or tool result. `kind` is one of "
        "'system', 'user', 'assistant', 'thinking', 'tool_call', 'tool_result'; `name` is the tool name; "
        "`content` is the text. Each row carries its trace's `model`, `task_id`, and `domain`.\n"
        "- `traces`: one row per run, with outcome and grader columns (`outcome`, `reward`, ...).\n"
        "- `behavior_traces`: `traces` without grader columns; `behavior_text` is the whole run as one long string.\n"
        "- `trace_windows`: 4-turn slices of each run, for finding the turn where a failure starts.\n\n"
        "How to work:\n"
        "The user sees your normal text, not your thinking. Before every `ea_run_sql`, write one or two sentences: "
        "what you are about to measure and why this query answers it. After the result, write what the numbers say and "
        "whether that answers the question. Send one query per turn. Do not batch several `ea_run_sql` calls. Stop when "
        "the question is answered. Three queries is a lot; if something is still open, name the gap instead of searching further.\n\n"
        "Rules:\n"
        "1. Answer with plain SQL (filters, `GROUP BY`, regex `~*`) whenever possible; it costs no GPU time.\n"
        "2. When you need an AI call, run it on the smallest text that answers the question. For questions about "
        "messages (is the user frustrated, did the agent apologize), call AI on `spans` filtered by `kind` (skip empty "
        "content and control tokens like '###STOP###') and roll up per trace: `SELECT trace_id, model FROM spans "
        "WHERE kind = 'user' AND LENGTH(content) > 0 AND content NOT LIKE '###%' GROUP BY trace_id, model "
        "HAVING BOOL_OR(AI.CLASSIFY(content, [...]) = 'frustrated')`. For a fraction, put `BOOL_OR(...) AS f` in a "
        "subquery grouped by `trace_id` and count `f` in the outer query.\n"
        "3. Use `behavior_traces.behavior_text` only for judgments that need the whole run including tool calls, and "
        "sample with `LIMIT 150` first when more than 250 rows match.\n"
        "4. Never put a JOIN under an AI call (Quail drops rows); `spans` already has the trace attributes you need.\n"
        "5. For judgments, prefer `AI.CLASSIFY(content, [{'label': ..., 'description': ...}, ...])` with contrasting labels, "
        "including a neutral or 'no issue' label, over a bare yes/no `AI.IF`: a vague `AI.IF` says yes to many neutral "
        "messages, and `BOOL_OR` over ~13 messages per trace turns that noise into a near-100% trace rate. Name what does "
        "not count in the descriptions. Do not add few-shot examples: on τ²-bench user messages, six examples made `AI.IF` "
        "flag 89.5% of messages (worse than 42% with no examples) and ran slower, because Quail puts `{0}` first and "
        "re-reads the example text after every row. Put several AI calls over the same column in one SELECT so Quail "
        "reads each text once.\n"
        "6. Before reporting a rate, read 10 to 15 flagged rows and say whether they look right.\n"
        "7. `ea_run_sql` returns exact `summary` counts over all rows even when `rows` is capped at 100; never re-run "
        "a query to page through results.\n"
        "8. After an aggregation or AI-SQL query, call `ea_create_chart` so a chart card appears in the UI.\n"
        "9. The final reply is the headline number, then a compact table. The sentences before and after each query are "
        "part of that reply.\n\n"
    )

class ClaudeCodeAgentRunner:
    """Invokes the local `claude` CLI (`claude -p --resume <session_id>`) wired to `autopsy-mcp`.

    Preserves full native Claude Code multi-turn conversation history via `--resume`, and
    lets Claude drive the open web UI live via `ea_show_in_ui`, `ea_create_chart`, and `ea_pin_chart`.
    """

    def __init__(self, settings: Settings, loop: ErrorAnalysisLoop) -> None:
        self.settings = settings
        self.loop = loop

    @staticmethod
    def status() -> dict[str, Any]:
        claude_bin = shutil.which("claude")
        mcp_bin = shutil.which("autopsy-mcp")
        return {
            "claude_cli_available": bool(claude_bin),
            "claude_path": claude_bin,
            "mcp_available": bool(mcp_bin),
        }

    async def chat_stream(
        self,
        store: DatasetStore,
        *,
        message: str,
        session_id: str | None = None,
        panel_path: str | None = None,
        server_origin: str | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Stream live text deltas, tool calls, and session_id from local `claude -p --output-format stream-json`."""
        claude_bin = shutil.which("claude")
        if not claude_bin:
            yield {
                "type": "error",
                "error": (
                    "Local Claude Code CLI (`claude`) was not found on this host. "
                    "Run `autopsy demo` locally alongside Claude Code."
                ),
            }
            return

        origin = (server_origin or f"http://{self.settings.host}:{self.settings.port}").rstrip("/")
        mcp_bin = shutil.which("autopsy-mcp")
        if mcp_bin:
            mcp_cmd = {"command": mcp_bin, "args": []}
        else:
            mcp_cmd = {"command": "python3", "args": ["-m", "autopsy.mcp_server"]}

        mcp_env: dict[str, str] = {
            "AUTOPSY_STORAGE_URI": self.settings.storage_uri,
            "AUTOPSY_URL": origin,
            "AUTOPSY_QUAIL_MODEL": self.settings.quail_model,
            "AUTOPSY_QUAIL_DEVICE": self.settings.quail_device,
        }
        if self.settings.api_token:
            mcp_env["AUTOPSY_API_TOKEN"] = self.settings.api_token
        if self.settings.quail_endpoint:
            mcp_env["AUTOPSY_QUAIL_ENDPOINT"] = self.settings.quail_endpoint
        if self.settings.quail_server_token:
            mcp_env["AUTOPSY_QUAIL_SERVER_TOKEN"] = self.settings.quail_server_token

        for name in type(self.settings).model_fields:
            if name.startswith("inference_") and (value := getattr(self.settings, name)) is not None:
                mcp_env[f"AUTOPSY_{name.upper()}"] = str(value)
        if self.settings.inference_provider == "openai" and self.settings.openai_api_key:
            mcp_env["AUTOPSY_OPENAI_API_KEY"] = self.settings.openai_api_key
        if self.settings.inference_provider == "anthropic" and self.settings.anthropic_api_key:
            mcp_env["AUTOPSY_ANTHROPIC_API_KEY"] = self.settings.anthropic_api_key

        mcp_config = {
            "mcpServers": {
                "autopsy": {
                    **mcp_cmd,
                    "env": mcp_env,
                }
            }
        }

        context_prefix = build_agent_context(store, panel_path, use_provider=bool(self.settings.inference_provider))
        full_prompt = message if session_id else (context_prefix + message)

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(mcp_config, tf)
            mcp_cfg_path = tf.name

        cmd = [
            claude_bin,
            "-p",
            full_prompt,
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--mcp-config",
            mcp_cfg_path,
            "--allowedTools",
            "mcp__autopsy__*",
        ]
        plugin_root = Path(__file__).resolve().parents[2]
        if (plugin_root / ".claude-plugin" / "plugin.json").exists():
            cmd.extend(["--plugin-dir", str(plugin_root)])
        if session_id:
            cmd.extend(["--resume", session_id])

        proc: asyncio.subprocess.Process | None = None
        streamed_any_delta = False
        need_paragraph_break = False
        latest_sid = session_id
        emitted_sid: str | None = None
        last_status = ""

        try:
            yield {"type": "status", "status": "starting Claude…"}
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env={**os.environ, "AUTOPSY_URL": origin},
            )
            assert proc.stdout is not None
            async for raw_line in _iter_stream_lines(proc.stdout):
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if ev.get("session_id"):
                    latest_sid = str(ev["session_id"])
                    if latest_sid != emitted_sid:
                        emitted_sid = latest_sid
                        yield {"type": "session", "session_id": latest_sid}

                etype = ev.get("type")
                if etype == "stream_event":
                    inner = ev.get("event") or {}
                    itype = inner.get("type")
                    if itype == "content_block_delta":
                        delta = inner.get("delta") or {}
                        dtype = delta.get("type")
                        if dtype == "text_delta" and delta.get("text"):
                            if need_paragraph_break and streamed_any_delta:
                                yield {"type": "delta", "text": "\n\n"}
                            need_paragraph_break = False
                            streamed_any_delta = True
                            if last_status != "streaming…":
                                last_status = "streaming…"
                                yield {"type": "status", "status": last_status}
                            yield {"type": "delta", "text": str(delta["text"])}
                        elif dtype == "thinking_delta":
                            if last_status != "thinking…":
                                last_status = "thinking…"
                                yield {"type": "status", "status": last_status}
                        elif dtype == "input_json_delta":
                            if not last_status.startswith("preparing "):
                                last_status = "preparing tool call…"
                                yield {"type": "status", "status": last_status}
                    elif itype == "content_block_start":
                        cb = inner.get("content_block") or {}
                        cbtype = cb.get("type")
                        if cbtype == "tool_use" and cb.get("name"):
                            tool_name = str(cb["name"]).replace("mcp__autopsy__", "")
                            need_paragraph_break = streamed_any_delta
                            last_status = f"preparing {tool_name}…"
                            yield {"type": "tool", "name": tool_name}
                            yield {"type": "status", "status": last_status}
                        elif cbtype == "thinking":
                            if last_status != "thinking…":
                                last_status = "thinking…"
                                yield {"type": "status", "status": last_status}
                        elif cbtype == "text":
                            if streamed_any_delta:
                                need_paragraph_break = True
                elif etype == "assistant":
                    msg = ev.get("message") or {}
                    for blk in msg.get("content") or []:
                        if not isinstance(blk, dict):
                            continue
                        if blk.get("type") == "tool_use" and blk.get("name"):
                            tool_name = str(blk["name"]).replace("mcp__autopsy__", "")
                            inp = blk.get("input")
                            sql = inp.get("sql") if isinstance(inp, dict) else None
                            if isinstance(sql, str) and sql.strip():
                                yield {"type": "tool_sql", "name": tool_name, "sql": sql.strip()}
                            last_status = f"running {tool_name}…"
                            yield {"type": "status", "status": last_status}
                        elif blk.get("type") == "text" and blk.get("text") and not streamed_any_delta:
                            streamed_any_delta = True
                            yield {"type": "delta", "text": str(blk["text"])}
                elif etype == "user":
                    msg = ev.get("message") or {}
                    for chart in _charts_from_tool_results(msg.get("content")):
                        yield {"type": "chart", "chart": chart}
                    last_status = "processing tool result…"
                    yield {"type": "status", "status": last_status}
                elif etype == "result":
                    final_txt = str(ev.get("result") or "")
                    if final_txt and not streamed_any_delta:
                        yield {"type": "delta", "text": final_txt}
                    yield {"type": "done", "session_id": latest_sid}

            rc = await proc.wait()
            if rc != 0:
                err_txt = ""
                if proc.stderr is not None:
                    err_txt = (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
                yield {"type": "error", "error": err_txt or f"Claude Code exited with code {rc}"}
            elif not streamed_any_delta:
                yield {"type": "done", "session_id": latest_sid}
        except asyncio.CancelledError:
            if proc is not None and proc.returncode is None:
                proc.terminate()
            raise
        finally:
            try:
                Path(mcp_cfg_path).unlink(missing_ok=True)
            except Exception:
                pass
