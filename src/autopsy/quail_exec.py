"""Quail AI-SQL execution bridge: local GPU Session, Arrow Flight gRPC, and Modal HTTPS."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
import pyarrow as pa
import pyarrow.ipc as ipc

from autopsy.config import Settings

AI_FUNC_PATTERN = re.compile(
    r"\bAI\.(IF|SCORE|CLASSIFY|EXTRACT|EXTRACT_SPAN|MAP|PARSE_DOCUMENT|PDF_PAGES|IMAGE|SAE_FEATURES)\b"
    r"|\bAI_(FILTER|SCORE|CLASSIFY|EXTRACT|EXTRACT_SPAN|MAP)\b",
    re.IGNORECASE,
)


class QuailUnavailableError(RuntimeError):
    """Raised when an AI-SQL query is executed without a connected Quail GPU backend."""


def is_ai_sql(sql: str) -> bool:
    return bool(AI_FUNC_PATTERN.search(sql))


def _table_to_ipc_b64(tbl: pa.Table) -> str:
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, tbl.schema) as writer:
        writer.write_table(tbl)
    return base64.b64encode(sink.getvalue().to_pybytes()).decode("ascii")


def parse_ai_open_code_text(text: str, default_turn: int = 0) -> tuple[str, int, str]:
    """Parse Quail AI.MAP open-code output (`slug | turn N | explanation` or `slug: explanation`)."""
    raw = (text or "").strip()
    if not raw:
        return ("", default_turn, "")

    if "|" in raw:
        parts = [p.strip() for p in raw.split("|", 2)]
        slug = re.sub(r"[^a-z0-9_]+", "_", parts[0].lower()).strip("_")[:64]
        turn = default_turn
        explanation = ""
        if len(parts) >= 2:
            m = re.search(r"(\d+)", parts[1])
            if m:
                turn = int(m.group(1))
            else:
                explanation = parts[1]
        if len(parts) == 3:
            explanation = parts[2]
        return (slug or "unspecified_issue", turn, explanation)

    if ":" in raw:
        left, right = raw.split(":", 1)
        slug = re.sub(r"[^a-z0-9_]+", "_", left.lower()).strip("_")[:64]
        m = re.search(r"\bturn\s+(\d+)\b", right, re.IGNORECASE)
        turn = int(m.group(1)) if m else default_turn
        return (slug or "unspecified_issue", turn, right.strip())

    slug = re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_")[:48] or "unspecified_issue"
    return (slug, default_turn, raw)


def normalize_open_code_row(row: dict[str, Any], row_lookup: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Normalize a raw Quail SQL row (AI.MAP / AI.CLASSIFY) into autopsy's open-code schema."""
    if "state" in row and "raw_code" in row:
        return row

    trace_id = str(row.get("trace_id") or "")
    src = row_lookup.get(trace_id) or {}
    start_turn = int(row.get("start_turn") or 0)
    end_turn = int(row.get("end_turn") or 0)
    default_turn = start_turn if start_turn > 0 else (max(1, int(src.get("turn_count") or 1) - 1) if src else 0)

    known_code = (row.get("known_code") or "").strip()
    open_code_text = (row.get("open_code") or "").strip()
    evidence_quote = (row.get("evidence_quote") or "").strip()

    def _clamp_window_turn(t_val: int) -> int:
        if start_turn > 0 and end_turn >= start_turn:
            if t_val < start_turn or t_val > end_turn:
                return start_turn
        return t_val

    if known_code.lower() == "no_issue":
        return {
            "trace_id": trace_id,
            "state": "no_issue",
            "raw_code": "",
            "explanation": "Classified as no behavioral issue by Quail AI.CLASSIFY.",
            "evidence_turn": 0,
            "evidence_quote": "",
        }

    if known_code and known_code.lower() != "other_new_issue":
        slug = re.sub(r"[^a-z0-9_]+", "_", known_code.lower()).strip("_")
        turn = _clamp_window_turn(default_turn)
        if evidence_quote and src.get("behavior_text"):
            turn = _clamp_window_turn(_locate_quote_turn(src.get("behavior_text", ""), evidence_quote, default_turn))
        return {
            "trace_id": trace_id,
            "state": "coded",
            "raw_code": slug,
            "explanation": f"Matched existing open code `{slug}` via Quail AI.CLASSIFY.",
            "evidence_turn": turn,
            "evidence_quote": evidence_quote,
        }

    slug, turn, explanation = parse_ai_open_code_text(open_code_text, default_turn=default_turn)
    if not slug or slug == "no_issue":
        return {
            "trace_id": trace_id,
            "state": "no_issue",
            "raw_code": "",
            "explanation": explanation or "No behavioral issue detected.",
            "evidence_turn": 0,
            "evidence_quote": "",
        }
    return {
        "trace_id": trace_id,
        "state": "coded",
        "raw_code": slug,
        "explanation": explanation or open_code_text,
        "evidence_turn": _clamp_window_turn(turn),
        "evidence_quote": evidence_quote,
    }


def _locate_quote_turn(outcome_text: str, quote: str, default_turn: int) -> int:
    if not outcome_text or not quote:
        return default_turn
    needle = quote.strip().lower()[:60]
    parts = re.split(r"\[turn\s+(\d+)[^\]]*\]", outcome_text.lower())
    for i in range(1, len(parts) - 1, 2):
        if needle in parts[i + 1]:
            return int(parts[i])
    return default_turn


def normalize_axial_apply_row(
    row: dict[str, Any],
    axial_codes: list[dict[str, Any]],
    row_lookup: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Unpack boolean `ax_<slug>` columns from Quail fused multi-AI.IF into axial links."""
    if "matches" in row:
        return row

    trace_id = str(row.get("trace_id") or "")
    src = row_lookup.get(trace_id) or {}
    matches: list[dict[str, Any]] = []
    for ac in axial_codes:
        col = f"ax_{ac['slug']}"
        val = row.get(col)
        if val is None:
            for k, v in row.items():
                if k.lower() == col.lower():
                    val = v
                    break
        if bool(val):
            matches.append(
                {
                    "axial_code_id": ac["axial_code_id"],
                    "axial_slug": ac["slug"],
                    "confidence": 1.0,
                    "evidence_turn": src.get("evidence_turn") or 0,
                    "evidence_quote": src.get("evidence_quote") or "",
                }
            )
    return {"trace_id": trace_id, "matches": matches}


def normalize_divergence_row(row: dict[str, Any], pair_lookup: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    """Normalize a Quail AI.MAP divergence row."""
    if "structural_div_turn" in row and "semantic_div_turn" in row:
        return row
    left_id = str(row.get("left_trace_id") or "")
    right_id = str(row.get("right_trace_id") or "")
    pair = pair_lookup.get((left_id, right_id)) or {}
    structural_turn = int(pair.get("structural_div_turn") or 1)
    summary = str(row.get("divergence_summary") or "").strip()
    m = re.search(r"\bturn\s+(\d+)\b", summary, re.IGNORECASE)
    semantic_turn = int(m.group(1)) if m else structural_turn
    return {
        "left_trace_id": left_id,
        "right_trace_id": right_id,
        "task_id": str(row.get("task_id") or pair.get("left", {}).get("task_id") or ""),
        "structural_div_turn": structural_turn,
        "semantic_div_turn": semantic_turn,
        "divergence_summary": summary,
    }


@dataclass
class ExplainSummary:
    plan_text: str
    estimated_rows: int
    estimated_tokens: int
    estimated_wall_s: float
    estimated_usd: float
    model: str
    device: str
    backend: str


class QuailFlightClient:
    """Pure-Python Arrow Flight gRPC client matching `fsdatalab/quail`'s `quail/remote/client.py`."""

    def __init__(self, endpoint: str, token: str | None = None) -> None:
        import pyarrow.flight as flight

        self.endpoint = endpoint
        self._flight = flight.FlightClient(endpoint)
        tok = token if token is not None else os.environ.get("QUAIL_SERVER_TOKEN")
        self._options = flight.FlightCallOptions(
            headers=[] if not tok else [(b"authorization", f"Bearer {tok}".encode())]
        )

    def close(self) -> None:
        self._flight.close()

    def _act(self, name: str, body: Any) -> bytes:
        import pyarrow.flight as flight

        text = body if isinstance(body, str) else json.dumps(body)
        (answer,) = self._flight.do_action(flight.Action(name, text.encode()), self._options)
        return answer.body.to_pybytes()

    def upload_table(self, name: str, tbl: pa.Table, id_col: str | None = None) -> None:
        import pyarrow.flight as flight

        path = (name, id_col) if id_col else (name,)
        descriptor = flight.FlightDescriptor.for_path(*path)
        writer, _ = self._flight.do_put(descriptor, tbl.schema, self._options)
        try:
            for batch in tbl.to_batches():
                writer.write_batch(batch)
        finally:
            writer.close()

    def explain(self, sql: str, dialect: str | None = None) -> str:
        payload = {"sql": sql} if dialect is None else {"sql": sql, "dialect": dialect}
        return self._act("explain", payload).decode("utf-8")

    def submit(self, sql: str, *, query_id: str, dialect: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"sql": sql, "id": query_id}
        if dialect is not None:
            payload["dialect"] = dialect
        return json.loads(self._act("submit", payload))

    def stream_batches(self, query_id: str) -> pa.RecordBatchReader:
        import pyarrow.flight as flight

        ticket = flight.Ticket(json.dumps({"query_id": query_id, "stream": True}).encode())
        return self._flight.do_get(ticket, self._options).to_reader()

    def cancel(self, query_id: str) -> None:
        self._act("cancel", query_id)

    def report(self, query_id: str) -> list[dict[str, Any]]:
        return json.loads(self._act("report", query_id)).get("regions", [])


def _table_id_col(tbl: pa.Table) -> str | None:
    for col in ("window_id", "span_id", "trace_id"):
        if col in tbl.column_names:
            return col
    return None


def _strip_table_prefixes(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        short = k.rsplit(".", 1)[-1] if "." in k else k
        out[short if short not in out else k] = v
    return out


class QuailExecutor:
    """Dispatches AI-SQL queries to Quail (local GPU Session, Arrow Flight gRPC, or Modal HTTPS).

    - `grpc://...` / `grpc+tls://...` -> Arrow Flight gRPC (`quail-server` on remote GPU box)
    - `https://...` / `http://...` -> Modal H100 ASGI worker (`modal_worker/app.py`)
    - local CUDA GPU + `quail` installed -> in-process `quail.Session` (`quail-local`)
    - otherwise -> `unconfigured` (raises `QuailUnavailableError` on AI-SQL execution)
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._active_flight_clients: dict[str, QuailFlightClient] = {}
        self._cancel_flags: set[str] = set()
        self._local_session: Any | None = None

    @staticmethod
    def _has_local_cuda_quail() -> bool:
        try:
            import quail  # noqa: F401
        except ImportError:
            return False
        if os.environ.get("AUTOPSY_QUAIL_LOCAL") == "1":
            return True
        return shutil.which("nvidia-smi") is not None

    def _get_local_session(self) -> Any:
        if self._local_session is None:
            import quail

            cfg = quail.EngineConfig(
                model=self.settings.quail_model,
                device=self.settings.quail_device,
            )
            self._local_session = quail.Session(config=cfg)
            self._local_session.__enter__()
        return self._local_session

    @property
    def backend_mode(self) -> str:
        ep = (self.settings.quail_endpoint or "").strip().lower()
        if ep.startswith("grpc://") or ep.startswith("grpc+tls://"):
            return "quail-flight"
        if ep.startswith("http://") or ep.startswith("https://"):
            return "quail-modal-http"
        if self._has_local_cuda_quail():
            return "quail-local"
        return "unconfigured"

    @property
    def is_available(self) -> bool:
        return self.backend_mode != "unconfigured"

    def require_available(self) -> None:
        if not self.is_available:
            raise QuailUnavailableError(
                "No Quail GPU backend is connected. Run autopsy on a CUDA GPU machine, "
                "pass `--quail-endpoint grpc://127.0.0.1:50051` for a remote `quail-server`, "
                "or deploy `modal_worker/app.py` and pass `--quail-endpoint https://...modal.run`."
            )

    def _token(self) -> str | None:
        return self.settings.quail_server_token or os.environ.get("QUAIL_SERVER_TOKEN")

    def _http_headers(self) -> dict[str, str]:
        tok = self._token()
        return {"Authorization": f"Bearer {tok}"} if tok else {}

    def explain(self, sql: str, tables: dict[str, pa.Table]) -> ExplainSummary:
        """Zero-GPU cost and plan preview via Quail's real Rust/DataFusion planner."""
        total_rows = sum(tbl.num_rows for tbl in tables.values())
        if "trace_windows" in tables:
            target_tbl = tables["trace_windows"]
            text_col = "window_text"
        elif "failed_traces" in tables:
            target_tbl = tables["failed_traces"]
            text_col = "outcome_text"
        elif "coding_windows" in tables:
            target_tbl = tables["coding_windows"]
            text_col = "span_window"
        elif "trace_pairs" in tables:
            target_tbl = tables["trace_pairs"]
            text_col = "pair_text"
        elif "behavior_traces" in tables:
            target_tbl = tables["behavior_traces"]
            text_col = "behavior_text"
        elif "spans" in tables:
            target_tbl = tables["spans"]
            text_col = "content"
        else:
            target_tbl = next(iter(tables.values()), pa.table({}))
            text_col = "behavior_text" if "behavior_text" in target_tbl.column_names else ""
        target_rows = target_tbl.num_rows

        total_chars = 0
        if text_col and text_col in target_tbl.column_names and target_rows > 0:
            vals = target_tbl.column(text_col).to_pylist()
            total_chars = sum(len(v or "") for v in vals)
        est_tokens = max(target_rows * 120, total_chars // 4)
        est_wall_s = round(max(0.15, est_tokens / 125_000.0), 2)
        est_usd = round((est_wall_s / 3600.0) * 3.10, 5)

        if self.backend_mode == "quail-flight":
            client = QuailFlightClient(self.settings.quail_endpoint or "", token=self._token())
            try:
                for name, tbl in tables.items():
                    id_col = _table_id_col(tbl)
                    client.upload_table(name, tbl, id_col=id_col)
                plan_text = client.explain(sql)
                return ExplainSummary(
                    plan_text=plan_text,
                    estimated_rows=target_rows,
                    estimated_tokens=est_tokens,
                    estimated_wall_s=est_wall_s,
                    estimated_usd=est_usd,
                    model=self.settings.quail_model,
                    device=self.settings.quail_device,
                    backend="quail-flight",
                )
            finally:
                client.close()

        if self.backend_mode == "quail-modal-http":
            ep = (self.settings.quail_endpoint or "").rstrip("/")
            payload = {
                "sql": sql,
                "model": self.settings.quail_model,
                "device": self.settings.quail_device,
                "tables": {
                    name: {
                        "id_col": _table_id_col(tbl),
                        "ipc_b64": _table_to_ipc_b64(tbl),
                    }
                    for name, tbl in tables.items()
                },
            }
            resp = httpx.post(f"{ep}/v1/explain", json=payload, headers=self._http_headers(), timeout=60)
            if resp.status_code >= 400:
                raise RuntimeError(f"Quail explain HTTP {resp.status_code}: {resp.text[:500]}")
            data = resp.json()
            return ExplainSummary(
                plan_text=data.get("plan_text", ""),
                estimated_rows=target_rows,
                estimated_tokens=int(data.get("estimated_tokens", est_tokens)),
                estimated_wall_s=float(data.get("estimated_wall_s", est_wall_s)),
                estimated_usd=float(data.get("estimated_usd", est_usd)),
                model=self.settings.quail_model,
                device=self.settings.quail_device,
                backend="quail-modal-http",
            )

        # Real Quail Rust planner works on CPU without touching a GPU
        try:
            import quail

            cfg = quail.EngineConfig(model=self.settings.quail_model, device=self.settings.quail_device)
            with quail.Session(config=cfg) as session:
                for name, tbl in tables.items():
                    session.register(name, tbl, id_col=_table_id_col(tbl) or "")
                plan_text = str(session.sql(sql).explain())
            return ExplainSummary(
                plan_text=plan_text,
                estimated_rows=target_rows or total_rows,
                estimated_tokens=est_tokens,
                estimated_wall_s=est_wall_s,
                estimated_usd=est_usd,
                model=self.settings.quail_model,
                device=self.settings.quail_device,
                backend=self.backend_mode,
            )
        except Exception as exc:
            return ExplainSummary(
                plan_text=f"Quail planner unavailable: {exc}",
                estimated_rows=target_rows or total_rows,
                estimated_tokens=est_tokens,
                estimated_wall_s=est_wall_s,
                estimated_usd=est_usd,
                model=self.settings.quail_model,
                device=self.settings.quail_device,
                backend=self.backend_mode,
            )

    def cancel(self, query_id: str) -> bool:
        self._cancel_flags.add(query_id)
        if self.backend_mode == "quail-flight":
            client = self._active_flight_clients.get(query_id)
            if client is not None:
                try:
                    client.cancel(query_id)
                except Exception:
                    pass
        elif self.backend_mode == "quail-modal-http":
            ep = (self.settings.quail_endpoint or "").rstrip("/")
            try:
                httpx.post(f"{ep}/v1/cancel/{query_id}", headers=self._http_headers(), timeout=10)
            except Exception:
                pass
        return True

    def _normalize_batch(
        self,
        raw_rows: list[dict[str, Any]],
        task_kind: str,
        ctx: dict[str, Any],
    ) -> list[dict[str, Any]]:
        cleaned = [_strip_table_prefixes(r) for r in raw_rows]
        if task_kind == "open_code":
            lookup = {r["trace_id"]: r for r in ctx.get("rows", []) if "trace_id" in r}
            return [normalize_open_code_row(r, lookup) for r in cleaned]
        if task_kind == "axial_apply":
            lookup = {r["trace_id"]: r for r in ctx.get("rows", []) if "trace_id" in r}
            axial_codes = ctx.get("axial_codes", [])
            return [normalize_axial_apply_row(r, axial_codes, lookup) for r in cleaned]
        if task_kind == "divergence":
            pair_lookup = {
                (p["left"]["trace_id"], p["right"]["trace_id"]): p for p in ctx.get("pairs", [])
            }
            return [normalize_divergence_row(r, pair_lookup) for r in cleaned]
        return cleaned

    async def execute_stream(
        self,
        *,
        query_id: str,
        sql: str,
        tables: dict[str, pa.Table],
        batch_rows: int = 32,
        task_kind: str = "open_code",
        context: dict[str, Any] | None = None,
    ) -> AsyncIterator[tuple[list[dict[str, Any]], dict[str, Any]]]:
        """Yield (normalized_rows, metrics) from a real Quail GPU backend."""
        self.require_available()
        self._cancel_flags.discard(query_id)
        t0 = time.monotonic()
        ctx = context or {}

        # ── Mode 1: Real Quail Server over Arrow Flight gRPC (self-hosted GPU box) ──
        if self.backend_mode == "quail-flight":
            client = QuailFlightClient(self.settings.quail_endpoint or "", token=self._token())
            self._active_flight_clients[query_id] = client
            try:
                for name, tbl in tables.items():
                    id_col = _table_id_col(tbl)
                    await asyncio.to_thread(client.upload_table, name, tbl, id_col)

                status = await asyncio.to_thread(client.submit, sql, query_id=query_id)
                remote_id = status.get("id") or query_id
                reader = await asyncio.to_thread(client.stream_batches, remote_id)

                while True:
                    if query_id in self._cancel_flags:
                        await asyncio.to_thread(client.cancel, remote_id)
                        return
                    try:
                        batch = await asyncio.to_thread(reader.read_next_batch)
                    except StopIteration:
                        break
                    raw_rows = batch.to_pylist()
                    if not raw_rows:
                        continue
                    normalized = self._normalize_batch(raw_rows, task_kind, ctx)
                    yield normalized, {
                        "wall_s": round(time.monotonic() - t0, 3),
                        "backend": "quail-flight",
                        "model": self.settings.quail_model,
                        "device": self.settings.quail_device,
                    }

                try:
                    regions = await asyncio.to_thread(client.report, remote_id)
                    if regions:
                        fresh = sum(int(r.get("fresh_tokens", 0)) for r in regions)
                        cached = sum(int(r.get("cached_tokens", 0)) for r in regions)
                        usd = sum(float(r.get("usd_per_query", 0.0)) for r in regions)
                        yield [], {
                            "wall_s": round(time.monotonic() - t0, 3),
                            "backend": "quail-flight",
                            "model": self.settings.quail_model,
                            "device": self.settings.quail_device,
                            "fresh_tokens": fresh,
                            "cached_tokens": cached,
                            "usd_per_query": round(usd, 6),
                        }
                except Exception:
                    pass
            finally:
                self._active_flight_clients.pop(query_id, None)
                client.close()
            return

        # ── Mode 2: Real Quail Server on Modal H100 over authenticated HTTPS NDJSON ──
        if self.backend_mode == "quail-modal-http":
            ep = (self.settings.quail_endpoint or "").rstrip("/")
            payload = {
                "query_id": query_id,
                "sql": sql,
                "batch_rows": batch_rows,
                "model": self.settings.quail_model,
                "device": self.settings.quail_device,
                "tables": {
                    name: {
                        "id_col": _table_id_col(tbl),
                        "ipc_b64": _table_to_ipc_b64(tbl),
                    }
                    for name, tbl in tables.items()
                },
            }
            async with httpx.AsyncClient(timeout=None) as http:
                async with http.stream(
                    "POST",
                    f"{ep}/v1/execute",
                    json=payload,
                    headers=self._http_headers(),
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if query_id in self._cancel_flags:
                            return
                        if not line.strip():
                            continue
                        frame = json.loads(line)
                        if frame.get("type") == "error":
                            raise RuntimeError(frame.get("error") or "Quail Modal worker error")
                        raw_rows = frame.get("rows") or []
                        normalized = self._normalize_batch(raw_rows, task_kind, ctx) if raw_rows else []
                        metrics = {
                            "wall_s": round(time.monotonic() - t0, 3),
                            "backend": "quail-modal-http",
                            "model": self.settings.quail_model,
                            "device": self.settings.quail_device,
                            **(frame.get("metrics") or {}),
                        }
                        if normalized or frame.get("type") == "report":
                            yield normalized, metrics
            return

        # ── Mode 3: Real in-process Quail Session on local CUDA GPU ──
        if self.backend_mode == "quail-local":
            import _quail_native
            from quail.catalog import Catalog

            session = self._get_local_session()
            session.catalog = Catalog()
            # Quail exposes the native context through its extension module at runtime.
            session.datafusion = getattr(_quail_native, "DataFusionContext")()
            for name, tbl in tables.items():
                id_col = _table_id_col(tbl) or ""
                await asyncio.to_thread(session.register, name, tbl, id_col=id_col)
            query = await asyncio.to_thread(session.sql, sql)
            reader = await asyncio.to_thread(query.execute_stream, batch_rows=batch_rows)
            while True:
                if query_id in self._cancel_flags:
                    return
                try:
                    batch = await asyncio.to_thread(reader.read_next_batch)
                except StopIteration:
                    break
                raw_rows = batch.to_pylist()
                if not raw_rows:
                    continue
                normalized = self._normalize_batch(raw_rows, task_kind, ctx)
                yield normalized, {
                    "wall_s": round(time.monotonic() - t0, 3),
                    "backend": "quail-local",
                    "model": self.settings.quail_model,
                    "device": self.settings.quail_device,
                }
            return
