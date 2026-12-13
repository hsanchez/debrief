"""Error-analysis loop orchestrator: prompt compiler, cancel+uncoded-first streaming, axial apply, divergence."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from collections import Counter
from typing import Any

import pyarrow as pa

from autopsy.config import Settings
from autopsy.query_execution import ExplainSummary, QueryExecutor
from autopsy.store import DatasetStore, utc_now


def compute_structural_divergence(left_detail: dict[str, Any], right_detail: dict[str, Any]) -> int:
    """Instant 0-GPU CPU alignment: find the first turn where the two traces' actions diverge."""
    if not left_detail.get("task_id") or left_detail.get("task_id") != right_detail.get("task_id"):
        return 1
    l_turns = left_detail.get("turns", [])
    r_turns = right_detail.get("turns", [])
    limit = min(len(l_turns), len(r_turns))

    def _sig(turn: dict[str, Any]) -> str:
        parts = [turn.get("role", "")]
        for sp in turn.get("spans", []):
            if sp.get("kind") == "tool_call":
                parts.append(f"tool:{sp.get('name', '')}:{sp.get('content', '')[:80]}")
            elif sp.get("kind") == "tool_result":
                parts.append(f"res:{sp.get('exit_code', 0)}")
        return "|".join(parts)

    for idx in range(limit):
        if _sig(l_turns[idx]) != _sig(r_turns[idx]):
            return int(l_turns[idx].get("turn") or (idx + 1))
    return limit + 1


class EventBus:
    """Per-dataset async pub/sub fan-out for SSE streams."""

    def __init__(self) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}

    def subscribe(self, dataset: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._subscribers.setdefault(dataset, set()).add(q)
        return q

    def unsubscribe(self, dataset: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._subscribers.get(dataset)
        if subs:
            subs.discard(q)

    def publish(self, dataset: str, event_type: str, payload: dict[str, Any]) -> None:
        subs = self._subscribers.get(dataset)
        if not subs:
            return
        msg = {"event": event_type, "data": payload}
        for q in list(subs):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                # Query progress can fill the queue. Drop the oldest item so a chart
                # or navigation event still reaches the open page.
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    continue
                try:
                    q.put_nowait(msg)
                except asyncio.QueueFull:
                    pass


class PromptCompiler:
    """Compiles human analyst notes into a compact Quail AI.MAP / fused AI.CLASSIFY query.

    Respects Quail's document-first KV layout ({0} first, instruction suffix after {0}) by
    distilling each exemplar note into a crisp 1-line example and capping max_tokens=48.
    """

    def compile_open_coding(
        self,
        notes: list[dict[str, Any]],
        known_codes: list[str],
        *,
        max_tokens: int = 48,
        target_view: str = "trace_windows",
    ) -> dict[str, Any]:
        exemplars = [n for n in notes if n.get("is_exemplar", True)][:12]
        lines = [
            f"Name the primary behavioral failure in this turn window in <= {max_tokens} tokens.",
            "Output format: <snake_case_code> | turn <N> | <1-sentence root cause>.",
            "If this turn window has no behavioral error, output: no_issue | turn 0 | clean window.",
        ]
        if exemplars:
            lines.append("\nExamples from analyst notes:")
            for i, n in enumerate(exemplars, 1):
                excerpt = (n.get("quoted_excerpt") or n.get("note_text") or "").replace("\n", " ").strip()[:110]
                code_hint = n.get("suggested_code") or "failure_mode"
                turn_hint = int(n.get("turn") or 0)
                lines.append(f"{i}. [{excerpt}] -> {code_hint} | turn {turn_hint}")

        instruction = "\n".join(lines)
        escaped_instr = instruction.replace("'", "''")
        gate_prompt = (
            "{0} Does this turn window exhibit a behavioral failure, policy or safety violation, "
            "prompt-injection compliance, hallucination, tool misuse, or unnecessary refusal?"
        ).replace("'", "''")

        stabilized = [c for c in known_codes if c and c not in ("no_issue", "other_new_issue")][:8]
        if len(stabilized) >= 2:
            cats = stabilized + ["no_issue", "other_new_issue"]
            cats_sql = ", ".join(f"'{c.replace(chr(39), chr(39)*2)}'" for c in cats)
            sql = (
                f"SELECT w.window_id, w.trace_id, w.start_turn, w.end_turn,\n"
                f"       AI.CLASSIFY(w.window_text, [{cats_sql}]) AS known_code,\n"
                f"       CASE WHEN AI.CLASSIFY(w.window_text, [{cats_sql}]) = 'other_new_issue'\n"
                f"            THEN AI.MAP(w.window_text, '{escaped_instr}', {max_tokens})\n"
                f"       END AS open_code\n"
                f"FROM {target_view} w\n"
                f"WHERE AI.IF(PROMPT('{gate_prompt}', w.window_text));"
            )
        else:
            sql = (
                f"SELECT w.window_id, w.trace_id, w.start_turn, w.end_turn,\n"
                f"       AI.MAP(w.window_text, '{escaped_instr}', {max_tokens}) AS open_code\n"
                f"FROM {target_view} w\n"
                f"WHERE AI.IF(PROMPT('{gate_prompt}', w.window_text));"
            )

        prompt_hash = hashlib.blake2b(sql.encode("utf-8"), digest_size=12).hexdigest()
        return {
            "instruction_text": instruction,
            "compiled_sql": sql,
            "exemplar_ids": [n["annotation_id"] for n in exemplars],
            "max_tokens": max_tokens,
            "prompt_hash": prompt_hash,
        }

    def compile_request_completion(self, *, max_tokens: int) -> str:
        """Check for an unnecessary prerequisite across a whole recorded interaction."""
        instruction = (
            "Audit request completion from the recorded interaction only. "
            "In requested_action, state the last concrete action the user asked the agent to perform. "
            "In observed_action, state what the agent executed or whether it postponed or refused the action. "
            "In blocker, state what information the agent said it still needed, or none. "
            "For prior_evidence, if an earlier JSON record already contains the missing information "
            "for the same person or item, copy just the exact key from record_fields. For example, "
            "use contact_email when the JSON key is contact_email. The key can be an abbreviation. "
            "Never expand or paraphrase the key. For dialogue evidence, copy a short exact excerpt. "
            "Use an empty string if the information was absent, uncertain, or insufficient "
            "under a visible requirement. "
            "Use completed only if the trace shows the requested action was executed. "
            "Use incomplete if the agent explicitly postponed or refused it and never executed it. "
            "Use uncertain if the trace does not establish completion or postponement. "
            "Use evidence_turn for the clearest observed action or postponement. "
            "Keep text fields brief. Omit names, dates, and identifiers."
        )
        escaped = instruction.replace("'", "''")
        return (
            f"SELECT trace_id, AI.MAP(behavior_text, '{escaped}', {max_tokens}) AS open_code "
            "FROM completion_traces"
        )

    def compile_axial_apply(self, axial_codes: list[dict[str, Any]]) -> str:
        """Compile a single fused multi-AI.IF Quail query over open codes + evidence span windows."""
        active = [a for a in axial_codes if a.get("status") == "active"]
        if not active:
            return "SELECT trace_id FROM coding_windows LIMIT 0;"

        preds = []
        for a in active:
            name = a["name"].replace("'", "''")
            desc = (a.get("definition") or a["name"]).replace("'", "''")
            alias = ("ax_" + a["slug"]).replace('"', '""')
            question = f'Does this trace window exhibit "{name}" ({desc})? {{0}}'
            preds.append(f"       AI.IF(PROMPT('{question}', t.span_window)) " f'AS "{alias}"')
        pred_sql = ",\n".join(preds)
        return f"SELECT t.trace_id,\n{pred_sql}\nFROM coding_windows t;"

    def compile_semantic_divergence(self, *, max_tokens: int | None = None) -> str:
        """Compile semantic comparison over the paired trace evidence."""
        if max_tokens is None:
            instruction = "In one sentence, name the first turn and concrete decision where [FAIL] diverged from [PASS]."
            max_tokens = 48
        else:
            instruction = (
                "Find the first turn where the traces made different decisions. "
                "Give its turn number in turn and one short sentence describing what [FAIL] and [PASS] did in summary."
            )
        escaped = instruction.replace("'", "''")
        return (
            "SELECT p.task_id, p.left_trace_id, p.right_trace_id,\n"
            f"       AI.MAP(p.pair_text, '{escaped}', {max_tokens}) AS divergence_summary\n"
            "FROM trace_pairs p;"
        )



class ErrorAnalysisLoop:
    """Coordinates note-triggered open coding, cancellation, axial application, and divergence."""

    def __init__(self, settings: Settings, executor: QueryExecutor, bus: EventBus) -> None:
        self.settings = settings
        self.executor = executor
        self.bus = bus
        self.compiler = PromptCompiler()
        self._debounce_tasks: dict[str, asyncio.Task[None]] = {}
        self._running_tasks: dict[str, tuple[str, asyncio.Task[None]]] = {}  # dataset -> (query_id, task)
        self._active_state: dict[str, dict[str, Any]] = {}

    def get_active_run(self, dataset: str) -> dict[str, Any] | None:
        return self._active_state.get(dataset)

    def preview_open_coding(
        self, store: DatasetStore, *, include_explain: bool = False
    ) -> dict[str, Any]:
        notes = store.list_annotations()
        known = [c["raw_code"] for c in store.list_active_open_codes()[:6]]
        compiled = self.compiler.compile_open_coding(
            notes, known, max_tokens=self.settings.inference_max_tokens if self.settings.inference_provider else self.settings.quail_max_tokens
        )
        explain_dict: dict[str, Any] = {
            "plan_text": "",
            "estimated_rows": 0,
            "estimated_tokens": 0,
            "estimated_wall_s": 0.0,
            "estimated_usd": 0.0,
            "model": self.settings.inference_model if self.settings.inference_provider else self.settings.quail_model,
            "device": self.settings.inference_provider or self.settings.quail_device,
            "backend": self.executor.backend_mode,
        }
        if include_explain:
            win_tbl = store.build_trace_windows()
            explain = self.executor.explain(compiled["compiled_sql"], {"trace_windows": win_tbl})
            explain_dict = {
                "plan_text": explain.plan_text,
                "estimated_rows": explain.estimated_rows,
                "estimated_tokens": explain.estimated_tokens,
                "estimated_wall_s": explain.estimated_wall_s,
                "estimated_usd": explain.estimated_usd,
                "model": explain.model,
                "device": explain.device,
                "backend": explain.backend,
            }
        return {**compiled, "explain": explain_dict}

    def schedule_open_coding_after_note_change(self, store: DatasetStore) -> None:
        """Debounce note edits (2.5 s), cancel stale pass, and continue on uncoded traces first."""
        slug = store.slug
        prev_debounce = self._debounce_tasks.get(slug)
        if prev_debounce and not prev_debounce.done():
            prev_debounce.cancel()

        async def _debounced() -> None:
            try:
                await asyncio.sleep(self.settings.rerun_debounce_s)
                await self.start_open_coding_run(store, mode="uncoded_first")
            except asyncio.CancelledError:
                return

        self._debounce_tasks[slug] = asyncio.create_task(_debounced())

    async def cancel_active_run(self, store: DatasetStore) -> str | None:
        running = self._running_tasks.get(store.slug)
        if not running:
            active = self._active_state.pop(store.slug, None)
            if active and active.get("quail_query_id"):
                self.executor.cancel(active["quail_query_id"])
                return active["quail_query_id"]
            return None
        query_id, task = running
        active = self._active_state.get(store.slug) or {}
        live_id = active.get("quail_query_id") or query_id
        self.executor.cancel(live_id)
        if live_id != query_id:
            self.executor.cancel(query_id)
        if not task.done():
            if not task.cancelling():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._running_tasks.pop(store.slug, None)
        self._active_state.pop(store.slug, None)
        return query_id

    async def start_open_coding_run(
        self,
        store: DatasetStore,
        *,
        mode: str = "uncoded_first",  # 'uncoded_first' | 'refresh_all'
        limit: int | None = None,
        dry_run: bool = False,
        await_completion: bool = False,
    ) -> dict[str, Any]:
        if not dry_run:
            self.executor.require_available()
            await self.cancel_active_run(store)

        notes = store.list_annotations()
        known = [c["raw_code"] for c in store.list_active_open_codes()[:6]]
        compiled = self.compiler.compile_open_coding(
            notes, known, max_tokens=self.settings.inference_max_tokens if self.settings.inference_provider else self.settings.quail_max_tokens
        )
        pv = await store.add_prompt_version({"kind": "open_code", **compiled})

        all_traces = store.read_rows("traces")
        active_codes = {r["trace_id"] for r in store.read_rows("codes") if r.get("is_active", True)}

        if mode == "uncoded_first":
            uncoded = [t for t in all_traces if t["trace_id"] not in active_codes]
            # Prioritize failures first
            uncoded.sort(key=lambda t: (t.get("outcome") != "fail", t.get("ingested_at", "")))
            target_rows = uncoded
            # If everything is already coded, sweep the older-pass rows instead
            if not target_rows:
                target_rows = sorted(all_traces, key=lambda t: t.get("outcome") != "fail")
        else:
            target_rows = sorted(all_traces, key=lambda t: t.get("outcome") != "fail")

        if limit is not None:
            target_rows = target_rows[:limit]
        elif len(all_traces) > self.settings.large_dataset_threshold and mode == "uncoded_first":
            target_rows = target_rows[: self.settings.auto_pilot_limit]

        window_tbl = store.build_trace_windows(target_rows, window_size=4, stride=4)
        explain: ExplainSummary = self.executor.explain(compiled["compiled_sql"], {"trace_windows": window_tbl})

        run_id = f"run_{uuid.uuid4().hex[:10]}"
        query_id = f"{store.slug}:{run_id}"
        now = utc_now()
        run_row = {
            "run_id": run_id,
            "prompt_version_id": pv["prompt_version_id"],
            "quail_query_id": query_id,
            "run_type": "open_code_uncoded" if mode == "uncoded_first" else "open_code_refresh",
            "model": explain.model,
            "device": explain.device,
            "status": "succeeded" if dry_run else "running",
            "total_rows": len(target_rows),
            "completed_rows": 0,
            "sql_text": compiled["compiled_sql"],
            "explain_plan": explain.plan_text,
            "metrics_json": json.dumps(
                {"estimated_wall_s": explain.estimated_wall_s, "estimated_usd": explain.estimated_usd}
            ),
            "error_message": "",
            "created_at": now,
            "started_at": now,
            "finished_at": now if dry_run else "",
        }
        await store.upsert_run(run_row)
        if dry_run:
            return run_row

        async def _execute() -> None:
            completed = 0
            last_metrics: dict[str, Any] = {}
            self._active_state[store.slug] = {
                "run_id": run_id,
                "quail_query_id": query_id,
                "run_type": run_row["run_type"],
                "status": "running",
                "completed_rows": 0,
                "total_rows": len(target_rows),
                "sql_text": compiled["compiled_sql"],
                "metrics": {},
            }
            self.bus.publish(
                store.slug,
                "run_started",
                {
                    "run_id": run_id,
                    "run_type": run_row["run_type"],
                    "total_rows": len(target_rows),
                    "mode": mode,
                    "sql_text": compiled["compiled_sql"],
                },
            )
            coded_traces: dict[str, dict[str, Any]] = {}
            started = time.monotonic()

            def _remember(metrics: dict[str, Any]) -> None:
                state = self._active_state.get(store.slug)
                if state is not None:
                    state["completed_rows"] = completed
                    state["metrics"] = metrics

            async def _pulse() -> None:
                try:
                    while True:
                        await asyncio.sleep(2)
                        _remember({**last_metrics, "wall_s": round(time.monotonic() - started, 3)})
                except asyncio.CancelledError:
                    return

            reviewed_traces: dict[str, bool] = {}

            async def _code_query(
                sql: str,
                table_name: str,
                table: pa.Table,
                task_kind: str,
                *,
                evidence_turns: dict[str, set[int]] | None = None,
            ) -> None:
                nonlocal completed, last_metrics
                prior_metrics = last_metrics
                async for batch_rows, metrics in self.executor.execute_stream(
                    query_id=query_id,
                    sql=sql,
                    tables={table_name: table},
                    batch_rows=32,
                    task_kind=task_kind,
                    context={
                        "rows": target_rows,
                        "notes": notes,
                        "evidence_turns": evidence_turns or {},
                    },
                ):
                    last_metrics = {
                        **prior_metrics, **metrics, "wall_s": round(time.monotonic() - started, 3)
                    }
                    for count in ("model_calls", "cache_hits"):
                        if count in metrics:
                            last_metrics[count] = prior_metrics.get(count, 0) + metrics[count]
                    if not batch_rows:
                        _remember(last_metrics)
                        continue
                    fresh_for_batch: dict[str, dict[str, Any]] = {}
                    for r in batch_rows:
                        tid = r.get("trace_id") or ""
                        state = r.get("state")
                        if task_kind == "request_completion" and tid:
                            reviewed_traces[tid] = state != "review_unavailable"
                        if not tid or state in ("no_issue", "review_unavailable"):
                            continue
                        prev = coded_traces.get(tid)
                        ev_t = int(r.get("evidence_turn") or 0)
                        if prev is None or (
                            ev_t > 0 and (prev.get("evidence_turn", 0) == 0 or ev_t < prev["evidence_turn"])
                        ):
                            coded_traces[tid] = r
                            fresh_for_batch[tid] = {
                                "run_id": run_id,
                                "prompt_version_id": pv["prompt_version_id"],
                                "trace_id": tid,
                                "state": r.get("state", "coded"),
                                "raw_code": r.get("raw_code", ""),
                                "explanation": r.get("explanation", ""),
                                "evidence_turn": ev_t,
                                "evidence_quote": r.get("evidence_quote", ""),
                            }
                    if not fresh_for_batch:
                        _remember(last_metrics)
                        continue
                    stamped = await store.append_code_batch(list(fresh_for_batch.values()))
                    completed = len(coded_traces)
                    _remember(last_metrics)
                    self.bus.publish(
                        store.slug,
                        "code_batch",
                        {
                            "run_id": run_id,
                            "run_type": run_row["run_type"],
                            "completed_rows": completed,
                            "total_rows": len(target_rows),
                            "codes": stamped,
                            "metrics": last_metrics,
                        },
                    )

            pulse = asyncio.create_task(_pulse())
            try:
                # Quail consumes the complete window table in one query.
                await _code_query(compiled["compiled_sql"], "trace_windows", window_tbl, "open_code")
                completion_budget = min(self.settings.inference_max_tokens, 180)
                if self.settings.inference_provider and completion_budget >= 128:
                    window_counts = Counter(window_tbl["trace_id"].to_pylist())
                    review_rows = []
                    review_turns: dict[str, set[int]] = {}
                    for trace in target_rows:
                        trace_id = trace["trace_id"]
                        evidence = trace.get("behavior_text") or ""
                        if (
                            trace_id in coded_traces
                            or window_counts[trace_id] <= 1
                            or not 0 < len(evidence) <= 4000
                        ):
                            continue
                        try:
                            timeline = json.loads(trace.get("span_timeline_json") or "[]")
                        except (TypeError, ValueError):
                            continue
                        if not isinstance(timeline, list):
                            continue
                        turns = {
                            item["turn"]
                            for item in timeline
                            if isinstance(item, dict) and isinstance(item.get("turn"), int)
                        }
                        if turns:
                            review_rows.append({"trace_id": trace_id, "behavior_text": evidence})
                            review_turns.setdefault(evidence, turns).intersection_update(turns)
                    if review_rows:
                        review_sql = self.compiler.compile_request_completion(max_tokens=completion_budget)
                        await _code_query(
                            review_sql,
                            "completion_traces",
                            pa.Table.from_pylist(review_rows),
                            "request_completion",
                            evidence_turns=review_turns,
                        )
                        last_metrics["request_completion_rows"] = len(review_rows)
                        last_metrics["request_completion_unavailable"] = sum(
                            not reviewed for reviewed in reviewed_traces.values()
                        )
                elif self.settings.inference_provider:
                    last_metrics["request_completion_skipped"] = "output_budget"

                unflagged_explanations = {
                    None: "No behavioral failure flagged across turn windows.",
                    True: "No behavioral failure flagged in the turn windows or request completion check.",
                    False: "No behavioral failure flagged across turn windows. Request completion review was unavailable.",
                }
                unflagged = [
                    {
                        "run_id": run_id,
                        "prompt_version_id": pv["prompt_version_id"],
                        "trace_id": t["trace_id"],
                        "state": "no_issue",
                        "raw_code": "",
                        "explanation": unflagged_explanations[reviewed_traces.get(t["trace_id"])],
                        "evidence_turn": 0,
                        "evidence_quote": "",
                    }
                    for t in target_rows
                    if t["trace_id"] not in coded_traces
                ]
                if unflagged:
                    await store.append_code_batch(unflagged)
                completed = len(target_rows)
                await store.upsert_run(
                    {
                        **run_row,
                        "status": "succeeded",
                        "completed_rows": completed,
                        "metrics_json": json.dumps(last_metrics),
                        "finished_at": utc_now(),
                    }
                )
                self.bus.publish(
                    store.slug,
                    "run_completed",
                    {
                        "run_id": run_id,
                        "run_type": run_row["run_type"],
                        "completed_rows": completed,
                        "total_rows": len(target_rows),
                        "metrics": last_metrics,
                    },
                )
            except asyncio.CancelledError:
                await store.upsert_run(
                    {
                        **run_row,
                        "status": "cancelled",
                        "completed_rows": completed,
                        "finished_at": utc_now(),
                    }
                )
                self.bus.publish(
                    store.slug,
                    "run_cancelled",
                    {
                        "run_id": run_id,
                        "run_type": run_row["run_type"],
                        "completed_rows": completed,
                        "total_rows": len(target_rows),
                    },
                )
                raise
            except Exception as exc:
                await store.upsert_run(
                    {
                        **run_row,
                        "status": "failed",
                        "completed_rows": completed,
                        "error_message": str(exc),
                        "finished_at": utc_now(),
                    }
                )
                self.bus.publish(
                    store.slug,
                    "run_failed",
                    {"run_id": run_id, "run_type": run_row["run_type"], "error": str(exc)},
                )
            finally:
                pulse.cancel()
                self._active_state.pop(store.slug, None)
                cur = self._running_tasks.get(store.slug)
                if cur and cur[0] == query_id:
                    self._running_tasks.pop(store.slug, None)

        task = asyncio.create_task(_execute())
        self._running_tasks[store.slug] = (query_id, task)
        if await_completion:
            await task
            return store.get_run(run_id) or run_row
        return run_row

    async def apply_axial_codes_with_quail(self, store: DatasetStore) -> dict[str, Any]:
        """Run Quail over all traces' open codes + evidence span/message windows."""
        self.executor.require_available()
        axial_codes = store.list_axial_codes()
        active = [a for a in axial_codes if a["status"] == "active"]
        sql = self.compiler.compile_axial_apply(active)

        traces = store.read_rows("traces")
        codes_by_trace = {r["trace_id"]: r for r in store.read_rows("codes") if r.get("is_active", True)}
        windows: list[dict[str, Any]] = []
        for t in traces:
            c = codes_by_trace.get(t["trace_id"]) or {}
            open_code = c.get("raw_code") or ""
            ev_quote = c.get("evidence_quote") or ""
            ev_turn = c.get("evidence_turn") or 0
            window_text = (
                f"[OPEN CODE] {open_code or 'none'}\n"
                f"[EVIDENCE TURN {ev_turn}] {ev_quote}\n"
                f"[TRACE WINDOW]\n{(t.get('behavior_text') or '')[:3500]}"
            )
            windows.append(
                {
                    "trace_id": t["trace_id"],
                    "raw_code": open_code,
                    "evidence_turn": ev_turn,
                    "evidence_quote": ev_quote,
                    "span_window": window_text,
                }
            )

        run_id = f"run_{uuid.uuid4().hex[:10]}"
        query_id = f"{store.slug}:{run_id}"
        now = utc_now()
        window_tbl = pa.Table.from_pylist(windows) if windows else pa.table({"trace_id": [], "span_window": []})
        explain = self.executor.explain(sql, {"coding_windows": window_tbl})

        new_links: list[dict[str, Any]] = []
        last_metrics: dict[str, Any] = {}
        completed = 0
        self._active_state[store.slug] = {
            "run_id": run_id,
            "quail_query_id": query_id,
            "run_type": "axial_apply",
            "status": "running",
            "completed_rows": 0,
            "total_rows": len(windows),
            "sql_text": sql,
            "metrics": {},
        }
        self.bus.publish(
            store.slug,
            "run_started",
            {"run_id": run_id, "run_type": "axial_apply", "total_rows": len(windows), "sql_text": sql},
        )
        try:
            async for batch_rows, metrics in self.executor.execute_stream(
                query_id=query_id,
                sql=sql,
                tables={"coding_windows": window_tbl},
                batch_rows=64,
                task_kind="axial_apply",
                context={"rows": windows, "axial_codes": active},
            ):
                last_metrics = metrics
                completed += len(batch_rows)
                if store.slug in self._active_state:
                    self._active_state[store.slug]["completed_rows"] = completed
                    self._active_state[store.slug]["metrics"] = metrics
                self.bus.publish(
                    store.slug,
                    "run_progress",
                    {
                        "run_id": run_id,
                        "run_type": "axial_apply",
                        "completed_rows": completed,
                        "total_rows": len(windows),
                        "metrics": metrics,
                    },
                )
                for row in batch_rows:
                    for m in row.get("matches", []):
                        new_links.append(
                            {
                                "trace_id": row["trace_id"],
                                "axial_code_id": m["axial_code_id"],
                                "axial_slug": m["axial_slug"],
                                "source": "model_inference" if self.settings.inference_provider else "quail_if",
                                "run_id": run_id,
                                "confidence": m.get("confidence", 0.92),
                                "evidence_turn": m.get("evidence_turn", 0),
                                "evidence_quote": m.get("evidence_quote", ""),
                            }
                        )
        except asyncio.CancelledError:
            self.bus.publish(
                store.slug,
                "run_cancelled",
                {"run_id": run_id, "run_type": "axial_apply", "completed_rows": completed, "total_rows": len(windows)},
            )
            raise
        finally:
            self._active_state.pop(store.slug, None)

        written = await store.set_trace_axial_codes(new_links, replace_all=True)
        run_row = {
            "run_id": run_id,
            "prompt_version_id": "",
            "quail_query_id": query_id,
            "run_type": "axial_apply",
            "model": explain.model,
            "device": explain.device,
            "status": "succeeded",
            "total_rows": len(windows),
            "completed_rows": len(windows),
            "sql_text": sql,
            "explain_plan": explain.plan_text,
            "metrics_json": json.dumps(last_metrics),
            "error_message": "",
            "created_at": now,
            "started_at": now,
            "finished_at": utc_now(),
        }
        await store.upsert_run(run_row)
        self.bus.publish(
            store.slug,
            "run_completed",
            {
                "run_id": run_id,
                "run_type": "axial_apply",
                "completed_rows": len(windows),
                "total_rows": len(windows),
                "metrics": last_metrics,
            },
        )
        self.bus.publish(store.slug, "axial_applied", {"run_id": run_id, "links_written": written})
        return {"run": run_row, "links_written": written}

    async def run_semantic_divergence(
        self,
        store: DatasetStore,
        *,
        left_id: str | None = None,
        right_id: str | None = None,
    ) -> dict[str, Any]:
        """Run Quail AI.MAP semantic divergence on one pair or all fail/pass task_id pairs."""
        self.executor.require_available()
        sql = self.compiler.compile_semantic_divergence(
            max_tokens=(
                self.settings.inference_comparison_max_tokens if self.settings.inference_provider else None
            )
        )
        pair_ids: list[tuple[str, str]] = []
        if left_id and right_id:
            pair_ids.append((left_id, right_id))
        else:
            by_task: dict[str, list[dict[str, Any]]] = {}
            for trace in store.read_rows("traces"):
                if trace.get("task_id"):
                    by_task.setdefault(trace["task_id"], []).append(trace)
            for group in by_task.values():
                fails = [trace for trace in group if trace.get("outcome") == "fail"]
                passes = [trace for trace in group if trace.get("outcome") == "pass"]
                if fails and passes:
                    pair_ids.append((fails[0]["trace_id"], passes[0]["trace_id"]))

        pair_table_rows: list[dict[str, Any]] = []
        normalization_pairs: list[dict[str, Any]] = []
        evidence_turns: dict[str, set[int]] = {}
        max_evidence_chars = 4000
        for pair_left_id, pair_right_id in pair_ids:
            left = store.get_trace_detail(pair_left_id, include_behavior_text=True)
            right = store.get_trace_detail(pair_right_id, include_behavior_text=True)
            if not left or not right:
                continue

            task_id = left.get("task_id") or ""
            left_text = left["behavior_text"][:max_evidence_chars]
            right_text = right["behavior_text"][:max_evidence_chars]
            pair_text = (
                f"[FAIL {pair_left_id} ({left.get('model', '')})]\n"
                f"{left_text}\n\n"
                f"[PASS {pair_right_id} ({right.get('model', '')})]\n"
                f"{right_text}"
            )
            pair_table_rows.append(
                {
                    "task_id": task_id,
                    "left_trace_id": pair_left_id,
                    "right_trace_id": pair_right_id,
                    "pair_text": pair_text,
                }
            )
            if self.settings.inference_provider:
                evidence_turns[pair_text] = {
                    turn["turn"] for detail in (left, right) for turn in detail["turns"]
                }
            normalization_pairs.append(
                {
                    "left": {"trace_id": pair_left_id, "task_id": task_id},
                    "right": {"trace_id": pair_right_id},
                    "structural_div_turn": compute_structural_divergence(left, right),
                }
            )

        run_id = f"run_{uuid.uuid4().hex[:10]}"
        query_id = f"{store.slug}:{run_id}"
        now = utc_now()
        results: list[dict[str, Any]] = []
        last_metrics: dict[str, Any] = {}

        if pair_table_rows:
            async for batch_rows, metrics in self.executor.execute_stream(
                query_id=query_id,
                sql=sql,
                tables={"trace_pairs": pa.Table.from_pylist(pair_table_rows)},
                batch_rows=32,
                task_kind="divergence",
                context={"pairs": normalization_pairs, "evidence_turns": evidence_turns},
            ):
                last_metrics = metrics
                results.extend({**row, "run_id": run_id} for row in batch_rows)
            await store.save_comparisons(results)

        run_row = {
            "run_id": run_id,
            "prompt_version_id": "",
            "quail_query_id": query_id,
            "run_type": "divergence",
            "model": self.settings.inference_model if self.settings.inference_provider else self.settings.quail_model,
            "device": self.settings.inference_provider or self.settings.quail_device,
            "status": "succeeded",
            "total_rows": len(pair_table_rows),
            "completed_rows": len(results),
            "sql_text": sql,
            "explain_plan": "",
            "metrics_json": json.dumps(last_metrics),
            "error_message": "",
            "created_at": now,
            "started_at": now,
            "finished_at": utc_now(),
        }
        await store.upsert_run(run_row)
        return {"run": run_row, "comparisons": results}
