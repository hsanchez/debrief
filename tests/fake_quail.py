"""Test-only fake QuailExecutor for exercising orchestration loops on CPU test runners."""

from __future__ import annotations

from typing import Any, AsyncIterator

import pyarrow as pa

from autopsy.quail_exec import QuailExecutor
from autopsy.query_execution import normalize_batch


class FakeQuailExecutor(QuailExecutor):
    """Returns realistic Quail SQL column outputs (`AI.MAP`, `AI.CLASSIFY`, `AI.IF`) in tests."""

    @property
    def backend_mode(self) -> str:
        return "quail-test-fake"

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
        ctx = context or {}
        if task_kind == "open_code":
            raw_rows = []
            for r in ctx.get("rows", []):
                raw_rows.append(
                    {
                        "trace_id": r["trace_id"],
                        "known_code": "other_new_issue",
                        "open_code": "blind_retry_loop | turn 4 | Repeated failing command without fixing stderr.",
                    }
                )
        elif task_kind == "axial_apply":
            active = ctx.get("axial_codes", [])
            raw_rows = []
            for r in ctx.get("rows", []):
                row_out: dict[str, Any] = {"trace_id": r["trace_id"]}
                for idx, ac in enumerate(active):
                    row_out[f"ax_{ac['slug']}"] = idx == 0
                raw_rows.append(row_out)
        elif task_kind == "divergence":
            raw_rows = [
                {
                    "task_id": p["left"].get("task_id", ""),
                    "left_trace_id": p["left"]["trace_id"],
                    "right_trace_id": p["right"]["trace_id"],
                    "divergence_summary": f"Divergence starts at Turn {p['structural_div_turn']}.",
                }
                for p in ctx.get("pairs", [])
            ]
        else:
            return
        yield normalize_batch(raw_rows, task_kind, ctx), {"backend": "quail-test-fake", "wall_s": 0.01}
