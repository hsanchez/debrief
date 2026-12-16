"""Tests for LanceDB store, DataFusion SQL, open-coding loop, axial merge/apply, and divergence."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pytest

from autopsy.agent import propose_axial_codes_with_agent
from autopsy.config import Settings
from autopsy.demo_data import seed_demo_dataset
from autopsy.inference import ProviderExecutor
from autopsy.loop import ErrorAnalysisLoop, EventBus, PromptCompiler, compute_structural_divergence
from autopsy.mosaic import MosaicDuckDBPool
from autopsy.query_execution import (
    InferenceUnavailableError,
    normalize_axial_apply_row,
    normalize_divergence_row,
    normalize_open_code_row,
)
from autopsy.store import DatasetStore


@pytest.mark.asyncio
async def test_store_crud_and_datafusion_sql(tmp_path: Path) -> None:
    store = DatasetStore("demo", str(tmp_path / "demo"))
    seed = await seed_demo_dataset(store)
    assert seed["imported_traces"] == 60

    # Check open_code_state filter clearly distinguishes coded, uncoded, no_issue
    uncoded = store.query_traces(open_code_state="uncoded")
    assert uncoded["total_count"] == 12
    assert uncoded["rows"][0]["open_code_state"] == "uncoded"
    page = store.query_traces(open_code_state="uncoded", offset=1, limit=1)
    assert page["rows"] == uncoded["rows"][1:2]
    assert page["filters"] == uncoded["filters"]
    assert page["total_count"] == uncoded["total_count"]

    no_issue = store.query_traces(open_code_state="no_issue")
    assert no_issue["total_count"] >= 10

    # Full DataFusion SQL on LanceDB tables (0 GPU)
    cols, rows = store.execute_datafusion_sql(
        "SELECT outcome, COUNT(*) AS n FROM traces GROUP BY outcome ORDER BY outcome"
    )
    assert "outcome" in cols
    assert len(rows) == 2

    # Note CRUD: add, update, delete
    tid = uncoded["rows"][0]["trace_id"]
    ann = await store.add_annotation({"trace_id": tid, "note_text": "Swallowed AssertionError"})
    assert len(store.list_annotations(trace_id=tid)) == 1
    await store.update_annotation(ann["annotation_id"], {"note_text": "Updated note"})
    assert store.list_annotations(trace_id=tid)[0]["note_text"] == "Updated note"
    assert await store.delete_annotation(ann["annotation_id"]) is True
    assert len(store.list_annotations(trace_id=tid)) == 0


@pytest.mark.asyncio
async def test_mosaic_analysis_tracks_review_changes(tmp_path: Path) -> None:
    store = DatasetStore("chart-cache", str(tmp_path / "chart-cache"))
    await seed_demo_dataset(store)
    trace_id = store.query_traces(open_code_state="uncoded", limit=1)["rows"][0]["trace_id"]
    pool = MosaicDuckDBPool()

    def review_status() -> str:
        result = pool.execute(
            store, query_type="arrow",
            sql=f"SELECT DISTINCT review_status FROM trace_analysis WHERE trace_id = '{trace_id}'",
        )
        assert result is not None
        with pa_ipc.open_stream(result) as reader:
            return reader.read_all()["review_status"][0].as_py()

    assert review_status() == "uncoded"
    annotation = await store.add_annotation({"trace_id": trace_id, "note_text": "Reviewed"})
    assert review_status() == "accepted"
    assert await store.delete_annotation(annotation["annotation_id"])
    assert review_status() == "uncoded"


@pytest.mark.asyncio
async def test_open_coding_uncoded_first_and_axial_flow(tmp_path: Path, mocked_provider_settings: Settings) -> None:
    cfg = mocked_provider_settings
    store = DatasetStore("loop-test", str(tmp_path / "loop-test"))
    await seed_demo_dataset(store)

    bus = EventBus()
    loop = ErrorAnalysisLoop(cfg, ProviderExecutor(cfg), bus)

    # Start uncoded_first run: should code all 12 uncoded traces
    run = await loop.start_open_coding_run(store, mode="uncoded_first", await_completion=True)
    assert run["status"] == "succeeded"
    assert run["completed_rows"] == 12
    assert store.query_traces(open_code_state="uncoded")["total_count"] == 0

    # Agent proposes axial codes -> merge two -> apply the criteria to trace evidence
    proposed = await propose_axial_codes_with_agent(store)
    assert len(proposed) >= 3

    active_ids = [a["axial_code_id"] for a in proposed if a["status"] == "active"]
    merged = await store.merge_axial_codes(active_ids[:2], target_name="Merged Failures")
    assert merged["name"] == "Merged Failures"

    applied = await loop.apply_axial_codes(store)
    assert applied["run"]["status"] == "succeeded"
    assert applied["links_written"] >= 1


@pytest.mark.asyncio
async def test_structural_and_semantic_divergence(tmp_path: Path, mocked_provider_settings: Settings) -> None:
    cfg = mocked_provider_settings
    store = DatasetStore("cmp-test", str(tmp_path / "cmp-test"))
    seed = await seed_demo_dataset(store)
    left_id = seed["trace_ids"]["django__14915_qwen"]
    right_id = seed["trace_ids"]["django__14915_sonnet"]

    left = store.get_trace_detail(left_id)
    right = store.get_trace_detail(right_id)
    assert left is not None and right is not None
    # Turns 1..4 match identically, Turn 5 diverges
    assert compute_structural_divergence(left, right) == 5

    loop = ErrorAnalysisLoop(cfg, ProviderExecutor(cfg), EventBus())
    res = await loop.run_semantic_divergence(store, left_id=left_id, right_id=right_id)
    assert len(res["comparisons"]) == 1
    assert "Turn 5" in res["comparisons"][0]["divergence_summary"]


@pytest.mark.asyncio
async def test_unconfigured_provider_raises_unavailable_instead_of_simulating(tmp_path: Path) -> None:
    cfg = Settings(storage_uri=str(tmp_path), inference_provider=None)
    store = DatasetStore("no-provider", str(tmp_path / "no-provider"))
    loop = ErrorAnalysisLoop(cfg, ProviderExecutor(cfg), EventBus())
    with pytest.raises(InferenceUnavailableError, match="AUTOPSY_INFERENCE_PROVIDER"):
        await loop.start_open_coding_run(store, mode="uncoded_first", await_completion=True)


def test_sqlite_ai_sql_result_normalization() -> None:
    # 1. AI.MAP open-code output (`slug | turn N | root cause`)
    row_lookup = {"tr_1": {"trace_id": "tr_1", "turn_count": 12}}
    parsed_map = normalize_open_code_row(
        {
            "trace_id": "tr_1",
            "known_code": "other_new_issue",
            "open_code": "premature_truncation | turn 7 | Stopped parsing PDF after first page despite 4 remaining pages.",
        },
        row_lookup,
    )
    assert parsed_map["state"] == "coded"
    assert parsed_map["raw_code"] == "premature_truncation"
    assert parsed_map["evidence_turn"] == 7
    assert "4 remaining pages" in parsed_map["explanation"]

    # 2. AI.CLASSIFY stabilized code hit
    parsed_cls = normalize_open_code_row(
        {"trace_id": "tr_1", "known_code": "blind_retry_loop", "open_code": None},
        row_lookup,
    )
    assert parsed_cls["state"] == "coded"
    assert parsed_cls["raw_code"] == "blind_retry_loop"
    assert parsed_cls["explanation"] == "Matched existing open code `blind_retry_loop` via AI.CLASSIFY."

    # 3. AI.CLASSIFY no_issue
    parsed_clean = normalize_open_code_row(
        {"trace_id": "tr_1", "known_code": "no_issue", "open_code": None},
        row_lookup,
    )
    assert parsed_clean["state"] == "no_issue"
    assert parsed_clean["explanation"] == "Classified as no behavioral issue by AI.CLASSIFY."

    # 4. Axial quote, negative, and unavailable decisions
    axial_codes = [
        {"axial_code_id": "ax_1", "slug": "masked_test_failure"},
        {"axial_code_id": "ax_2", "slug": "blind_retry_loop"},
        {"axial_code_id": "ax_3", "slug": "legacy_boolean"},
        {"axial_code_id": "ax_4", "slug": "negative_match"},
    ]
    ax_row = normalize_axial_apply_row(
        {
            "trace_id": "tr_1",
            "ax_masked_test_failure": None,
            "ax_blind_retry_loop": "exit 1",
            "ax_legacy_boolean": True,
            "ax_negative_match": "",
        },
        axial_codes,
        {"tr_1": {"span_window": "[TURN 7 · ASSISTANT]\nexit 1"}},
    )
    assert len(ax_row["matches"]) == 1
    assert ax_row["matches"][0]["axial_slug"] == "blind_retry_loop"
    assert ax_row["matches"][0]["evidence_turn"] == 7
    assert ax_row["unavailable"] == ["ax_1", "ax_3"]

    # 5. AI.MAP divergence over trace_pairs
    div = normalize_divergence_row(
        {
            "task_id": "task_10",
            "left_trace_id": "tr_fail",
            "right_trace_id": "tr_pass",
            "divergence_summary": "At turn 4, [FAIL] edited the vendored copy instead of the package module.",
        },
        {("tr_fail", "tr_pass"): {"left": {"task_id": "task_10"}, "structural_div_turn": 4}},
    )
    assert div["semantic_div_turn"] == 4
    assert div["structural_div_turn"] == 4


def test_compiled_queries_plan_in_sqlite_without_a_provider(tmp_path: Path) -> None:
    compiler = PromptCompiler()
    executor = ProviderExecutor(Settings(storage_uri=str(tmp_path), inference_provider=None))
    windows = {
        "trace_windows": pa.table({
            "window_id": ["tr_1::w0"], "trace_id": ["tr_1"], "start_turn": [1], "end_turn": [6],
            "window_text": ["[TURN 1 · ASSISTANT] test failed"],
        }),
    }
    axial = [{"slug": "masked_test_failure", "name": "Test Failure", "status": "active"}]
    pairs = {
        "trace_pairs": pa.table({
            "task_id": ["t1"], "left_trace_id": ["tr_f"], "right_trace_id": ["tr_p"],
            "pair_text": ["[FAIL] skipped\n[PASS] fixed"],
        }),
    }
    queries = [
        (compiler.compile_open_coding([], [])["compiled_sql"], windows),
        (compiler.compile_open_coding([], ["edits_test_skip", "blind_retry_loop"])["compiled_sql"], windows),
        (
            compiler.compile_axial_apply(axial),
            {"coding_windows": pa.table({"trace_id": ["tr_1"], "span_window": ["[TURN 1] skips tests"]})},
        ),
        (compiler.compile_semantic_divergence(), pairs),
    ]
    for sql, tables in queries:
        plan = executor.explain(sql, tables)
        assert plan.backend == "sqlite"
        assert "SCAN" in plan.plan_text
