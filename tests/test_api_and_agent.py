"""End-to-end FastAPI tests: Datasette URLs (.json/.csv/.jsonl/.parquet), Compare, Axial Codes, Agent."""

import asyncio
import io
import zipfile
from pathlib import Path
from threading import Barrier, Event
from typing import Any, Literal

import httpx
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pytest
from fastapi.testclient import TestClient
from filelock import FileLock
from filelock import Timeout as FileLockTimeout
from lancedb.table import Table

from debrief import store as storage
from debrief.config import Settings
from debrief.importers import import_text_into_store
from debrief.mosaic import MosaicDuckDBPool
from debrief.server import create_app
from debrief.store import DatasetStore


def test_datasette_endpoints_and_agent_panel(tmp_path: Path) -> None:
  app = create_app(Settings(storage_uri=str(tmp_path), inference_provider=None))
  client = TestClient(app)

  # Seed demo dataset
  r = client.post("/api/v1/datasets/swe-bench-qwen/seed-demo")
  assert r.status_code == 200
  tids = r.json()["trace_ids"]

  # Datasets list
  assert client.get("/d.json").status_code == 200

  # Traces in all 4 Datasette formats
  rj = client.get("/d/swe-bench-qwen/traces.json?outcome=fail")
  assert rj.status_code == 200
  assert rj.json()["total_count"] >= 30

  rcsv = client.get("/d/swe-bench-qwen/traces.csv?outcome=fail")
  assert rcsv.status_code == 200
  assert "trace_id" in rcsv.text

  rjsonl = client.get("/d/swe-bench-qwen/traces.jsonl")
  assert rjsonl.status_code == 200
  assert len(rjsonl.text.strip().splitlines()) == 60

  rparq = client.get("/d/swe-bench-qwen/traces.parquet")
  assert rparq.status_code == 200
  assert rparq.content[:4] == b"PAR1"

  # Full trace detail + note add/delete
  qwen_id = tids["django__14915_qwen"]
  sonnet_id = tids["django__14915_sonnet"]
  det = client.get(f"/d/swe-bench-qwen/traces/{qwen_id}.json").json()
  assert len(det["turns"]) == 8
  assert [t["turn"] for t in det["turns"]] == [1, 2, 3, 4, 5, 6, 7, 8]

  add_note = client.post(
    "/api/v1/datasets/swe-bench-qwen/annotations",
    json={"trace_id": qwen_id, "note_text": "Skipped test at turn 6", "trigger_rerun": False},
  )
  assert add_note.status_code == 200
  ann_id = add_note.json()["annotation_id"]
  del_note = client.delete(f"/api/v1/datasets/swe-bench-qwen/annotations/{ann_id}")
  assert del_note.status_code == 200

  # Compare endpoint
  cmp = client.get(f"/d/swe-bench-qwen/compare/{qwen_id}/{sonnet_id}.json")
  assert cmp.status_code == 200
  assert cmp.json()["structural_div_turn"] == 5
  assert cmp.json()["semantic_divergence"] is not None

  # Unified DataFusion SQL endpoint
  sql_r = client.get(
    "/d/swe-bench-qwen/sql.json", params={"sql": "SELECT COUNT(*) AS c FROM traces"}
  )
  assert sql_r.status_code == 200
  assert sql_r.json()["rows"][0]["c"] == 60

  # Agent status + honest response when local `claude` CLI is not present, plus Dashboard pin/unpin & UI focus
  st_r = client.get("/api/v1/agent/status")
  assert st_r.status_code == 200
  assert "claude_cli_available" in st_r.json()

  focus_r = client.post(
    "/api/v1/datasets/swe-bench-qwen/ui/focus",
    json={"tab": "traces", "axial_code": "masked_test_failure"},
  )
  assert focus_r.status_code == 200
  assert focus_r.json()["pushed"] is True

  # Pin & unpin a chart on the Dashboard
  charts_r = client.get("/d/swe-bench-qwen/charts.json")
  assert charts_r.status_code == 200
  spec = charts_r.json()["charts"]["model-breakdown"]["mosaic_spec"]

  pin_r = client.post(
    "/api/v1/datasets/swe-bench-qwen/charts/pin",
    json={"title": "Failure Breakdown", "sql": "SELECT 1", "mosaic_spec": spec},
  )
  assert pin_r.status_code == 200
  pinned_slug = pin_r.json()["slug"]
  dash = client.get("/d/swe-bench-qwen/dashboard.json").json()
  assert any(c["slug"] == pinned_slug for c in dash["pinned_charts"])
  assert client.delete(f"/api/v1/datasets/swe-bench-qwen/charts/{pinned_slug}").status_code == 200

  mosaic_r = client.post(
    "/api/v1/datasets/swe-bench-qwen/mosaic",
    json={
      "type": "arrow",
      "sql": "SELECT axial_code, COUNT(*) AS n FROM trace_analysis GROUP BY axial_code",
    },
  )
  assert mosaic_r.status_code == 200
  assert mosaic_r.headers["content-type"].startswith("application/vnd.apache.arrow.stream")
  with pa_ipc.open_stream(mosaic_r.content) as reader:
    tbl = reader.read_all()
  assert tbl.num_rows >= 3

  # Human view counter + open-code review (accept single + bulk accept by raw_code)
  vw = client.post(f"/api/v1/datasets/swe-bench-qwen/traces/{qwen_id}/view")
  assert vw.status_code == 200
  assert vw.json()["human_views"] == 1

  det_after = client.get(f"/d/swe-bench-qwen/traces/{qwen_id}.json").json()
  assert det_after["human_views"] == 1
  assert det_after["ai_review_count"] >= 1

  bulk_acc = client.post(
    "/api/v1/datasets/swe-bench-qwen/codes/review",
    json={"raw_code": "blind_retry_loop", "status": "accepted"},
  )
  assert bulk_acc.status_code == 200
  assert bulk_acc.json()["updated"] >= 1

  acc_traces = client.get("/d/swe-bench-qwen/traces.json?review_status=accepted").json()
  assert acc_traces["total_count"] >= bulk_acc.json()["updated"]

  health = client.get("/api/health").json()
  assert health["backend"] == "datafusion"
  assert health["inference_provider"] is None
  assert health["inference_ready"] is False

  literal = client.get("/d/swe-bench-qwen/sql.json", params={"sql": "SELECT 'AI.IF()' AS literal"})
  assert literal.json()["engine"] == "datafusion"
  assert literal.json()["rows"] == [{"literal": "AI.IF()"}]

  ai_query = {"sql": "SELECT AI . IF('Check this trace') AS matched"}
  explained = client.get("/d/swe-bench-qwen/sql.json", params={**ai_query, "dry_run": True})
  assert explained.json()["engine"] == "sqlite"
  assert client.get("/d/swe-bench-qwen/sql.json", params=ai_query).status_code == 503

  unavailable = client.post(
    "/api/v1/datasets/swe-bench-qwen/runs", json={"run_type": "open_code_uncoded"}
  )
  assert unavailable.status_code == 503
  assert "DEBRIEF_INFERENCE_PROVIDER" in unavailable.json()["detail"]
  assert client.get("/api/v1/quail/status").status_code == 404


_TRACE_PAYLOAD = b'{"id":"same-trace","messages":[{"role":"user","content":"Hello"}]}\n'


async def test_trace_import_keeps_api_responsive(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  app = create_app(Settings(storage_uri=str(tmp_path), inference_provider=None))
  started = asyncio.Event()
  release = Event()
  loop = asyncio.get_running_loop()
  events = app.state.bus.subscribe("upload")
  add_traces = DatasetStore.add_traces_and_spans

  def pause_import(
    self: DatasetStore, trace_rows: list[dict[str, Any]], span_rows: list[dict[str, Any]]
  ) -> dict[str, int]:
    loop.call_soon_threadsafe(started.set)
    if not release.wait(timeout=10):
      raise TimeoutError("The test did not release the import worker.")
    return add_traces(self, trace_rows, span_rows)

  monkeypatch.setattr(DatasetStore, "add_traces_and_spans", pause_import)
  async with httpx.AsyncClient(
    transport=httpx.ASGITransport(app=app), base_url="http://test"
  ) as client:
    async with asyncio.TaskGroup() as tasks:
      upload = tasks.create_task(
        client.post("/api/v1/datasets/upload/import", content=_TRACE_PAYLOAD)
      )
      try:
        await asyncio.wait_for(started.wait(), timeout=5)
        health = await asyncio.wait_for(client.get("/api/health"), timeout=5)
        assert health.status_code == 200
        assert not upload.done()
        assert events.empty()
      finally:
        release.set()

  result = upload.result()
  assert result.status_code == 200
  assert result.json()["imported_traces"] == 1
  assert events.get_nowait() == {"event": "traces_imported", "data": result.json()}


@pytest.mark.parametrize(
  ("method", "url"),
  [
    ("get_trace_detail", "/d/reads/traces/missing.json"),
    ("query_traces", "/d/reads/traces.json"),
    ("list_annotations", "/d/reads/annotations.json"),
    ("list_active_open_codes", "/d/reads/open-codes.json"),
  ],
)
async def test_slow_store_read_keeps_api_responsive(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, url: str
) -> None:
  app = create_app(Settings(storage_uri=str(tmp_path), inference_provider=None))
  started = asyncio.Event()
  release = Event()
  loop = asyncio.get_running_loop()
  read = getattr(DatasetStore, method)

  def pause_read(self: DatasetStore, *args: Any, **kwargs: Any) -> Any:
    loop.call_soon_threadsafe(started.set)
    if not release.wait(timeout=5):
      raise TimeoutError("The test did not release the store read.")
    return read(self, *args, **kwargs)

  monkeypatch.setattr(DatasetStore, method, pause_read)
  async with httpx.AsyncClient(
    transport=httpx.ASGITransport(app=app), base_url="http://test"
  ) as client:
    async with asyncio.TaskGroup() as tasks:
      slow = tasks.create_task(client.get(url))
      try:
        await asyncio.wait_for(started.wait(), timeout=5)
        health = await asyncio.wait_for(client.get("/api/health"), timeout=5)
        assert health.status_code == 200
        assert not slow.done()
      finally:
        release.set()

  assert slow.result().status_code in {200, 404}


async def test_slow_store_write_keeps_api_responsive(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  app = create_app(Settings(storage_uri=str(tmp_path), inference_provider=None))
  started = asyncio.Event()
  release = Event()
  loop = asyncio.get_running_loop()
  replace_table = DatasetStore._replace_table

  def pause_write(self: DatasetStore, name: str, rows: list[dict[str, Any]]) -> None:
    loop.call_soon_threadsafe(started.set)
    if not release.wait(timeout=5):
      raise TimeoutError("The test did not release the store write.")
    replace_table(self, name, rows)

  monkeypatch.setattr(DatasetStore, "_replace_table", pause_write)
  async with httpx.AsyncClient(
    transport=httpx.ASGITransport(app=app), base_url="http://test"
  ) as client:
    async with asyncio.TaskGroup() as tasks:
      slow = tasks.create_task(client.post("/api/v1/datasets/writes/traces/trace-1/view"))
      try:
        await asyncio.wait_for(started.wait(), timeout=5)
        health = await asyncio.wait_for(client.get("/api/health"), timeout=5)
        assert health.status_code == 200
        assert not slow.done()
      finally:
        release.set()

  assert slow.result().json()["human_views"] == 1


async def test_concurrent_trace_uploads_deduplicate(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  app = create_app(Settings(storage_uri=str(tmp_path), inference_provider=None))
  both_uploads = Barrier(2, timeout=10)
  add_traces = DatasetStore.add_traces_and_spans

  def start_together(
    self: DatasetStore, trace_rows: list[dict[str, Any]], span_rows: list[dict[str, Any]]
  ) -> dict[str, int]:
    both_uploads.wait()
    return add_traces(self, trace_rows, span_rows)

  monkeypatch.setattr(DatasetStore, "add_traces_and_spans", start_together)
  with io.BytesIO() as archive:
    with zipfile.ZipFile(archive, mode="w") as compressed:
      compressed.writestr("trace.jsonl", _TRACE_PAYLOAD)
    zip_payload = archive.getvalue()

  async with httpx.AsyncClient(
    transport=httpx.ASGITransport(app=app), base_url="http://test"
  ) as client:
    endpoint = "/api/v1/datasets/upload/import"
    responses = await asyncio.gather(
      client.post(endpoint, files={"file": ("trace.jsonl", _TRACE_PAYLOAD)}),
      client.post(endpoint, files={"file": ("trace.zip", zip_payload)}),
    )

  for response in responses:
    assert response.status_code == 200
    assert response.json()["formats"] == ["jsonl"]
  assert sorted(response.json()["imported_traces"] for response in responses) == [0, 1]
  assert sorted(response.json()["skipped_duplicates"] for response in responses) == [0, 1]
  store = DatasetStore("upload", str(tmp_path / "upload"))
  assert len(store.read_rows("traces")) == 1
  assert len(store.read_rows("spans")) == 1


async def test_cancelled_upload_retains_lock_and_publishes_completion(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  app = create_app(Settings(storage_uri=str(tmp_path), inference_provider=None))
  events = app.state.bus.subscribe("upload")
  writing = asyncio.Event()
  release = Event()
  loop = asyncio.get_running_loop()
  open_table = DatasetStore.table

  def pause_before_write(self: DatasetStore, name: str) -> Table:
    if name == "spans":
      loop.call_soon_threadsafe(writing.set)
      if not release.wait(timeout=10):
        raise TimeoutError("The test did not release the import worker.")
    return open_table(self, name)

  monkeypatch.setattr(DatasetStore, "table", pause_before_write)
  async with httpx.AsyncClient(
    transport=httpx.ASGITransport(app=app), base_url="http://test"
  ) as client:
    async with asyncio.TaskGroup() as tasks:
      upload = tasks.create_task(
        client.post("/api/v1/datasets/upload/import", content=_TRACE_PAYLOAD)
      )
      try:
        await asyncio.wait_for(writing.wait(), timeout=5)
        upload.cancel()
        await asyncio.sleep(0)
        assert not upload.done()
        assert events.empty()
        with (
          pytest.raises(FileLockTimeout),
          FileLock(tmp_path / "upload" / ".trace-import.lock", timeout=0),
        ):
          pytest.fail("The worker released its write lock while still importing.")
      finally:
        release.set()
      with pytest.raises(asyncio.CancelledError):
        await upload

  event = events.get_nowait()
  assert event["event"] == "traces_imported"
  assert event["data"]["imported_traces"] == 1


@pytest.mark.parametrize("failing_table", ["spans", "traces"])
def test_failed_import_hides_partial_rows_and_can_be_retried(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_table: str
) -> None:
  store = DatasetStore("upload", str(tmp_path / "upload"))
  open_table = store.table
  broken = open_table(failing_table)

  def reject_append(_data: pa.Table) -> None:
    raise OSError("Simulated import write failure")

  def open_failing_table(name: str) -> Table:
    return broken if name == failing_table else open_table(name)

  with monkeypatch.context() as patch:
    patch.setattr(broken, "add", reject_append)
    patch.setattr(store, "table", open_failing_table)
    with pytest.raises(OSError, match="Simulated import write failure"):
      import_text_into_store(store, _TRACE_PAYLOAD.decode())

  assert store.read_rows("traces") == []
  if failing_table == "traces":
    assert store.table("spans").count_rows() == 1
  assert store.read_rows("spans") == []
  sql = "SELECT COUNT(*) AS n FROM spans"
  assert store.build_sqlite_tables(sql)["spans"].num_rows == 0
  _, rows = store.execute_datafusion_sql(sql)
  assert rows == [{"n": 0}]
  chart = MosaicDuckDBPool().execute(store, query_type="arrow", sql=sql)
  assert chart is not None
  with pa_ipc.open_stream(chart) as reader:
    assert reader.read_all().to_pylist() == [{"n": 0}]

  result = import_text_into_store(store, _TRACE_PAYLOAD.decode())
  assert result["imported_traces"] == 1
  assert result["imported_spans"] == 1
  assert store.table("spans").count_rows() == 1
  assert len(store.read_rows("spans")) == 1


async def test_busy_dataset_import_returns_retryable_status(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setattr(storage, "_IMPORT_LOCK_TIMEOUT_S", 0)
  app = create_app(Settings(storage_uri=str(tmp_path), inference_provider=None))
  app.state.registry.create_dataset("upload")
  async with httpx.AsyncClient(
    transport=httpx.ASGITransport(app=app), base_url="http://test"
  ) as client:
    endpoint = "/api/v1/datasets/upload/import"
    with FileLock(tmp_path / "upload" / ".trace-import.lock"):
      busy = await client.post(endpoint, content=_TRACE_PAYLOAD)
    assert busy.status_code == 503
    response = await client.post(endpoint, content=_TRACE_PAYLOAD)
  assert response.status_code == 200
  assert response.json()["imported_traces"] == 1


def test_import_deduplicates_trace_without_external_id(tmp_path: Path) -> None:
  store = DatasetStore("upload", str(tmp_path / "upload"))
  trace = {"trace_id": "legacy-trace", "external_id": None}
  assert store.add_traces_and_spans([trace], [])["imported_traces"] == 1
  assert store.add_traces_and_spans([trace], [])["skipped_duplicates"] == 1
  assert len(store.read_rows("traces")) == 1


@pytest.mark.parametrize("engine", ["datafusion", "mosaic"])
async def test_query_keeps_api_responsive(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: Literal["datafusion", "mosaic"]
) -> None:
  app = create_app(Settings(storage_uri=str(tmp_path), inference_provider=None))
  started = asyncio.Event()
  release = Event()
  loop = asyncio.get_running_loop()
  if engine == "datafusion":
    owner, method = DatasetStore, "execute_datafusion_sql"
  else:
    owner, method = MosaicDuckDBPool, "execute"
  execute = getattr(owner, method)

  def pause_query(*arguments: Any, **options: Any) -> Any:
    loop.call_soon_threadsafe(started.set)
    if not release.wait(timeout=10):
      raise TimeoutError("The test did not release the query worker.")
    return execute(*arguments, **options)

  monkeypatch.setattr(owner, method, pause_query)
  async with httpx.AsyncClient(
    transport=httpx.ASGITransport(app=app), base_url="http://test"
  ) as client:
    request = (
      client.get("/d/upload/sql.json", params={"sql": "SELECT 1 AS value"})
      if engine == "datafusion"
      else client.post("/api/v1/datasets/upload/mosaic", json={"sql": "SELECT 1 AS value"})
    )
    async with asyncio.TaskGroup() as tasks:
      query = tasks.create_task(request)
      try:
        await asyncio.wait_for(started.wait(), timeout=5)
        health = await asyncio.wait_for(client.get("/api/health"), timeout=5)
        assert health.status_code == 200
        assert not query.done()
      finally:
        release.set()

  response = query.result()
  assert response.status_code == 200
  if engine == "datafusion":
    assert response.json()["rows"] == [{"value": 1}]
  else:
    with pa_ipc.open_stream(response.content) as reader:
      assert reader.read_all().to_pylist() == [{"value": 1}]
