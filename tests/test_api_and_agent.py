"""End-to-end FastAPI tests: Datasette URLs (.json/.csv/.jsonl/.parquet), Compare, Axial Codes, Agent."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from autopsy.config import Settings
from autopsy.server import create_app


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
    sql_r = client.get("/d/swe-bench-qwen/sql.json", params={"sql": "SELECT COUNT(*) AS c FROM traces"})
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
        json={"type": "arrow", "sql": "SELECT axial_code, COUNT(*) AS n FROM trace_analysis GROUP BY axial_code"},
    )
    assert mosaic_r.status_code == 200
    assert mosaic_r.headers["content-type"].startswith("application/vnd.apache.arrow.stream")
    import pyarrow.ipc as pa_ipc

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

    # Without a Quail GPU backend connected, starting an AI-SQL run returns HTTP 503 (never simulates)
    if client.get("/api/health").json()["backend"] == "unconfigured":
        no_gpu = client.post("/api/v1/datasets/swe-bench-qwen/runs", json={"run_type": "open_code_uncoded"})
        assert no_gpu.status_code == 503
        assert "No Quail GPU backend" in no_gpu.json()["detail"]

    # Runtime Quail GPU server connect / status / disconnect endpoints
    qst = client.get("/api/v1/quail/status")
    assert qst.status_code == 200
    assert "modal_cli_available" in qst.json()

    conn = client.post(
        "/api/v1/quail/connect",
        json={"endpoint": "grpc://127.0.0.1:50051", "model": "qwen4-35b-a3b-fp8", "warm": False},
    )
    assert conn.status_code == 200
    assert conn.json()["backend"] == "quail-flight"
    assert client.get("/api/health").json()["backend"] == "quail-flight"

    disc = client.post("/api/v1/quail/disconnect")
    assert disc.status_code == 200
    assert disc.json()["endpoint"] == ""
