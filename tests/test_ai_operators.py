"""Exercise new AI operators through the SQLite provider and HTTP entry points."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path

import httpx
import pyarrow as pa
import pytest
from fastapi.testclient import TestClient

from autopsy.ai_sql import InvalidModelOutputError, ProviderExecutor
from autopsy.ai_sql.extraction import ExtractedAnswer, Extraction
from autopsy.ai_sql.inference import ModelProvider
from autopsy.ai_sql.operators import Completion
from autopsy.ai_sql.sqlite import SQLiteQueryError
from autopsy.config import Settings
from autopsy.server import create_app


async def run_sql(executor, sql, *, tables=None, query_id="check", map_handler=None):
    rows = []
    metrics = {}
    async for batch, metrics in executor.execute_stream(
        query_id=query_id,
        sql=sql,
        tables=tables or {},
        map_handler=map_handler,
    ):
        rows.extend(batch)
    return rows, metrics


@pytest.mark.asyncio
async def test_extract_and_span_share_verified_unicode_quotes(tmp_path: Path, monkeypatch) -> None:
    document = "🙂 The service returned café unavailable."
    calls = 0

    async def generate(self, client, prompt, output, *, tokens=None, images=()):
        nonlocal calls
        calls += 1
        assert output is Extraction
        assert "café unavailable" in prompt
        return Extraction(
            answers=[
                ExtractedAnswer(field="blocker", quote="café unavailable"),
                ExtractedAnswer(field="workaround", quote=None),
            ]
        )

    monkeypatch.setattr(ModelProvider, "generate", generate)
    settings = Settings(
        storage_uri=str(tmp_path), inference_provider="openai", inference_model="test"
    )
    sql = """
        SELECT AI.EXTRACT(doc, {'blocker': 'What failed?', 'workaround': 'What worked?'}) AS answers,
               AI_EXTRACT_SPAN(doc, {'blocker': 'What failed?', 'workaround': 'What worked?'}) AS spans,
               json_extract(AI.EXTRACT(doc, {'blocker': 'What failed?', 'workaround': 'What worked?'}), '$.blocker') AS blocker,
               json_extract(AI.EXTRACT_SPAN(doc, {'blocker': 'What failed?', 'workaround': 'What worked?'}), '$.blocker.start') AS starting_at
        FROM documents
    """
    rows, metrics = await run_sql(
        ProviderExecutor(settings), sql, tables={"documents": pa.table({"doc": [document]})}
    )
    row = rows[0]
    assert json.loads(row["answers"]) == {"blocker": "café unavailable", "workaround": None}
    spans = json.loads(row["spans"])
    assert spans["workaround"] is None
    span = spans["blocker"]
    assert document[span["start"] : span["end"]] == row["blocker"] == "café unavailable"
    assert row["starting_at"] == span["start"] == document.index("café")
    assert calls == metrics["model_calls"] == 1
    assert metrics["cache_hits"] == 3


@pytest.mark.asyncio
async def test_extraction_rejects_fabricated_evidence(tmp_path: Path, monkeypatch) -> None:
    async def generate(self, client, prompt, output, *, tokens=None, images=()):
        return Extraction(answers=[ExtractedAnswer(field="finding", quote="invented evidence")])

    monkeypatch.setattr(ModelProvider, "generate", generate)
    settings = Settings(
        storage_uri=str(tmp_path), inference_provider="openai", inference_model="test"
    )
    with pytest.raises(InvalidModelOutputError, match="outside the supplied text"):
        await run_sql(
            ProviderExecutor(settings),
            "SELECT AI.EXTRACT('recorded', {'finding': 'What happened?'})",
        )


@pytest.mark.parametrize("limit", [1, 2])
@pytest.mark.asyncio
async def test_ai_map_callback_counts_and_caps_each_evaluation(
    tmp_path: Path, monkeypatch, limit: int
) -> None:
    prompts = []

    async def generate(self, client, prompt, output, *, tokens=None, images=()):
        assert output is Completion
        prompts.append(prompt)
        return Completion(text=prompt)

    async def map_handler(evaluate, document, instruction, token_limit):
        first, _ = await evaluate("first summary", Completion, lambda _: None)
        second, _ = await evaluate("second summary", Completion, lambda _: None)
        return f"{first.text}, {second.text}", False

    monkeypatch.setattr(ModelProvider, "generate", generate)
    executor = ProviderExecutor(
        Settings(
            storage_uri=str(tmp_path),
            inference_provider="openai",
            inference_model="test",
            inference_sql_ai_limit=limit,
        )
    )
    sql = "SELECT AI.MAP('Two sections', 'Summarize') AS summary"
    if limit == 1:
        for _ in range(2):
            with pytest.raises(SQLiteQueryError, match="exceeded its model evaluation limit"):
                await run_sql(executor, sql, map_handler=map_handler)
        assert prompts == ["first summary"]
        return

    for expected_calls, expected_hits in [(2, 0), (0, 2)]:
        rows, metrics = await run_sql(executor, sql, map_handler=map_handler)
        assert rows == [{"summary": "first summary, second summary"}]
        assert metrics["model_calls"] == expected_calls
        assert metrics["cache_hits"] == expected_hits
    assert prompts == ["first summary", "second summary"]


@pytest.mark.parametrize("cancel_stream", [False, True], ids=["budget-error", "stream-cancelled"])
@pytest.mark.asyncio
async def test_ai_map_teardown_awaits_only_owned_evaluations(
    tmp_path: Path, monkeypatch, cancel_stream: bool
) -> None:
    started = asyncio.Event()
    cleanup_started = asyncio.Event()
    release_provider = asyncio.Event()
    provider_finished = asyncio.Event()
    release_callback = asyncio.Event()
    callback_tasks = []
    prompts = []

    async def generate(self, client, prompt, output, *, tokens=None, images=()):
        prompts.append(prompt)
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleanup_started.set()
            await release_provider.wait()
            provider_finished.set()

    async def map_handler(evaluate, *_args):
        async def first_summary():
            try:
                return await evaluate("first summary", Completion, lambda _: None)
            finally:
                await release_callback.wait()

        first = asyncio.create_task(first_summary())
        callback_tasks.append(first)
        await started.wait()
        await asyncio.gather(first, evaluate("second summary", Completion, lambda _: None))
        raise AssertionError("Two evaluations fit in a one-evaluation budget.")

    monkeypatch.setattr(ModelProvider, "generate", generate)
    executor = ProviderExecutor(
        Settings(
            storage_uri=str(tmp_path),
            inference_provider="openai",
            inference_model="test",
            inference_sql_ai_limit=1,
        )
    )
    sql = "SELECT AI.MAP('Two sections', 'Summarize') AS summary"
    query = asyncio.create_task(run_sql(executor, sql, map_handler=map_handler))
    try:
        await asyncio.wait_for(cleanup_started.wait(), timeout=5)
        if cancel_stream:
            query.cancel()
            await asyncio.sleep(0)
        release_provider.set()
        expected_error = asyncio.CancelledError if cancel_stream else SQLiteQueryError
        expected_message = None if cancel_stream else "exceeded its model evaluation limit"
        with pytest.raises(expected_error, match=expected_message):
            await asyncio.wait_for(asyncio.shield(query), timeout=5)
        assert prompts == ["first summary"]
        assert provider_finished.is_set()
        assert not callback_tasks[0].done()
    finally:
        release_provider.set()
        release_callback.set()
        if not query.done():
            query.cancel()
        await asyncio.gather(query, *callback_tasks, return_exceptions=True)


_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC"
)


@pytest.mark.asyncio
async def test_ai_map_workflow_rejects_images_and_generic_map_accepts_them(
    tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("PIL.Image")
    attachments = []

    async def generate(self, client, prompt, output, *, tokens=None, images=()):
        assert output is Completion
        attachments.extend(images)
        return Completion(text="Image described")

    async def map_handler(*_args):
        raise AssertionError("The workflow handler received an image input.")

    monkeypatch.setattr(ModelProvider, "generate", generate)
    executor = ProviderExecutor(
        Settings(storage_uri=str(tmp_path), inference_provider="openai", inference_model="test")
    )
    image = pa.table({"picture": [base64.b64decode(_PNG_BASE64)]})
    sql = "SELECT AI.MAP(picture, 'Describe the image') AS description FROM images"

    with pytest.raises(SQLiteQueryError, match="workflow handlers accept text input only"):
        await run_sql(executor, sql, tables={"images": image}, map_handler=map_handler)
    assert attachments == []

    rows, _ = await run_sql(executor, sql, tables={"images": image})
    assert rows == [{"description": "Image described"}]
    assert attachments == ["data:image/png;base64," + _PNG_BASE64]


@pytest.mark.parametrize("provider", ["openai", "openai-compatible", "anthropic", "vertex"])
@pytest.mark.asyncio
async def test_sql_prompt_sends_images_as_provider_content(
    tmp_path: Path, monkeypatch, provider
) -> None:
    pytest.importorskip("PIL.Image")
    captured = []

    async def post(self, url, *, headers, json):
        captured.append(json)
        if provider == "anthropic":
            return httpx.Response(
                200,
                json={
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": '{"value":true}'}],
                },
            )
        if provider == "vertex":
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {"parts": [{"text": '{"value":true}'}]},
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": '{"value":true}'}}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    cfg = Settings(
        storage_uri=str(tmp_path),
        inference_provider=provider,
        inference_model="test",
        inference_api_key="test",
        inference_base_url="https://example.test",
        inference_vertex_project="test",
    )
    blob = base64.b64decode(_PNG_BASE64).hex()
    rows, _ = await run_sql(
        ProviderExecutor(cfg),
        f"SELECT AI.IF(PROMPT('Is this image present? {{0}}', x'{blob}')) AS answer",
    )
    assert rows == [{"answer": 1}]
    [body] = captured
    if provider == "anthropic":
        assert body["messages"][-1]["content"][1]["source"] == {
            "type": "base64",
            "media_type": "image/png",
            "data": _PNG_BASE64,
        }
    elif provider == "vertex":
        assert body["contents"][0]["parts"][1]["inlineData"] == {
            "mimeType": "image/png",
            "data": _PNG_BASE64,
        }
    else:
        assert (
            body["messages"][-1]["content"][1]["image_url"]["url"]
            == "data:image/png;base64," + _PNG_BASE64
        )


@pytest.mark.parametrize(("fmt", "mime"), [("PNG", "image/png"), ("JPEG", "image/jpeg")])
def test_image_sql_http_json_encodes_binary(tmp_path: Path, fmt: str, mime: str) -> None:
    pytest.importorskip("PIL.Image")
    cfg = Settings(storage_uri=str(tmp_path), inference_provider=None)
    from io import BytesIO

    from PIL import Image

    with Image.new("RGB", (32, 16), color="red") as image, BytesIO() as output:
        exif = image.getexif()
        if fmt == "JPEG":
            exif[274] = 6
        image.save(output, format=fmt, exif=exif)
        blob = output.getvalue().hex()
    with TestClient(create_app(cfg)) as client:
        response = client.get(
            "/d/demo/sql.json", params={"sql": f"SELECT AI.IMAGE(x'{blob}', 16) AS image"}
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["engine"] == "sqlite"
    assert body["metrics"]["model_calls"] == 0
    [row] = body["rows"]
    header, data = row["image"].split(",", 1)
    assert header == f"data:{mime};base64"
    with Image.open(BytesIO(base64.b64decode(data))) as resized:
        assert resized.format == fmt
        assert resized.size == ((8, 16) if fmt == "JPEG" else (16, 8))


def pdf_with_text() -> bytes:
    content = b"BT /F1 12 Tf 10 20 Td (Recorded evidence) Tj ET"
    objects = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 192 96] /Resources << /Font << /F1 5 0 R >> >> /Contents 6 0 R >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 96 192] >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream",
    )
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        pdf.extend(f"{offset:010} 00000 n \n".encode())
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(pdf)


@pytest.mark.asyncio
async def test_pdf_operators_run_without_model_and_keep_page_order(tmp_path: Path) -> None:
    from io import BytesIO

    pytest.importorskip("pypdfium2")
    image = pytest.importorskip("PIL.Image")
    blocked = tmp_path / "blocked"
    blocked.touch()
    executor = ProviderExecutor(
        Settings(
            storage_uri=str(tmp_path),
            inference_provider=None,
            inference_cache_path=str(blocked / "cache.db"),
        )
    )
    rows, metrics = await run_sql(
        executor,
        """
        SELECT AI.PARSE_DOCUMENT(pdf) AS text, AI.PARSE_DOCUMENT(x'1234') AS invalid,
               AI.PDF_PAGES(pdf, 64) AS all_pages,
               AI_PDF_PAGES(pdf, 64, 2, 99) AS selected_pages,
               AI.PDF_PAGES(NULL) AS missing
        FROM documents
        """,
        tables={"documents": pa.table({"pdf": [pdf_with_text()]})},
    )
    [row] = rows
    assert row["text"] == "Recorded evidence\f"
    assert row["invalid"] is row["missing"] is None
    pages = json.loads(row["all_pages"])
    assert [page["page"] for page in pages] == [1, 2]
    assert json.loads(row["selected_pages"]) == pages[1:]
    assert metrics["model_calls"] == 0
    for page, size in zip(pages, [(64, 32), (32, 64)]):
        header, encoded = page["image"].split(",", 1)
        assert header == "data:image/png;base64"
        with image.open(BytesIO(base64.b64decode(encoded))) as rendered:
            assert rendered.mode == "RGB"
            assert rendered.size == size

    rows, _ = await run_sql(
        executor,
        """
        SELECT json_extract(j.value, '$.page') AS page
        FROM documents, json_each(AI.PDF_PAGES(pdf, 64)) AS j
        ORDER BY page
        """,
        tables={"documents": pa.table({"pdf": [pdf_with_text()]})},
    )
    assert rows == [{"page": 1}, {"page": 2}]


def test_provider_free_media_sql_honors_http_access_policy(tmp_path: Path) -> None:
    cfg = Settings(
        storage_uri=str(tmp_path), inference_provider=None, host="0.0.0.0", api_token="test-token"
    )
    sql = "SELECT AI.IMAGE(NULL, 32) AS image"
    authorization = {"Authorization": "Bearer test-token"}
    with TestClient(create_app(cfg)) as client:
        assert client.get("/d/demo/sql.json", params={"sql": sql}).status_code == 401
        assert (
            client.get(
                "/d/demo/sql.json",
                params={"sql": sql},
                headers={**authorization, "Origin": "https://unrelated.example"},
            ).status_code
            == 403
        )
        response = client.post(
            "/api/v1/datasets/demo/sql", json={"sql": sql}, headers=authorization
        )
        assert response.status_code == 200, response.text
        assert response.json()["rows"] == [{"image": None}]


@pytest.mark.asyncio
async def test_text_prompt_preserves_data_urls_and_rejects_unsupported_blob(
    tmp_path: Path, monkeypatch
) -> None:
    calls = []

    async def post(self, url, *, headers, json):
        calls.append(json["messages"][-1]["content"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"value":true}'},
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    executor = ProviderExecutor(
        Settings(
            storage_uri=str(tmp_path),
            inference_provider="openai",
            inference_model="test",
            inference_api_key="test",
        )
    )
    value = "data:image/png;base64," + _PNG_BASE64
    rows, _ = await run_sql(
        executor,
        "SELECT AI.IF(PROMPT('Is this text? {0}', value)) AS answer FROM examples",
        tables={"examples": pa.table({"value": [value]})},
    )
    assert rows == [{"answer": 1}]
    assert len(calls) == 1 and isinstance(calls[0], str) and value in calls[0]
    with pytest.raises(SQLiteQueryError, match="PNG or JPEG"):
        await run_sql(executor, "SELECT AI.MAP(x'474946', 'Describe') AS answer")


def test_media_worker_enforces_deadline(monkeypatch) -> None:
    from autopsy.ai_sql import media

    monkeypatch.setattr(media, "_MAX_MEDIA_SECONDS", 0)
    with pytest.raises(media.MediaOperatorError, match="processing time limit"):
        media.run_media_operator("AI.PARSE_DOCUMENT", pdf_with_text(), should_stop=lambda: False)
