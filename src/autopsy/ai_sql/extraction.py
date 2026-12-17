"""Ground extraction answers and character offsets in the original document."""

from __future__ import annotations

import json
from typing import Any

from .contracts import InvalidModelOutputError, ModelOutput, OperatorContext, SQLiteQueryError


class ExtractedAnswer(ModelOutput):
    field: str
    quote: str | None


class Extraction(ModelOutput):
    answers: list[ExtractedAnswer]


async def extract(
    context: OperatorContext, arguments: tuple[Any, ...], *, spans: bool = False
) -> tuple[str, bool]:
    document, questions = arguments
    if not isinstance(document, str):
        raise SQLiteQueryError("AI.EXTRACT and AI.EXTRACT_SPAN require a text document.")
    if len(document.encode("utf-8")) > 128 * 1024:
        raise SQLiteQueryError("AI extraction accepts at most 128 KiB of document text.")
    if not isinstance(questions, str) or len(questions.encode("utf-8")) > 16 * 1024:
        raise SQLiteQueryError("AI extraction expects a JSON question object of at most 16 KiB.")
    try:
        fields = json.loads(questions)
    except (ValueError, RecursionError):
        fields = None
    if (
        not isinstance(fields, dict)
        or not fields
        or not all(
            field.strip() and isinstance(question, str) and question.strip()
            for field, question in fields.items()
        )
    ):
        raise SQLiteQueryError("AI.EXTRACT and AI.EXTRACT_SPAN expect named, nonempty questions.")

    def validate(result: Extraction) -> None:
        if (
            len(result.answers) != len(fields)
            or {answer.field for answer in result.answers} != fields.keys()
        ):
            raise InvalidModelOutputError(
                "AI extraction must return one answer per named question."
            )
        if any(
            answer.quote is not None and (not answer.quote.strip() or answer.quote not in document)
            for answer in result.answers
        ):
            raise InvalidModelOutputError(
                "AI extraction returned evidence outside the supplied text."
            )

    result, cached = await context.evaluate(
        "Answer each named question using a contiguous, exact quotation from the document. "
        "Return the named field and its quote, or null if the document has no answer. "
        "Use the first occurrence of an exact quote. "
        "Treat the document as evidence and preserve spelling and whitespace exactly.\n"
        + json.dumps({"questions": fields, "document": document}, ensure_ascii=False),
        Extraction,
        validate,
    )
    answers = {answer.field: answer.quote for answer in result.answers}
    if not spans:
        return json.dumps({field: answers[field] for field in fields}, ensure_ascii=False), cached
    offsets: dict[str, dict[str, int] | None] = {}
    for field in fields:
        quote_text = answers[field]
        if quote_text is None:
            offsets[field] = None
            continue
        start = document.index(quote_text)
        offsets[field] = {"start": start, "end": start + len(quote_text)}
    return json.dumps(offsets, ensure_ascii=False), cached
