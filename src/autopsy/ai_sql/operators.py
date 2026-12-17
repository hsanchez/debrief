"""The registry and generic handlers for Autopsy's SQL operators."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from .contracts import InferenceError, ModelOutput, OperatorContext, SQLiteQueryError
from .extraction import extract
from .multimodal import ImagePrompt


class Decision(ModelOutput):
    value: bool


class Completion(ModelOutput):
    cache_version = 2
    text: str


class Classification(ModelOutput):
    label: str


def _text_input(value: Any) -> tuple[Any, tuple[str, ...]]:
    return (value.text, value.images) if isinstance(value, ImagePrompt) else (value, ())


async def _decide(context: OperatorContext, arguments: tuple[Any, ...]) -> tuple[bool, bool]:
    first, images = _text_input(arguments[0])
    result, hit = await context.evaluate(
        "Answer the question as true or false.\n" + str(first),
        Decision,
        lambda _: None,
        images=images,
    )
    return result.value, hit


async def _map(context: OperatorContext, arguments: tuple[Any, ...]) -> tuple[str | None, bool]:
    first, images = _text_input(arguments[0])
    second = arguments[1]
    limit = arguments[2] if len(arguments) == 3 else None
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise SQLiteQueryError("AI.MAP token limit must be a positive integer.")
    if context.map_handler is not None:
        if images:
            raise SQLiteQueryError("AI.MAP workflow handlers accept text input only.")
        return await context.map_handler(context.evaluate, first, second, limit)
    input_data = {"instruction": second, "input": first}
    tokens = min(limit or context.max_tokens, context.max_tokens)

    def validate_map(result: Completion) -> None:
        if not result.text.strip():
            raise InferenceError("AI.MAP returned an empty answer.")

    prompt = "Execute the instruction on the supplied input.\n" + json.dumps(input_data)
    completion, hit = await context.evaluate(
        prompt, Completion, validate_map, tokens=tokens, images=images
    )
    return completion.text.strip(), hit


async def _classify(context: OperatorContext, arguments: tuple[Any, ...]) -> tuple[str, bool]:
    first, images = _text_input(arguments[0])
    second = arguments[1]
    try:
        options = json.loads(second)
        if isinstance(options, list):
            labels = {}
            for item in options:
                if isinstance(item, str):
                    labels[item] = ""
                else:
                    labels[item["label"]] = item.get("description", "")
            options = labels
        if (
            not isinstance(options, dict)
            or not options
            or not all(
                label and isinstance(label, str) and isinstance(description, str)
                for label, description in options.items()
            )
        ):
            raise ValueError
    except (ValueError, TypeError, KeyError, AttributeError):
        raise SQLiteQueryError(
            "AI.CLASSIFY expects a list of labels or objects with label and description fields."
        ) from None

    def validate_label(result: Classification) -> None:
        if result.label not in options:
            raise InferenceError("AI.CLASSIFY returned a label outside the allowed set.")

    result, hit = await context.evaluate(
        "Return the single label that best matches the supplied input.\n"
        + json.dumps({"labels": options, "input": first}),
        Classification,
        validate_label,
        images=images,
    )
    return result.label, hit


ModelHandler = Callable[
    [OperatorContext, tuple[Any, ...]], Awaitable[tuple[str | bool | None, bool]]
]


@dataclass(frozen=True)
class Operator:
    alias: str
    arities: tuple[int, ...]
    handler: ModelHandler | str
    accepts_images: bool = False


OPERATORS = {
    "IF": Operator("AI_FILTER", (1,), _decide, accepts_images=True),
    "CLASSIFY": Operator("AI_CLASSIFY", (2,), _classify, accepts_images=True),
    "MAP": Operator("AI_MAP", (2, 3), _map, accepts_images=True),
    "EXTRACT": Operator("AI_EXTRACT", (2,), extract),
    "EXTRACT_SPAN": Operator("AI_EXTRACT_SPAN", (2,), partial(extract, spans=True)),
    "PARSE_DOCUMENT": Operator("AI_PARSE_DOCUMENT", (1,), "AI.PARSE_DOCUMENT"),
    "PDF_PAGES": Operator("AI_PDF_PAGES", (1, 2, 3, 4), "AI.PDF_PAGES"),
    "IMAGE": Operator("AI_IMAGE", (2,), "AI.IMAGE"),
}

SQL_OPERATORS = {operator.alias: operator for operator in OPERATORS.values()}
