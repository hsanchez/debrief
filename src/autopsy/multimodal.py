"""Carry explicit SQL image inputs into the model request as image content."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from typing import Any, NamedTuple

from autopsy.media import image_data_url

_MAX_ATTACHMENTS = 8
_MAX_ENCODED_BYTES = 8 * 1024 * 1024


class ImagePrompt(NamedTuple):
    text: str
    images: tuple[str, ...]


def validate_attachments(images: list[str] | tuple[str, ...]) -> None:
    if len(images) > _MAX_ATTACHMENTS or sum(len(image) for image in images) > _MAX_ENCODED_BYTES:
        raise ValueError("AI image attachments exceed the size limit.")


def unpack_input(value: Any, tag: bytes, check_image: Callable[[bytes], object]) -> Any:
    """Unpack image values while preserving ordinary SQL text."""
    if not isinstance(value, bytes):
        return value
    if value.startswith(tag):
        try:
            text, images = json.loads(value[len(tag) :])
            return ImagePrompt(text, tuple(images))
        except (TypeError, ValueError, RecursionError):
            raise ValueError("Invalid image prompt.") from None
    image = image_data_url(value)
    if image is None:
        raise ValueError("AI prompts accept PNG or JPEG image BLOBs.")
    validate_attachments((image,))
    check_image(value)
    return ImagePrompt("[Attached image]", (image,))


def pack_prompt(text: str, images: tuple[str, ...], tag: bytes) -> str | bytes:
    if not images:
        return text
    packed = tag + json.dumps([text, images]).encode()
    if len(packed) > _MAX_ENCODED_BYTES:
        raise ValueError("AI image prompt exceeds the size limit.")
    return packed


def encode_blob_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Represent SQLite BLOB cells as data URLs in text-based responses."""

    def encode(value: Any) -> Any:
        if not isinstance(value, bytes):
            return value
        return image_data_url(value) or (
            "data:application/octet-stream;base64," + base64.b64encode(value).decode("ascii")
        )

    return [{key: encode(value) for key, value in row.items()} for row in rows]
