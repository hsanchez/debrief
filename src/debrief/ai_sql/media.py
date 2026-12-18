"""Bounded, CPU-only media operations for AI-SQL."""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from importlib import import_module
from io import BytesIO
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from PIL.Image import Image as PillowImage
  from pypdfium2 import PdfDocument

MAX_MEDIA_BYTES = 8 * 1024 * 1024
_MAX_PIXELS = 16_777_216
_MAX_PDF_PAGES = 64
_MAX_MEDIA_SECONDS = 30


class MediaOperatorError(ValueError):
  """A media operation received invalid arguments or reached a resource limit."""


def image_data_url(data: bytes) -> str | None:
  if data.startswith(b"\x89PNG\r\n\x1a\n"):
    mime = "image/png"
  elif data.startswith(b"\xff\xd8\xff"):
    mime = "image/jpeg"
  else:
    return None
  return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _integer(value: object, name: str, minimum: int, maximum: int | None = None) -> int:
  if (
    not isinstance(value, int)
    or isinstance(value, bool)
    or value < minimum
    or (maximum is not None and value > maximum)
  ):
    bounds = f"from {minimum} to {maximum}" if maximum is not None else f"at least {minimum}"
    raise MediaOperatorError(f"{name} must be an integer {bounds}.")
  return value


def _blob(value: object, operator: str) -> bytes:
  if not isinstance(value, bytes):
    raise MediaOperatorError(f"{operator} requires a BLOB.")
  if len(value) > MAX_MEDIA_BYTES:
    raise MediaOperatorError(f"{operator} input exceeds 8 MiB.")
  return value


def _image_blob(value: object) -> bytes:
  if isinstance(value, str):
    header, _, encoded = value.partition(",")
    if (
      header in {"data:image/png;base64", "data:image/jpeg;base64"}
      and len(value) <= MAX_MEDIA_BYTES
    ):
      try:
        data = base64.b64decode(encoded, validate=True)
      except ValueError:
        pass
      else:
        if image_data_url(data) == value:
          return data
    raise MediaOperatorError("AI.IMAGE expects PNG or JPEG data.")
  return _blob(value, "AI.IMAGE")


@contextmanager
def _decoded_image(data: bytes) -> Generator[PillowImage, None, None]:
  try:
    image_module = import_module("PIL.Image")
  except ImportError:
    raise MediaOperatorError(
      "Image operators require the media extra. Run uv sync --extra media."
    ) from None
  try:
    with image_module.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
      if math.prod(image.size) > _MAX_PIXELS:
        raise MediaOperatorError("Image exceeds the decoded pixel limit.")
      image.load()
      yield image
  except image_module.DecompressionBombError:
    raise MediaOperatorError("Image exceeds the decoded pixel limit.") from None


def validate_image(data: bytes) -> None:
  """Decode an image within the media limits.

  Raises:
    MediaOperatorError: The image is invalid, too large, or media support is missing.
  """
  try:
    with _decoded_image(data):
      pass
  except (OSError, SyntaxError):
    raise MediaOperatorError("Invalid PNG or JPEG image input.") from None


def resize_image(image: object, longest_edge: object) -> bytes | None:
  """Resize a PNG or JPEG while preserving its aspect ratio.

  Raises:
    MediaOperatorError: An input or output exceeds a media limit, or media support is missing.
  """
  data = _image_blob(image)
  limit = _integer(longest_edge, "longest_edge", 1, 8192)
  try:
    with _decoded_image(data) as source:
      image_module = import_module("PIL.Image")
      image_ops = import_module("PIL.ImageOps")

      long_side = max(source.size)
      if long_side <= limit:
        return data
      fmt = source.format
      if fmt == "JPEG":
        image_ops.exif_transpose(source, in_place=True)
      width, height = source.size
      # Resample indexed PNGs in RGBA to preserve palette transparency.
      mode = (
        "RGBA"
        if fmt == "PNG"
        and ("A" in source.mode or source.mode == "P" or "transparency" in source.info)
        else "RGB"
      )
      scale = limit / long_side
      size = (max(1, round(width * scale)), max(1, round(height * scale)))
      with (
        source.convert(mode) as converted,
        converted.resize(size, image_module.Resampling.LANCZOS) as resized,
        BytesIO() as output,
      ):
        if fmt == "JPEG":
          resized.save(output, "JPEG", quality=90)
        else:
          resized.save(output, "PNG")
        if output.tell() > MAX_MEDIA_BYTES:
          raise MediaOperatorError("AI.IMAGE output exceeds 8 MiB.")
        return output.getvalue()
  except (OSError, SyntaxError):
    return None


def _load_pdfium() -> ModuleType:
  # Native PDF support is optional and loads inside the media worker.
  try:
    return import_module("pypdfium2")
  except ImportError as exc:
    raise MediaOperatorError(
      "PDF operators require the media extra. Run uv sync --extra media."
    ) from exc


@contextmanager
def _open_pdf(data: bytes, pdfium: ModuleType) -> Generator[PdfDocument | None, None, None]:
  try:
    document = pdfium.PdfDocument(data)
  except pdfium.PdfiumError:
    yield None
    return
  with closing(document):
    yield document


def parse_document(pdf: object) -> str | None:
  """Join PDF page text in reading order with form feed separators.

  Raises:
    MediaOperatorError: The input is invalid, exceeds a media limit, or PDF support is missing.
  """
  data = _blob(pdf, "AI.PARSE_DOCUMENT")
  pages: list[str] = []
  size = 0
  pdfium = _load_pdfium()
  with _open_pdf(data, pdfium) as document:
    if document is None:
      return None
    if len(document) > _MAX_PDF_PAGES:
      raise MediaOperatorError("AI.PARSE_DOCUMENT accepts at most 64 pages.")
    try:
      for index in range(len(document)):
        with closing(document[index]) as page, closing(page.get_textpage()) as text_page:
          if text_page.count_chars() > MAX_MEDIA_BYTES - size:
            raise MediaOperatorError("AI.PARSE_DOCUMENT output exceeds 8 MiB.")
          text = text_page.get_text_bounded().replace("\r\n", "\n").strip()
        size += len(text.encode("utf-8")) + bool(pages)
        if size > MAX_MEDIA_BYTES:
          raise MediaOperatorError("AI.PARSE_DOCUMENT output exceeds 8 MiB.")
        pages.append(text)
    except pdfium.PdfiumError:
      return None
  return "\f".join(pages)


def _render_page(
  document: PdfDocument, index: int, longest_edge: int, image_module: ModuleType, pdfium: ModuleType
) -> str | None:

  try:
    with closing(document[index]) as page:
      width, height = page.get_size()
      if not all(math.isfinite(side) and side > 0 for side in (width, height)):
        return None
      aspect_ratio = min(width, height) / max(width, height)
      rounded_side = max(32, math.floor(longest_edge * aspect_ratio / 32 + 0.5) * 32)
      size = (longest_edge, rounded_side) if width >= height else (rounded_side, longest_edge)
      if math.prod(size) > _MAX_PIXELS:
        raise MediaOperatorError(
          "AI.PDF_PAGES exceeds the rendered pixel limit. Reduce longest_edge."
        )
      scale = min(size[0] / width, size[1] / height)
      if not math.isfinite(scale):
        return None
      with (
        closing(page.render(scale=scale, fill_color=(255, 255, 255, 255))) as bitmap,
        image_module.new("RGB", size, "white") as canvas,
        BytesIO() as output,
      ):
        with bitmap.to_pil() as image:
          canvas.paste(
            image,
            ((canvas.width - image.width) // 2, (canvas.height - image.height) // 2),
          )
        canvas.save(output, "PNG")
        if output.tell() > MAX_MEDIA_BYTES:
          raise MediaOperatorError("AI.PDF_PAGES generated an image larger than 8 MiB.")
        return image_data_url(output.getvalue())
  except (pdfium.PdfiumError, OSError):
    return None


def pdf_pages(
  pdf: object,
  longest_edge: object = 1536,
  first: object = 1,
  last: object = None,
) -> str | None:
  """Return a JSON array with one-based page numbers and PNG data URLs.

  Raises:
    MediaOperatorError: A page argument is invalid, a limit is exceeded, or media support is missing.
  """
  data = _blob(pdf, "AI.PDF_PAGES")
  limit = _integer(longest_edge, "longest_edge", 32, 8192)
  if limit % 32:
    raise MediaOperatorError("AI.PDF_PAGES longest_edge must be a multiple of 32.")
  start = _integer(first, "first", 1)
  end = _integer(last, "last", start) if last is not None else None
  try:
    image_module = import_module("PIL.Image")
  except ImportError as exc:
    raise MediaOperatorError(
      "AI.PDF_PAGES requires the media extra. Run uv sync --extra media."
    ) from exc

  pages: list[str] = []
  size = 2
  pdfium = _load_pdfium()
  with _open_pdf(data, pdfium) as document:
    if document is None:
      return None
    final_page = min(end, len(document)) if end is not None else len(document)
    if final_page - start + 1 > _MAX_PDF_PAGES:
      raise MediaOperatorError(
        "AI.PDF_PAGES accepts at most 64 pages per result. Narrow the page range."
      )
    for index in range(start - 1, final_page):
      row = json.dumps(
        {"page": index + 1, "image": _render_page(document, index, limit, image_module, pdfium)}
      )
      size += len(row) + bool(pages)
      if size > MAX_MEDIA_BYTES:
        raise MediaOperatorError(
          "AI.PDF_PAGES output exceeds 8 MiB. Narrow the page range or reduce longest_edge."
        )
      pages.append(row)
  return "[" + ",".join(pages) + "]"


def run_media_operator(
  operator: str, value: object, *options: object, should_stop: Callable[[], bool]
) -> str | bytes | None:
  """Run a media operation in an isolated process with a time limit.

  Raises:
    MediaOperatorError: The worker fails, times out, or returns an invalid result.
  """
  data = _image_blob(value) if operator == "AI.IMAGE" else _blob(value, operator)
  if any(type(option) is not int for option in options):
    raise MediaOperatorError(f"{operator} page and size arguments must be integers.")
  if should_stop():
    return None
  env = {"PATH": os.defpath}
  if "SystemRoot" in os.environ:
    env["SystemRoot"] = os.environ["SystemRoot"]
  command = [sys.executable, "-I", "-B", __file__, operator, json.dumps(options)]
  limit = time.monotonic() + _MAX_MEDIA_SECONDS
  with subprocess.Popen(
    command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env
  ) as worker:
    request: bytes | None = data
    try:
      while not should_stop():
        remaining = limit - time.monotonic()
        if remaining <= 0:
          raise MediaOperatorError(f"{operator} exceeded its processing time limit.")
        try:
          output, error = worker.communicate(request, timeout=min(0.05, remaining))
          break
        except subprocess.TimeoutExpired:
          request = None
      else:
        return None
    finally:
      if worker.poll() is None:
        worker.kill()
    if worker.returncode == 3:
      return None
    if worker.returncode == 2:
      raise MediaOperatorError(error.decode("utf-8", errors="replace").strip())
    if worker.returncode != 0:
      raise MediaOperatorError(f"{operator} could not complete media processing.")
    return output if operator == "AI.IMAGE" else output.decode("utf-8")


def _media_worker() -> int:
  operator, raw_options = sys.argv[1:]
  data = sys.stdin.buffer.read(MAX_MEDIA_BYTES + 1)
  options = json.loads(raw_options)
  try:
    if operator == "AI.PARSE_DOCUMENT":
      result = parse_document(data)
    elif operator == "AI.PDF_PAGES":
      result = pdf_pages(data, *options)
    elif operator == "AI.IMAGE":
      result = resize_image(data, *options)
    elif operator == "Vision input":
      validate_image(data)
      result = ""
    else:
      return 2
  except MediaOperatorError as exc:
    print(str(exc), file=sys.stderr)
    return 2
  if result is None:
    return 3
  sys.stdout.buffer.write(result.encode("utf-8") if isinstance(result, str) else result)
  return 0


if __name__ == "__main__":
  raise SystemExit(_media_worker())
