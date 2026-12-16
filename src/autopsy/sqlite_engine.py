"""Execute Quail-style AI queries on a private SQLite connection."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Callable, Generator
from contextlib import closing
from functools import partial
from secrets import token_bytes
from threading import Event
from typing import Any, cast

import pyarrow as pa
import regex

from autopsy.media import (
    MediaOperatorError,
    run_media_operator,
)
from autopsy.multimodal import ImagePrompt, pack_prompt, unpack_input, validate_attachments

MODEL_ARITIES = {
    "AI_FILTER": (1,),
    "AI_CLASSIFY": (2,),
    "AI_MAP": (2, 3),
    "AI_EXTRACT": (2,),
    "AI_EXTRACT_SPAN": (2,),
}
MEDIA_ARITIES = {
    "AI_PARSE_DOCUMENT": (1,),
    "AI_PDF_PAGES": (1, 2, 3, 4),
    "AI_IMAGE": (2,),
}
AI_FUNCTIONS = {
    "IF": "AI_FILTER",
    **{
        name.removeprefix("AI_"): name
        for name in (*MODEL_ARITIES, *MEDIA_ARITIES)
        if name != "AI_FILTER"
    },
}
_AI_ALIASES = "|".join(sorted((*MODEL_ARITIES, *MEDIA_ARITIES), key=len, reverse=True))
SQL_TOKEN = re.compile(
    r"""--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'|"(?:[^"]|"")*"|`(?:[^`]|``)*`"""
    r"""|\[\s*[\w ]+\s*\]|(?P<ai_operator>\bAI\s*\.\s*[A-Za-z_][A-Za-z_0-9]*\b)(?=\s*\()"""
    rf"""|(?P<ai_udf>\b(?:{_AI_ALIASES})\b)(?=\s*\()"""
    r"""|\bILIKE\b|\[|\]|\{|\}|:""",
    re.DOTALL | re.IGNORECASE,
)


MAX_SQL_INPUT_BYTES = 128 * 1024 * 1024
MAX_SQL_VALUE_BYTES = 8 * 1024 * 1024
MAX_SQL_RESULT_BYTES = 16 * 1024 * 1024
MAX_SQL_RESULT_ROWS = 10_000


class SQLiteQueryError(ValueError):
    """SQLite could not execute the query."""


def is_ai_sql(sql: str) -> bool:
    """Recognize AI calls outside quoted text and comments."""
    return any(match.lastgroup in {"ai_operator", "ai_udf"} for match in SQL_TOKEN.finditer(sql))


def translate_sql(sql: str) -> str:
    """Adapt Quail function names and literal lists to SQLite syntax."""

    object_depth = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal object_depth
        token = match[0]
        if match.lastgroup == "ai_operator":
            name = token.split(".", 1)[1].strip().upper()
            if name not in AI_FUNCTIONS:
                raise SQLiteQueryError(f"AI.{name} is unavailable in the SQLite engine.")
            return AI_FUNCTIONS[name]
        if token == "{":
            object_depth += 1
            return "json_object("
        if token == "}":
            object_depth -= 1
            return ")"
        if token == ":" and object_depth:
            return ","
        return {"[": "json_array(", "]": ")", "ILIKE": "LIKE"}.get(token.upper(), token)

    return SQL_TOKEN.sub(replace, sql)


def _prompt(
    tag: bytes, check_image: Callable[[bytes], object], template: str | None, *values: Any
) -> str | bytes | None:
    if template is None or any(value is None for value in values):
        return None
    images: list[str] = []

    def substitute(match: re.Match[str]) -> str:
        index = int(match[1])
        if index >= len(values):
            raise SQLiteQueryError(f"PROMPT placeholder {{{index}}} has no matching argument.")
        value = unpack_input(values[index], tag, check_image)
        if isinstance(value, ImagePrompt):
            images.extend(value.images)
            validate_attachments(images)
            return value.text
        return str(value)

    try:
        text = re.sub(r"\{([0-9]+)\}", substitute, str(template))
        return pack_prompt(text, tuple(images), tag)
    except ValueError as exc:
        raise SQLiteQueryError(str(exc)) from None


class _BoolOr:
    def __init__(self) -> None:
        self.value: bool | None = None

    def step(self, value: Any) -> None:
        if value is not None:
            self.value = bool(value) or bool(self.value)

    def finalize(self) -> bool | None:
        return self.value


class _BoolAnd(_BoolOr):
    def step(self, value: Any) -> None:
        if value is not None:
            self.value = bool(value) and self.value is not False


def _match(
    pattern: str | bytes | None, text: str | bytes | None, *, full: bool = False
) -> bool | None:
    if pattern is None or text is None:
        return None
    if len(pattern) > 4096:
        raise SQLiteQueryError("Regular expression pattern exceeds 4096 characters.")
    match = regex.fullmatch if full else regex.search
    try:
        if isinstance(pattern, str) and isinstance(text, str):
            return match(pattern, text, flags=regex.VERSION0, timeout=0.1) is not None
        if isinstance(pattern, bytes) and isinstance(text, bytes):
            return match(pattern, text, flags=regex.VERSION0, timeout=0.1) is not None
        raise SQLiteQueryError("Regular expression inputs must both be text or both be bytes.")
    except TimeoutError:
        raise SQLiteQueryError("Regular expression exceeded its execution time limit.") from None


def _identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _affinity(dtype: pa.DataType) -> str:
    if pa.types.is_boolean(dtype) or pa.types.is_integer(dtype):
        return "INTEGER"
    if pa.types.is_floating(dtype):
        return "REAL"
    if pa.types.is_binary(dtype) or pa.types.is_large_binary(dtype):
        return "BLOB"
    return "TEXT"


def _value(value: Any) -> str | bytes | int | float | None:
    if value is None or isinstance(value, (str, bytes, int, float)):
        if isinstance(value, int) and value.bit_length() > 63 and value != -(2**63):
            return str(value)
        return value
    if isinstance(value, (list, dict)):
        return json.dumps(value, default=str)
    return str(value)


def _register_tables(
    connection: sqlite3.Connection,
    tables: dict[str, pa.Table],
    *,
    load: bool,
    should_stop: Callable[[], bool],
) -> None:
    for name, table in tables.items():
        if should_stop():
            return
        quoted = _identifier(name)
        columns = ", ".join(
            f"{_identifier(field.name)} {_affinity(field.type)}" for field in table.schema
        )
        connection.execute(f"CREATE TABLE {quoted} ({columns})")
        if load:
            placeholders = ", ".join("?" for _ in table.schema)
            for batch in table.to_batches(max_chunksize=1024):
                if should_stop():
                    return
                connection.executemany(
                    f"INSERT INTO {quoted} VALUES ({placeholders})",
                    (
                        tuple(_value(row[field]) for field in batch.schema.names)
                        for row in batch.to_pylist()
                    ),
                )


def _authorize(
    action: int,
    first: str | None,
    second: str | None,
    database: str | None,
    source: str | None,
) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and second != "load_extension":
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def query_batches(
    sql: str,
    tables: dict[str, pa.Table],
    *,
    infer: Callable[..., Any] | None = None,
    batch_size: int = 64,
    explain: bool = False,
    stop: Event | None = None,
    deadline: float | None = None,
) -> Generator[tuple[list[str], list[dict[str, Any]]], None, None]:
    """Run one read-only query and yield its columns and batches of rows."""
    stop = stop or Event()
    callback_error: Exception | None = None
    # A row cannot impersonate a prompt produced by this SQLite connection.
    prompt_tag = b"\x00" + token_bytes(32)
    media_calls = 0

    def timed_out() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    def should_stop() -> bool:
        return stop.is_set() or timed_out()

    def wrap(function: Callable[..., Any]) -> Callable[..., Any]:
        def call(*arguments: Any) -> Any:
            nonlocal callback_error
            try:
                return function(*arguments)
            except Exception as exc:
                callback_error = exc
                raise

        return call

    def model_function(name: str) -> Callable[..., Any]:
        def call(*arguments: Any) -> Any:
            if any(argument is None for argument in arguments):
                return None
            if infer is None:
                raise SQLiteQueryError("Configure a model provider before running AI functions.")
            if name in {"AI_FILTER", "AI_CLASSIFY", "AI_MAP"}:
                try:
                    arguments = (
                        unpack_input(arguments[0], prompt_tag, check_image),
                        *arguments[1:],
                    )
                except ValueError as exc:
                    raise SQLiteQueryError(str(exc)) from None
            return infer(name, *arguments)

        return wrap(call)

    def media_function(operator: str) -> Callable[..., Any]:
        def call(*arguments: Any) -> Any:
            nonlocal media_calls
            if any(argument is None for argument in arguments) or should_stop():
                return None
            if media_calls >= 64:
                raise SQLiteQueryError("Media SQL accepts at most 64 operations per query.")
            media_calls += 1
            try:
                return run_media_operator(operator, *arguments, should_stop=should_stop)
            except MediaOperatorError as exc:
                raise SQLiteQueryError(str(exc)) from None

        return wrap(call)

    check_image = media_function("Vision input")

    try:
        # Only one worker operation uses the connection at a time. Batch pulls may use different threads.
        with closing(sqlite3.connect(":memory:", check_same_thread=False)) as connection:
            if deadline is not None:
                if (
                    not explain
                    and sum(table.nbytes for table in tables.values()) > MAX_SQL_INPUT_BYTES
                ):
                    raise SQLiteQueryError(
                        "SQL inputs exceed the size limit. Query a smaller dataset."
                    )
                connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_SQL_VALUE_BYTES)
            _register_tables(connection, tables, load=not explain, should_stop=should_stop)
            if timed_out():
                raise SQLiteQueryError("SQLite query exceeded its time limit.")
            if stop.is_set():
                return
            connection.set_authorizer(_authorize)
            connection.set_progress_handler(should_stop, 1000)
            connection.create_function(
                "PROMPT", -1, wrap(partial(_prompt, prompt_tag, check_image)), deterministic=True
            )
            connection.create_function(
                "REGEXP_CONTAINS", 2, wrap(lambda text, pattern: _match(pattern, text))
            )
            connection.create_function(
                "REGEXP_LIKE", 2, wrap(lambda text, pattern: _match(pattern, text, full=True))
            )
            connection.create_function("REGEXP", 2, wrap(_match))
            # SQLite accepts None from finalize() as SQL NULL, despite the int-only stub.
            register_bool_aggregate = cast(
                Callable[[str, int, type[_BoolOr]], None], connection.create_aggregate
            )
            register_bool_aggregate("BOOL_OR", 1, _BoolOr)
            register_bool_aggregate("BOOL_AND", 1, _BoolAnd)
            for name, arities in MODEL_ARITIES.items():
                for arity in arities:
                    connection.create_function(name, arity, model_function(name))
            for name, arities in MEDIA_ARITIES.items():
                function = media_function("AI." + name.removeprefix("AI_"))
                for arity in arities:
                    connection.create_function(name, arity, function, deterministic=True)
            translated = translate_sql(sql)
            if explain:
                translated = "EXPLAIN QUERY PLAN " + translated
            cursor = connection.execute(translated)
            columns = [column[0] for column in cursor.description]
            if len(set(columns)) != len(columns):
                raise SQLiteQueryError(
                    "Result column names must be unique. Add aliases to disambiguate them."
                )
            column_bytes = sum(len(column.encode()) + 4 for column in columns)
            fetched = result_bytes = 0
            while not should_stop():
                rows = []
                for _ in range(max(1, batch_size)):
                    row = cursor.fetchone()
                    if row is None:
                        break
                    fetched += 1
                    if deadline is not None:
                        result_bytes += column_bytes + sum(
                            len(v.encode())
                            if isinstance(v, str)
                            else 4 * ((len(v) + 2) // 3) + 40
                            if isinstance(v, bytes)
                            else 8
                            for v in row
                        )
                        if fetched > MAX_SQL_RESULT_ROWS or result_bytes > MAX_SQL_RESULT_BYTES:
                            raise SQLiteQueryError(
                                "SQL results exceed the size limit. Add a LIMIT or aggregate the results."
                            )
                    rows.append(dict(zip(columns, row)))
                if rows or fetched == 0:
                    yield columns, rows
                if len(rows) < max(1, batch_size):
                    break
            if timed_out():
                raise SQLiteQueryError("SQLite query exceeded its time limit.")
    except sqlite3.Error as exc:
        if callback_error is not None:
            raise callback_error from None
        if timed_out():
            raise SQLiteQueryError("SQLite query exceeded its time limit.") from None
        raise SQLiteQueryError(str(exc)) from exc
