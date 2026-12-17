"""Shared types for SQLite AI-SQL and its model evaluators."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict


class ModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    cache_version: ClassVar[int] = 1
    response_errors: ClassVar[Mapping[str, str]] = {}


Output = TypeVar("Output", bound=ModelOutput)


class Evaluate(Protocol):
    async def __call__(
        self,
        prompt: str,
        output: type[Output],
        validate: Callable[[Output], None],
        *,
        tokens: int | None = None,
        images: tuple[str, ...] = (),
    ) -> tuple[Output, bool]: ...


# Keep the cache flag for existing handlers. Metrics come from the evaluator.
type MapHandler = Callable[[Evaluate, Any, Any, int | None], Awaitable[tuple[str | None, bool]]]


@dataclass(frozen=True)
class OperatorContext:
    evaluate: Evaluate
    max_tokens: int
    map_handler: MapHandler | None


class SQLiteQueryError(ValueError):
    """SQLite could not execute the query."""


class InferenceError(RuntimeError):
    """A provider failed to produce a usable result."""


class InvalidModelOutputError(InferenceError):
    """A successful provider request returned an unusable answer."""


class InferenceUnavailableError(RuntimeError):
    """Raised when a query needs a model backend that is unavailable."""


@dataclass
class ExplainSummary:
    plan_text: str
    estimated_rows: int
    estimated_tokens: int
    estimated_wall_s: float
    estimated_usd: float
    model: str
    device: str
    backend: str
