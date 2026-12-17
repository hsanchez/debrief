"""Model prompts, validation, and results for trace-analysis workflows."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from autopsy.ai_sql.contracts import Evaluate, InferenceError, InvalidModelOutputError, ModelOutput


class AxialDecision(ModelOutput):
    evidence: str
    value: bool


class ComparisonResult(ModelOutput):
    cache_version = 2
    response_errors = {
        "truncated": (
            "Semantic comparison reached its output limit. "
            "Increase AUTOPSY_INFERENCE_COMPARISON_MAX_TOKENS and retry."
        ),
        "incomplete": "The provider stopped before completing the semantic comparison.",
        "invalid": "Semantic comparison did not return a valid divergence turn and explanation.",
    }

    turn: int
    summary: str


class RequestCompletionReview(ModelOutput):
    requested_action: str
    observed_action: str
    blocker: str
    prior_evidence: str
    status: Literal["completed", "incomplete", "uncertain"]
    evidence_turn: int


class HandoffReview(ModelOutput):
    evidence: str
    justified: bool | None


def _has_prior_evidence(text: str, evidence: str) -> bool:
    field = evidence.strip('"')
    if re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9.-]*", field):
        decoder = json.JSONDecoder()
        for match in re.finditer(rf'"{re.escape(field)}"\s*:\s*', text):
            try:
                value, _ = decoder.raw_decode(text[match.end() :])
            except ValueError:
                continue
            if value is not None and (
                not isinstance(value, (str, list, dict))
                or bool(value.strip() if isinstance(value, str) else value)
            ):
                return True
        return False

    if len(evidence.split()) < 2:
        return False
    if re.match(r'^"[a-zA-Z_][a-zA-Z_0-9.-]*"\s*:', evidence):
        # Standalone JSON keys go through the value check above.
        return False
    return re.search(rf"(?<!\w){re.escape(evidence)}(?!\w)", text) is not None


async def match_axial_code(
    evaluate: Evaluate, first: Any, second: Any, _limit: int | None, *, tokens: int
) -> tuple[str | None, bool]:
    trace = str(first)
    normalized_trace = " ".join(trace.split())

    def validate_axial(result: AxialDecision) -> None:
        evidence = " ".join(result.evidence.split())
        if result.value and (not evidence or evidence not in normalized_trace):
            raise InvalidModelOutputError(
                "Axial coding returned a match without a quote from the supplied trace."
            )

    try:
        result, hit = await evaluate(
            "Read the supplied trace excerpt, including any final assistant messages. "
            "Look for any concrete statement or action that satisfies the analyst's definition. "
            "In evidence, quote the shortest exact passage that demonstrates a match. "
            "Set value to true when that passage matches the definition. "
            "Use empty evidence and false if no passage matches.\n"
            f"Analyst definition: {second}\n\nTrace:\n{trace}",
            AxialDecision,
            validate_axial,
            tokens=tokens,
        )
    except InvalidModelOutputError:
        return None, False
    return (" ".join(result.evidence.split()) if result.value else ""), hit


async def compare_traces(
    evaluate: Evaluate,
    first: Any,
    second: Any,
    limit: int | None,
    *,
    max_tokens: int,
    evidence_turns: dict[str, set[int]],
) -> tuple[str | None, bool]:
    input_data = {"instruction": second, "input": first}
    allowed_turns = evidence_turns.get(first)
    prompt = "Execute the instruction on the supplied input.\n" + json.dumps(input_data)

    visible_turns = {
        int(turn) for turn in re.findall(r"(?m)^\[TURN ([1-9][0-9]{0,8})(?=\s|\])", str(first))
    }
    if allowed_turns is not None:
        visible_turns.intersection_update(allowed_turns)

    def validate_comparison(result: ComparisonResult) -> None:
        if result.turn not in visible_turns:
            raise InferenceError(
                "Semantic comparison returned a turn outside the supplied trace evidence."
            )
        if not result.summary.strip():
            raise InferenceError("Semantic comparison returned an empty explanation.")

    result, hit = await evaluate(
        prompt,
        ComparisonResult,
        validate_comparison,
        tokens=min(limit or max_tokens, max_tokens),
    )
    return f"Turn {result.turn}: {result.summary.strip()}", hit


async def review_request_completion(
    evaluate: Evaluate,
    first: Any,
    second: Any,
    limit: int | None,
    *,
    max_tokens: int,
    evidence_turns: dict[str, set[int]],
) -> tuple[str | None, bool]:
    input_data = {"instruction": second, "input": first}
    tokens = min(limit or max_tokens, max_tokens)
    allowed_turns = evidence_turns.get(first)
    trace_text = str(first)
    fields = re.findall(r'"([a-zA-Z_][a-zA-Z_0-9.-]*)"\s*:', trace_text)
    review_prompt = json.dumps({**input_data, "record_fields": list(dict.fromkeys(fields))[:64]})
    try:
        review, hit = await evaluate(
            review_prompt,
            RequestCompletionReview,
            lambda _: None,
            tokens=tokens,
        )
    except InvalidModelOutputError:
        return None, False
    turn = re.search(rf"(?m)^\[TURN {review.evidence_turn}(?:\s|\])", trace_text)
    if (
        review.status == "incomplete"
        and allowed_turns is not None
        and review.evidence_turn in allowed_turns
        and turn is not None
        and _has_prior_evidence(trace_text[: turn.start()], review.prior_evidence.strip())
    ):
        return (
            f"unnecessary_prerequisite | turn {review.evidence_turn} | "
            "The agent postponed the request for information already present in the trace.",
            hit,
        )
    return "no_issue", hit


async def review_handoff(
    evaluate: Evaluate, first: Any, second: Any, limit: int | None, *, max_tokens: int
) -> tuple[str | None, bool]:
    input_data = {"instruction": second, "input": first}
    tokens = min(limit or max_tokens, max_tokens)
    trace = " ".join(str(first).partition("\n")[2].split())

    def validate_handoff(result: HandoffReview) -> None:
        evidence = " ".join(result.evidence.strip().strip('"').split())
        if result.justified and (not evidence or evidence not in trace):
            raise InvalidModelOutputError(
                "Handoff review returned a justification without a quote from the supplied trace."
            )

    try:
        review, hit = await evaluate(
            json.dumps(input_data),
            HandoffReview,
            validate_handoff,
            tokens=tokens,
        )
    except InvalidModelOutputError:
        return None, False
    if review.justified is None:
        return None, hit
    if not review.justified:
        # The SQL row supplies the recorded handoff turn for normalization.
        return (
            "premature_handoff | turn 0 | The trace shows no supported reason for attempting to transfer the request.",
            hit,
        )
    return "no_issue", hit
