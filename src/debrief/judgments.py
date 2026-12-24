"""Model judgments on traces: prompts, evidence validation, and AI-SQL result normalization."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

from debrief.ai_sql.contracts import Evaluate, InferenceError, InvalidModelOutputError, ModelOutput

# Judgments receive trace text, not trace IDs, so log lines cannot name the trace.
logger = logging.getLogger(__name__)


class AxialDecision(ModelOutput):
  evidence: str
  value: bool


class ComparisonResult(ModelOutput):
  cache_version = 2
  response_errors = {
    "truncated": (
      "Semantic comparison reached its output limit. "
      "Increase DEBRIEF_INFERENCE_COMPARISON_MAX_TOKENS and retry."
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
  except InvalidModelOutputError as exc:
    logger.warning("Discarded axial coding judgment: %s", exc)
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
  """Locate a semantic divergence at a turn visible in the supplied evidence.

  Raises:
    InferenceError: The provider fails or returns an invalid turn or summary.
  """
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
  except InvalidModelOutputError as exc:
    logger.warning("Discarded request-completion review: %s", exc)
    return None, False
  if review.status == "uncertain":
    logger.info("Request-completion review was uncertain; recording no issue.")
  if review.status != "incomplete":
    return "no_issue", hit
  turn = re.search(rf"(?m)^\[TURN {review.evidence_turn}(?:\s|\])", trace_text)
  if allowed_turns is None:
    # The caller keys evidence turns by the exact trace text, so a miss is a caller bug.
    logger.warning("Discarded request-completion review: the trace has no recorded evidence turns.")
  elif review.evidence_turn not in allowed_turns:
    logger.info(
      "Discarded request-completion review: turn %d is outside the trace evidence.",
      review.evidence_turn,
    )
  elif turn is None:
    logger.info(
      "Discarded request-completion review: the trace has no header for turn %d.",
      review.evidence_turn,
    )
  elif not _has_prior_evidence(trace_text[: turn.start()], review.prior_evidence.strip()):
    logger.info(
      "Discarded request-completion review: the cited information is not before turn %d.",
      review.evidence_turn,
    )
  else:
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
  except InvalidModelOutputError as exc:
    logger.warning("Discarded handoff review: %s", exc)
    return None, False
  if review.justified is None:
    logger.info("Handoff review could not decide; recording the review as unavailable.")
    return None, hit
  if not review.justified:
    # The SQL row supplies the recorded handoff turn for normalization.
    return (
      "premature_handoff | turn 0 | The trace shows no supported reason for attempting to transfer the request.",
      hit,
    )
  return "no_issue", hit


AXIAL_TRACE_GAP = "\n[... middle of trace omitted ...]\n"


def parse_ai_open_code_text(text: str, default_turn: int = 0) -> tuple[str, int, str]:
  """Parse AI.MAP open-code output (`slug | turn N | explanation` or `slug: explanation`)."""
  raw = (text or "").strip()
  if not raw:
    return ("", default_turn, "")

  if "|" in raw:
    parts = [p.strip() for p in raw.split("|", 2)]
    slug = re.sub(r"[^a-z0-9_]+", "_", parts[0].lower()).strip("_")[:64]
    turn = default_turn
    explanation = ""
    if len(parts) >= 2:
      m = re.search(r"(\d+)", parts[1])
      if m:
        turn = int(m.group(1))
      else:
        explanation = parts[1]
    if len(parts) == 3:
      explanation = parts[2]
    return (slug or "unspecified_issue", turn, explanation)

  if ":" in raw:
    left, right = raw.split(":", 1)
    slug = re.sub(r"[^a-z0-9_]+", "_", left.lower()).strip("_")[:64]
    m = re.search(r"\bturn\s+(\d+)\b", right, re.IGNORECASE)
    turn = int(m.group(1)) if m else default_turn
    return (slug or "unspecified_issue", turn, right.strip())

  slug = re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_")[:48] or "unspecified_issue"
  return (slug, default_turn, raw)


def normalize_open_code_row(
  row: dict[str, Any], row_lookup: dict[str, dict[str, Any]]
) -> dict[str, Any]:
  """Normalize a raw AI-SQL row (AI.MAP / AI.CLASSIFY) into Debrief's open-code schema."""
  if "state" in row and "raw_code" in row:
    return row

  trace_id = str(row.get("trace_id") or "")
  src = row_lookup.get(trace_id) or {}
  start_turn = int(row.get("start_turn") or 0)
  end_turn = int(row.get("end_turn") or 0)
  default_turn = (
    start_turn if start_turn > 0 else (max(1, int(src.get("turn_count") or 1) - 1) if src else 0)
  )

  known_code = (row.get("known_code") or "").strip()
  open_code_text = (row.get("open_code") or "").strip()
  evidence_quote = (row.get("evidence_quote") or "").strip()

  def _clamp_window_turn(t_val: int) -> int:
    if 0 < start_turn <= end_turn and not start_turn <= t_val <= end_turn:
      return start_turn
    return t_val

  if known_code.lower() == "no_issue":
    return {
      "trace_id": trace_id,
      "state": "no_issue",
      "raw_code": "",
      "explanation": "Classified as no behavioral issue by AI.CLASSIFY.",
      "evidence_turn": 0,
      "evidence_quote": "",
    }

  if known_code and known_code.lower() != "other_new_issue":
    slug = re.sub(r"[^a-z0-9_]+", "_", known_code.lower()).strip("_")
    turn = _clamp_window_turn(default_turn)
    if evidence_quote and src.get("behavior_text"):
      turn = _clamp_window_turn(
        _locate_quote_turn(src.get("behavior_text", ""), evidence_quote, default_turn)
      )
    return {
      "trace_id": trace_id,
      "state": "coded",
      "raw_code": slug,
      "explanation": f"Matched existing open code `{slug}` via AI.CLASSIFY.",
      "evidence_turn": turn,
      "evidence_quote": evidence_quote,
    }

  slug, turn, explanation = parse_ai_open_code_text(open_code_text, default_turn=default_turn)
  if not slug or slug == "no_issue":
    return {
      "trace_id": trace_id,
      "state": "no_issue",
      "raw_code": "",
      "explanation": explanation or "No behavioral issue detected.",
      "evidence_turn": 0,
      "evidence_quote": "",
    }
  return {
    "trace_id": trace_id,
    "state": "coded",
    "raw_code": slug,
    "explanation": explanation or open_code_text,
    "evidence_turn": _clamp_window_turn(turn),
    "evidence_quote": evidence_quote,
  }


def _locate_quote_turn(outcome_text: str, quote: str, default_turn: int) -> int:
  if not outcome_text or not quote:
    return default_turn
  needle = quote.strip().lower()[:60]
  parts = re.split(r"\[turn\s+(\d+)[^\]]*\]", outcome_text.lower())
  for i in range(1, len(parts) - 1, 2):
    if needle in parts[i + 1]:
      return int(parts[i])
  return default_turn


def _axial_quote_turn(trace: str, quote: str) -> int:
  """Locate a verified quote in a single unambiguous turn of the excerpt."""
  turns = set()
  for section in trace.split(AXIAL_TRACE_GAP):
    parts = re.split(r"(?m)(^\[TURN (\d{1,9})[^\]\n]*\])", section)
    for i in range(1, len(parts), 3):
      if quote in " ".join((parts[i] + parts[i + 2]).split()):
        turns.add(int(parts[i + 1]))
  return next(iter(turns)) if len(turns) == 1 else 0


def normalize_axial_apply_row(
  row: dict[str, Any],
  axial_codes: list[dict[str, Any]],
  row_lookup: dict[str, dict[str, Any]],
) -> dict[str, Any]:
  """Unpack axial quotes and unavailable decisions into links."""
  if "matches" in row:
    return row

  trace_id = str(row.get("trace_id") or "")
  src = row_lookup.get(trace_id) or {}
  matches: list[dict[str, Any]] = []
  unavailable = []
  for ac in axial_codes:
    col = f"ax_{ac['slug']}"
    evidence_quote = row.get(col)
    if evidence_quote is None:
      for key, value in row.items():
        if key.lower() == col.lower():
          evidence_quote = value
          break
    if not isinstance(evidence_quote, str):
      unavailable.append(ac["axial_code_id"])
    elif evidence_quote:
      evidence_turn = _axial_quote_turn(src.get("span_window") or "", evidence_quote)
      matches.append(
        {
          "axial_code_id": ac["axial_code_id"],
          "axial_slug": ac["slug"],
          "confidence": 1.0,
          "evidence_turn": evidence_turn,
          "evidence_quote": evidence_quote,
        }
      )
  return {"trace_id": trace_id, "matches": matches, "unavailable": unavailable}


def normalize_divergence_row(
  row: dict[str, Any], pair_lookup: dict[tuple[str, str], dict[str, Any]]
) -> dict[str, Any]:
  """Normalize an AI.MAP divergence row."""
  if "structural_div_turn" in row and "semantic_div_turn" in row:
    return row
  left_id = str(row.get("left_trace_id") or "")
  right_id = str(row.get("right_trace_id") or "")
  pair = pair_lookup.get((left_id, right_id)) or {}
  structural_turn = int(pair.get("structural_div_turn") or 1)
  summary = str(row.get("divergence_summary") or "").strip()
  m = re.search(r"\bturn\s+(\d+)\b", summary, re.IGNORECASE)
  semantic_turn = int(m.group(1)) if m else structural_turn
  return {
    "left_trace_id": left_id,
    "right_trace_id": right_id,
    "task_id": str(row.get("task_id") or pair.get("left", {}).get("task_id") or ""),
    "structural_div_turn": structural_turn,
    "semantic_div_turn": semantic_turn,
    "divergence_summary": summary,
  }


def normalize_batch(
  rows: list[dict[str, Any]],
  task_kind: str,
  context: dict[str, Any],
) -> list[dict[str, Any]]:
  """Shape workflow rows using source rows, axial codes, or trace pairs from context."""
  is_review = task_kind in ("request_completion", "handoff_review")
  if is_review or task_kind in ("open_code", "axial_apply"):
    lookup = {row["trace_id"]: row for row in context.get("rows", []) if "trace_id" in row}
    if task_kind == "axial_apply":
      axial_codes = context.get("axial_codes", [])
      return [normalize_axial_apply_row(row, axial_codes, lookup) for row in rows]
    return [
      {"trace_id": row["trace_id"], "state": "review_unavailable"}
      if is_review and row["open_code"] is None
      else normalize_open_code_row(row, lookup)
      for row in rows
    ]
  if task_kind == "divergence":
    pair_lookup = {
      (p["left"]["trace_id"], p["right"]["trace_id"]): p for p in context.get("pairs", [])
    }
    return [normalize_divergence_row(r, pair_lookup) for r in rows]
  return rows
