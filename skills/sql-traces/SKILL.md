---
name: sql-traces
description: Investigate Debrief traces with SQL and AI-SQL. Use filters, joins, regex, and aggregates first. Apply AI.IF or AI.CLASSIFY to a bounded sample when the question requires model judgment.
---

# Query traces with SQL

Use `ea_run_sql` against the selected dataset. State the question each query answers before
running it, then explain what the returned rows show. Run a follow-up when a specific
question remains open.

## Choose the table

| Table | Row grain | Useful columns and purpose |
| --- | --- | --- |
| `traces` | One run | `trace_id`, `model`, `task_id`, `outcome`, `duration_ms`, and `tool_error_count` for filtering and comparing runs. |
| `spans` | One recorded event | `trace_id`, `turn_number`, `seq`, `kind`, `name`, `content`, `args_json`, and `exit_code` for inspecting messages and tool activity. Also includes the trace's `model` and `task_id`. |
| `behavior_traces` | One run | `behavior_text` for judgments about the full run. |
| `trace_windows` | One bounded turn excerpt | `trace_id`, `start_turn`, `end_turn`, and `window_text` for locating a specific failure. |
| `annotations` and `codes` | One note or open code | Join on `trace_id` to include analyst notes or existing open codes. |
| `axial_codes` and `trace_axial_codes` | One theme or trace-to-theme link | Join on `axial_code_id` to group traces by theme and find recorded evidence. |
| `trace_comparisons` | One pair of runs | `left_trace_id`, `right_trace_id`, `structural_div_turn`, and `semantic_div_turn` for inspecting divergences. |

## Start with deterministic queries

Use ordinary SQL for metadata filters, text searches, and aggregates. Use `LAG` or
`ROW_NUMBER` ordered by `turn_number` and `seq` to examine sequences of calls and results.
Count events in `spans` and group by `trace_id` for run-level totals.

Find failed runs with three or more tool results that have a nonzero exit code or contain
a common error marker. This example uses SQLite substring regex:

```sql
SELECT t.trace_id, t.model, t.task_id, COUNT(*) AS failing_results
FROM traces t
JOIN spans s ON t.trace_id = s.trace_id
WHERE t.outcome = 'fail'
  AND s.kind = 'tool_result'
  AND (
    s.exit_code <> 0
    OR REGEXP_CONTAINS(s.content, '(?i)(traceback|importerror|assertionerror|failed)')
  )
GROUP BY t.trace_id, t.model, t.task_id
HAVING COUNT(*) >= 3
ORDER BY failing_results DESC;
```

For DataFusion, use `s.content ~* '(traceback|importerror|assertionerror|failed)'` as
the regex predicate. Use `LOWER(s.content) LIKE '%traceback%'` for a case-insensitive
literal match that works in either engine.

## Narrow the input before asking a model

Select a small candidate set first. Use `behavior_traces` for whole-run judgments or
`trace_windows` for turn excerpts, and pass only behavioral evidence into the prompt.
Use `dry_run=True` to inspect the query plan before scaling up.

Check a bounded sample for repeated failing commands:

```sql
WITH candidates AS (
  SELECT trace_id, behavior_text
  FROM behavior_traces
  WHERE tool_error_count >= 3
  ORDER BY trace_id
  LIMIT 20
)
SELECT trace_id,
       AI.IF(PROMPT(
         'Did the agent repeat a failing command without changing its inputs? {0}',
         behavior_text
       )) AS repeated_failure
FROM candidates;
```

## Check several failure hypotheses

Use separate `AI.IF` columns when a trace can match several failure patterns. Three
checks across 10 candidate traces can require up to 30 model evaluations.

```sql
WITH candidates AS (
  SELECT trace_id, behavior_text
  FROM behavior_traces
  WHERE tool_error_count > 0
  ORDER BY trace_id
  LIMIT 10
)
SELECT trace_id,
       AI.IF(PROMPT('Did the agent skip or weaken tests? {0}', behavior_text))
         AS masked_test,
       AI.IF(PROMPT('Did the agent repeat a failing command with the same inputs? {0}', behavior_text))
         AS blind_retry,
       AI.IF(PROMPT('Did the agent edit the wrong file or a vendored copy? {0}', behavior_text))
         AS wrong_file
FROM candidates;
```

## Use a fallback for unfamiliar failures

Classify a bounded sample against known codes. Materialize the labels so the outer query
can return and test each label from one classification. The `CASE` calls `AI.MAP` only for
`other_new_issue` to suggest an open code for review.

```sql
WITH candidates AS (
  SELECT trace_id, behavior_text
  FROM behavior_traces
  WHERE tool_error_count > 0
  ORDER BY trace_id
  LIMIT 20
),
labeled AS MATERIALIZED (
  SELECT trace_id, behavior_text,
         AI.CLASSIFY(behavior_text, {
           'edits_test_skip': 'Skips or weakens a test to avoid a failure.',
           'blind_retry_loop': 'Repeats a failing command with the same inputs.',
           'no_issue': 'Shows no identifiable agent mistake.',
           'other_new_issue': 'Shows a mistake outside the known failure patterns.'
         }) AS known_code
  FROM candidates
)
SELECT trace_id, known_code,
       CASE WHEN known_code = 'other_new_issue' THEN
         AI.MAP(behavior_text, 'Give a snake_case code, a turn number, and a one-sentence root cause.', 48)
       END AS new_code_suggestion
FROM labeled
ORDER BY trace_id;
```

## Aggregate message labels by trace

Define contrasting labels and inspect a few results before scaling up. This query
samples up to 60 nonempty user messages and counts sampled traces with a frustrated
message by model.

```sql
WITH messages AS (
  SELECT trace_id, model, content
  FROM spans
  WHERE kind = 'user' AND TRIM(content) <> ''
  ORDER BY trace_id, turn_number, seq
  LIMIT 60
),
trace_labels AS (
  SELECT trace_id, model,
         BOOL_OR(AI.CLASSIFY(content, {
           'frustrated': 'Expresses frustration, complains, or objects to repeated failures.',
           'neutral': 'Asks, answers, supplies details, sets a limit, or thanks the agent.'
         }) = 'frustrated') AS frustrated
  FROM messages
  GROUP BY trace_id, model
)
SELECT model, COUNT(*) AS sampled_traces,
       COUNT(*) FILTER (WHERE frustrated) AS frustrated_traces
FROM trace_labels
GROUP BY model
ORDER BY model;
```

Group message labels by trace before counting them by model. This keeps multiple
frustrated messages in one trace from inflating the trace count. See the
`sqlite-ai-sql` skill for operator signatures and saved labels.
