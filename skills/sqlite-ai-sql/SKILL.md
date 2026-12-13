---
name: sqlite-ai-sql
description: Query Autopsy traces and spans with SQL and optionally classify or analyze recorded behavior with SQLite-backed model inference.
---

# Query Autopsy traces

Use `ea_run_sql`. With a provider configured, it runs SQLite SQL and AI functions. With no
provider configured, ordinary SQL uses DataFusion. Use portable predicates when a query
must work in both modes. Use `dry_run=True` to inspect the SQLite plan for an AI query.

- `traces` contains run metadata and grader outcomes. Use it for outcome counts and joins.
- `behavior_traces` contains behavior without grader outcomes. Use it for judgments about a run.
- `trace_windows` contains bounded turn excerpts for behavior judgments.
- `spans` contains individual messages, tool calls, and results. Filter on `kind`, `name`, or `trace_id`.

Apply deterministic filters before model calls. Sample a small set, inspect the returned
examples, then run the wider query. For literal text use `LIKE`. For substring regex use
`REGEXP_CONTAINS(text, pattern)` in SQLite. Alias duplicate column names in join results.

SQLite supports three model operations:

- `AI.IF(PROMPT('Does this excerpt show tool misuse? {0}', window_text))` for a boolean judgment.
- `AI.CLASSIFY(window_text, ['tool_misuse', 'other'])` for a label. Include a neutral label when appropriate.
- `AI.MAP(window_text, 'Summarize the action the agent took.', 80)` for short text.

Use `ea_create_chart` with returned rows or aggregate rows to show results in the Dashboard.
For a separately saved labeling run, use `ea_classify_rows` with a candidate query providing
unique `row_id` and nonempty `input_text`. Query the saved results in `inference_labels` using
the returned run ID.
