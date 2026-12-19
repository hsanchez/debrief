---
name: sqlite-ai-sql
description: Query Debrief traces and spans with SQL and optionally classify or analyze recorded behavior with SQLite-backed model inference.
---

# Query Debrief traces

Use `ea_run_sql`. AI function calls use SQLite. Ordinary SQL uses DataFusion when no
provider is configured. Use portable predicates when a query must work in both modes.
Use `dry_run=True` to inspect the SQLite plan for an AI query.

- `traces` contains run metadata and grader outcomes. Use it for outcome counts and joins.
- `behavior_traces` contains behavior without grader outcomes. Use it for judgments about a run.
- `trace_windows` contains bounded turn excerpts for behavior judgments.
- `spans` contains individual messages, tool calls, and results. Filter on `kind`, `name`, or `trace_id`.

Apply deterministic filters before model calls. Sample a small set, inspect the returned
examples, then run the wider query. For literal text use `LIKE`. For substring regex use
`REGEXP_CONTAINS(text, pattern)` in SQLite. Alias duplicate column names in join results.

SQLite supports these model operations:

- `AI.IF(PROMPT('Does this excerpt show tool misuse? {0}', window_text))` for a boolean judgment.
- `AI.CLASSIFY(window_text, ['tool_misuse', 'other'])` for a label. Include a neutral label when appropriate.
- `AI.MAP(window_text, 'Summarize the action the agent took.', 80)` for short text.
- `AI.EXTRACT(window_text, {'finding': 'What failed?'})` for exact quotes in a JSON object.
  `AI.EXTRACT_SPAN` returns their zero-based character ranges. Read fields with `json_extract`.

With the `media` extra, `AI.PARSE_DOCUMENT(pdf)` reads embedded PDF text,
`AI.PDF_PAGES(pdf[, longest_edge[, first[, last]]])` renders a JSON array of pages and
PNG data URLs, and `AI.IMAGE(image, longest_edge)` returns a PNG or JPEG BLOB.
Choose a PDF edge from 32 to 8192 in multiples of 32. Pass a page's data URL through
`AI.IMAGE` before supplying it to a vision model. These functions run on CPU without a
model provider.

Use `ea_create_chart` with returned rows or aggregate rows to show results in the Dashboard.
For a separately saved labeling run, use `ea_classify_rows` with a candidate query providing
unique `row_id` and nonempty `input_text`. Query the saved results in `inference_labels` using
the returned run ID.
