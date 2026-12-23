# Debrief

Debrief helps you find failure patterns in LLM agent traces. Read failed traces and write notes on individual turns. Debrief uses those notes to label similar traces with open codes and group them into broader failure categories called axial codes. Use a hosted or local model for analysis and chat with Claude Code to create interactive Mosaic charts.

![Traces table with turn sparklines, open codes, and axial code filters](assets/traces.png)

## Quickstart

You need Python 3.12–3.14, [`uv`](https://docs.astral.sh/uv/), and Node.js 18+. Clone the repository, install dependencies, build the web viewer, and run the demo:

```bash
git clone https://github.com/hsanchez/debrief.git
cd debrief
uv sync
cd web && npm install && npm run build && cd ..
uv run --no-sync debrief demo
```

`debrief demo` downloads 834 paired traces from [`AgentSuite/tau2-bench-trajectories`](https://huggingface.co/datasets/AgentSuite/tau2-bench-trajectories) (278 Airline, Retail, and Telecom tasks across GPT-5, Claude 4.5 Sonnet, and Gemini 2.5 Pro). Pass `--source dtap`, `--source resolvebench`, or `--source wildclawbench` to load a different public benchmark. The demo opens the web viewer at `http://127.0.0.1:8420`.

Development defaults to Python 3.14 and includes the media and PostgreSQL extras for the checks. To use Python 3.12, pass `--python 3.12` to `uv sync` and `uv run`. Run `./tools/install.sh` to install dependencies and pass options such as `--extra vertex` to `uv sync`. Run `uv run prek run --all-files` and `uv run pytest` to check changes. To also run the live PostgreSQL tests, set `DEBRIEF_TEST_POSTGRES_URI` to a disposable database. The tests replace its `debrief_live` schema.

After updating an existing checkout, run `uv sync` to install the new commands. Use `uv run debrief serve` to open your datasets. The default data directory is `~/.debrief`. Set `DEBRIEF_STORAGE_URI` to use a different location. If you import Debrief modules directly from Python, use `debrief` as the package name.

Configure app settings with `DEBRIEF_*` variables in the shell or in `.env`. Shell exports take precedence over `.env`.

Local dataset imports coordinate across processes with a file lock.

Run one Debrief writer process per remote dataset. CLI clients can submit concurrent uploads to that writer with `debrief push`. Add cross-process write coordination before deploying multiple writer replicas or allowing independent `debrief import` processes to write directly to the same remote dataset. See [ADR 001](docs/decisions/001-single-writer-remote-imports.md).

## Configure model inference

If upgrading from Quail or Modal, use the provider settings below to replace your old connection settings.
You can remove the old `quail_connection.json` from the storage directory when you finish retiring that connection.

Set `DEBRIEF_INFERENCE_PROVIDER` and `DEBRIEF_INFERENCE_MODEL` before launching Debrief.
SQLite runs Debrief's AI-SQL with the configured model for open coding, axial coding, and semantic comparison. Existing
datasets use the same LanceDB tables, and Debrief reuses validated model outputs
from `inference.sqlite3` in the storage directory. Set `DEBRIEF_INFERENCE_CACHE_PATH`
to choose another location. This file stores cached answers and saved classifications.
Deleting it deletes both. Newly created files are private to the process user.

| Provider value | Configuration |
| --- | --- |
| `openai` | Set `OPENAI_API_KEY` and select a model that supports structured outputs. |
| `anthropic` | Set `ANTHROPIC_API_KEY` and select a model that supports structured outputs. |
| `vertex` | Run `uv sync --extra vertex`, configure Application Default Credentials, and set `DEBRIEF_INFERENCE_VERTEX_PROJECT` and `DEBRIEF_INFERENCE_VERTEX_LOCATION` (default `global`). |
| `openai-compatible` | Set `DEBRIEF_INFERENCE_BASE_URL` to the API base, such as `http://localhost:11434/v1` for Ollama. Set `DEBRIEF_INFERENCE_API_KEY` if required. Set `DEBRIEF_INFERENCE_JSON_MODE=true` for endpoints that support JSON mode without structured outputs. |

Set `DEBRIEF_INFERENCE_COMPARISON_MAX_TOKENS` to adjust the output budget for SQLite-backed semantic comparisons (96 by default).

For short traces that span multiple windows and receive no open code, SQLite-backed open coding also checks whether the agent postponed a request for information already in the trace. This second pass adds one model evaluation per eligible trace, uses at most 180 output tokens and requires `DEBRIEF_INFERENCE_MAX_TOKENS` to be at least 128.

SQLite-backed open coding runs one extra model review for eligible short uncoded traces with a recorded human transfer attempt, including single-window traces. It assesses the behavior leading up to the first transfer attempt with a budget of up to 96 output tokens. Inconclusive reviews appear separately in the trace filters. A failed operation counts as an open code when the record shows an avoidable error in how the agent handled it.

Provider-backed axial coding evaluates the recorded trace excerpt against the analyst's definition and saves a quote for each accepted match. If a decision is unusable, the run records it as unavailable and preserves any existing link for that decision.

Cloud providers receive the trace text needed for the selected analysis. Point the
OpenAI-compatible adapter at a local server to process it locally.

With a model provider configured, use the SQL API or `ea_run_sql` for ordinary SQLite SQL and queries with
`AI.IF`, `AI.CLASSIFY`, and `AI.MAP`. SQLite evaluates joins, filters, aggregates, and CTEs.
The SQL functions call the configured model as needed and cache validated answers.
A dry run returns SQLite's query plan without running inference.
Ad hoc SQL has a 120-second time limit and a ceiling of 500 AI evaluations, including cached
answers. Override these with `DEBRIEF_INFERENCE_SQL_TIMEOUT_S` and
`DEBRIEF_INFERENCE_SQL_AI_LIMIT`. Alias duplicate column names in join results.

Debrief checks the browser origin on model-backed API requests. For a non-loopback bind, set
`DEBRIEF_API_TOKEN` and send it as a Bearer token. For remote access to the web UI,
use a reverse proxy that authenticates users and adds the token to upstream API requests.
Setting the token also requires it on loopback HTTP requests.

```sql
WITH candidates AS (
    SELECT trace_id, window_text
    FROM trace_windows
    LIMIT 50
)
SELECT trace_id, AI.CLASSIFY(window_text, ['tool_misuse', 'other']) AS label
FROM candidates
WHERE AI.IF(PROMPT('Is there a behavioral failure in this window? {0}', window_text))
```

`PROMPT` sends the question with each `{n}` replaced by `[input n]`, followed by the values
as a JSON object. Row text stays separate from the question, which reduces prompt
injection without preventing it. Use `PROMPT` instead of `||` to put row values into a
model question.

`AI.EXTRACT(text, {'field': 'Question'})` returns exact quotes in a JSON object.
`AI.EXTRACT_SPAN` returns the same fields with zero-based character offsets and an
exclusive end. When a quote occurs more than once, the span identifies its first occurrence.
Use `json_extract(result, '$.field')` to read a field. Missing answers are JSON null.
Extraction accepts up to 128 KiB of text and 16 KiB of questions per call.
SQLite evaluates model calls sequentially within each statement.

Install the CPU-only media extra with `uv sync --inexact --extra media`.
Run the media tests with `uv run --extra dev --extra media pytest`.
The media operators accept BLOBs and run without a configured model.
HTTP access to media SQL follows the same origin and token rules as model-backed SQL.

- `AI.PARSE_DOCUMENT(pdf)` extracts embedded PDF text and separates pages with form feeds.
  It reads up to 64 pages. Scanned pages with no embedded text return empty page text.
- `AI.PDF_PAGES(pdf[, longest_edge[, first[, last]]])` returns a JSON array of numbered
  pages and PNG data URLs. Defaults are 1536 pixels, page 1, and the end of the document.
  Choose an edge from 32 to 8192 pixels in multiples of 32. Read individual pages with
  `json_each`. Each PDF call accepts at most 64 pages and 8 MiB of output.
- `AI.IMAGE(image, longest_edge)` accepts PNG or JPEG BLOBs or data URLs. It returns a BLOB
  in the original format, unchanged when the image already fits the requested size.
  Unreadable BLOBs return SQL NULL. HTTP JSON, JSONL, CSV, and MCP encode returned BLOBs as data URLs.

Pass an image BLOB to `AI.MAP`, `AI.CLASSIFY`, or `AI.IF(PROMPT(...))` with a vision-capable
model. For a rendered PDF page, convert its data URL to a BLOB with
`AI.IMAGE(json_extract(page.value, '$.image'), 1024)`. A vision prompt accepts up to
eight images and 8 MiB of encoded attachments. Media operations have a 30-second
time limit per call and a 64-operation limit per query.

For ad hoc classification, use `ea_classify_rows` or
`POST /api/v1/datasets/<dataset>/classify`. Supply candidate `sql` that selects
distinct `row_id` and nonempty `input_text` values, plus a `labels` object that
maps labels to definitions. For example:

```json
{
  "sql": "SELECT span_id AS row_id, content AS input_text FROM spans WHERE kind = 'user' AND TRIM(content) <> '' ORDER BY span_id LIMIT 50",
  "labels": {"frustrated": "The user expresses frustration", "neutral": "No expressed frustration"},
  "limit": 50
}
```

Set `dry_run` to preview the candidate count. Query saved labels using the returned run ID. If a provider fails, rerun the same request to reuse any results that already passed validation.

```sql
SELECT label, COUNT(*) FROM inference_labels
WHERE run_id = '<run_id>'
GROUP BY label
```

Trace browsing, imports, notes, charts, and ordinary DataFusion SQL remain available
without a configured model. Use `debrief serve --model <name>` to override the configured
model for a run.

## Workflow

1. **Read traces and write notes.** Open any failed trace in the web viewer to inspect turns, tool calls, and exit codes. Click `+ Note` beside a turn to record a failure you spot.

![Trace reader with turn-aligned notes and open code](assets/trace-reader.png)

2. **Compare paired traces.** Select two traces from the same task to inspect shared opening turns side by side. The compare view highlights the first turn where the two models diverge.

![Side-by-side compare view showing shared turns and the first divergent turn](assets/compare.png)

3. **Run open coding and axial coding.** Debrief uses your notes to guide model judgments over 4-turn windows and hides grader labels (pass or fail) from the LLM. Review the generated open codes, group open codes into axial codes, and filter traces by axial code, model, or turn count.

![Axial codes table and cross-filtered charts](assets/axial-codes.png)

4. **Build charts with Claude Code.** Ask Claude Code to create interactive [Mosaic](https://idl.uw.edu/mosaic/) charts in the **Dashboard** tab. Drag chart cards onto the dashboard to pin and reorder charts.

![Dashboard tab with agent chat and pinned Mosaic charts](assets/dashboard.png)

## Import Your Own Traces

Debrief imports files, folders, and `.zip` archives from Claude Code (`~/.claude/projects/`), Codex CLI (`~/.codex/sessions/`), Cursor (`~/.cursor/`), OpenTelemetry (OTLP JSON), Langfuse, Braintrust, and generic JSONL. Upload files with **Upload traces** in the web viewer, or import files from the command line:

```bash
uv run --no-sync debrief import ~/.claude/projects/my-project/ --dataset my-traces
uv run --no-sync debrief serve
```

## Analyze traces in SQLite

Use `query-sqlite` to run one AI-SQL statement against an existing SQLite file. Qualify
source tables with `local`. Debrief opens the file read-only and SQLite uses its indexes
without copying tables into memory. The [ad hoc SQL limits](#configure-model-inference)
apply.

For a database with `trace_spans(span_id, kind, exit_code, error_text)`, save this query
as `analysis.sql`:

```sql
WITH candidates AS (
  SELECT span_id, error_text
  FROM local.trace_spans
  WHERE kind = 'tool_result' AND exit_code <> 0
  ORDER BY span_id
  LIMIT 20
)
SELECT span_id, AI.IF(PROMPT('Does this error report a timeout? {0}', error_text)) AS timeout
FROM candidates;
```

```bash
uv run --no-sync debrief query-sqlite traces.db analysis.sql --explain
uv run --no-sync debrief query-sqlite traces.db analysis.sql
```

`--explain` returns SQLite's query plan without running inference. Queries that call a model
use the configured [model provider](#configure-model-inference).

## Analyze traces in PostgreSQL

Set `DEBRIEF_POSTGRES_URI` in the shell or `.env` for a PostgreSQL role with read access
to the intended source tables or views. Debrief's read-only transaction guards against
mistakes. Grant the role only `SELECT` so PostgreSQL enforces it. The `postgres` extra
installs the ADBC driver and SQL parser. For remote connections, configure
`sslmode=verify-full` and a trusted CA.
See the [PostgreSQL TLS documentation](https://www.postgresql.org/docs/current/libpq-ssl.html).

Source limits default to 1,000 rows, 16 MiB of Arrow data, and a 30-second statement
timeout. Change them with `--max-rows`, `--max-input-mib`, and `--source-timeout`.
Debrief adds `connect_timeout=5` to the URI unless it already sets one.
Debrief checks Arrow bytes as it receives each batch, before loading rows into SQLite.
Use a view or a source query to bound large values before transfer. JSON output reports
source rows, Arrow bytes, query timings, and model calls.

### Query a named table

Use one AI-SQL file with a `pg.<schema>.<table>` reference. For a PostgreSQL
`public.trace_spans` table with `run_id`, integer `exit_code`, and `error_text`,
save this query as `analysis.sql`:

```sql
SELECT s.run_id,
       AI.IF(PROMPT('Does this error report a timeout? {0}', s.error_text)) AS timeout
FROM pg.public.trace_spans AS s
WHERE s.exit_code <> 0 AND s.error_text IS NOT NULL;
```

```bash
uv run --extra postgres debrief query-postgres analysis.sql --explain
uv run --extra postgres debrief query-postgres analysis.sql
```

Debrief fetches the referenced columns and pushes simple integer comparisons joined by
`AND` into PostgreSQL. SQLite rechecks every filter and runs the AI operators. Aggregates,
sorting, and `LIMIT` in the AI-SQL statement also run in SQLite. The source row and byte
limits apply before those operations. `--explain` shows the exact bounded PostgreSQL
`SELECT` and the SQLite query plan. It reads the source schema without fetching trace rows
or running inference.

Use qualified columns and explicit inner joins with equality keys to join tables
on one PostgreSQL source. PostgreSQL runs the join and supported filters. Use a view
or a separate source query for other join types, CTEs, or PostgreSQL-specific predicates.

### Query a PostgreSQL attachment from Python

Install the `postgres` extra and [configure a model provider](#configure-model-inference).
`Postgres(uri=...)` sets the database connection. Its `max_rows`, `max_bytes`, and
`statement_timeout_ms` limits default to the same values as the CLI. `Settings()`
configures inference.
Attachment names are case-insensitive. Two-part names such as `shop.reviews` use the
`public` schema. Use `shop.sales.reviews` for another schema.

```python
import os

import debrief

shop = debrief.Postgres(uri=os.environ["DEBRIEF_POSTGRES_URI"])
config = debrief.Settings()

with debrief.Session(config=config) as session:
  session.attach("shop", shop)
  refunds = session.sql("""
    SELECT r.id, p.name
    FROM shop.reviews r
    JOIN shop.products p ON r.product_id = p.id
    WHERE r.rating <= 2
      AND AI.IF(PROMPT('Does the reviewer ask for a refund? {0}', r.body))
  """).collect()

print(refunds.to_pylist())
```

Each statement uses one attachment. Each collection opens a read-only PostgreSQL
transaction and applies the attachment's row, byte, and statement timeout limits. `collect()` returns a PyArrow
table with types inferred from the SQLite values. Columns with no values have Arrow
null type. List the output columns on joins and alias computed columns.

In async code, use `await query.collect_async()`. An already running source read may
continue to its statement timeout after the caller cancels.

`query.explain()` returns a `QueryPlan` with the bounded PostgreSQL `source_sql` and SQLite
`plan_text`, the same plan as `query-postgres --explain`. It reads the column catalog but no
rows and runs no inference. Use `await query.explain_async()` in async code. Catch
`debrief.PostgresSourceError`, `debrief.SQLiteQueryError`, and `debrief.InferenceError` for
source, analysis, and model failures. Call `session.close()` when you don't use `with`.

### Supply a separate source query

```bash
uv run --extra postgres debrief query-postgres \
  examples/postgres/retry-candidates.sql examples/postgres/retry-analysis.sql
```

The first file is a `SELECT` that runs in a read-only PostgreSQL transaction. The second
runs in SQLite against those rows as `candidates`. Keep filters, joins, and aggregates in the
source query so SQLite receives only the evidence needed for analysis. Use a PostgreSQL
view to reuse that preparation. For large tables, inspect the source plan in PostgreSQL
with [`EXPLAIN`](https://www.postgresql.org/docs/current/sql-explain.html).

The example expects a `trace_spans` table or view with `run_id`, `seq` (unique per run),
`kind`, `tool_name`, `args_json` (`jsonb`), `exit_code`, and `error_text`. Each
`tool_result` row carries the corresponding call's name and arguments. Use SQL `NULL`
for missing arguments. The example finds up to 50 groups of three or more consecutive
failed attempts with the same tool and arguments. The configured
[model provider](#configure-model-inference) extracts a quote from the final error and
summarizes it.

## Use the Claude Code Plugin

Launch Claude Code with the repository path to load the `debrief` MCP server (Model Context Protocol server), slash commands (`/debrief:ea-import`, `/debrief:ea-code`, `/debrief:ea-axial`, `/debrief:ea-query`), and skills (`error-analysis`, `sqlite-ai-sql`, `sql-traces`):

```bash
cd /path/to/debrief
claude --plugin-dir .
```

The plugin reads app settings from `.env` in the directory where you start Claude Code. Export the app settings you need when starting Claude Code elsewhere. Set the viewer connection with a shell export such as `export DEBRIEF_URL=http://127.0.0.1:8420`.

Claude Code shares the local LanceDB database and pushes live charts or trace views into any open web viewer tab.

## Export Data

Every dataset view exposes `.json`, `.csv`, `.jsonl`, and `.parquet` URLs (inspired by [Datasette](https://datasette.io)):

- `/d.json` — datasets
- `/d/{dataset}/traces.json?outcome=fail` — filtered traces
- `/d/{dataset}/traces/{trace_id}.json` — turns, spans, notes, open code, and axial codes
- `/d/{dataset}/compare/{left_id}/{right_id}.json` — paired trace diff
- `/d/{dataset}/axial-codes.json`, `/d/{dataset}/open-codes.json`, `/d/{dataset}/charts.json`, `/d/{dataset}/sql.json?sql=...`

## Credits

Original trace-analysis project by the [Full Stack Data Lab at Carnegie Mellon University](https://fsdatalab.github.io/).
