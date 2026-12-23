---
status: accepted
---

# Plan PostgreSQL pushdown by rewriting SQL text

Debrief runs AI-SQL on SQLite and reads PostgreSQL attachments as bounded scans. The planner in `postgres_plan.py` parses the statement with sqlglot only to find the source relations, the pushable integer filters, and the join keys. It then edits the original SQL text by character offset. A single-table query gets the scan's table name. A join gets the scan's table name in place of its whole `FROM ... JOIN` clause, and each column reference becomes a generated label that avoids every identifier in the statement. Splicing leaves the user's SQLite expressions, including Quail-style AI functions and `PROMPT` templates, exactly as written. Regenerating SQL from sqlglot's tree could change their spelling or semantics.

## Considered Options

- **A logical planner like Quail's** (Rust over DataFusion plans): plans over a full logical query, but Debrief's engine is SQLite, so it would mean building a second query engine.
- **Rewriting sqlglot trees and regenerating SQLite text**: easier to extend, but it depends on sqlglot printing every SQLite and AI-SQL construct exactly. It also loses comments and formatting.

## Consequences

- The offsets depend on sqlglot token metadata, so `sqlglot` is pinned to one major version (`>=29,<30`). Upgrading it requires running the planner tests.
- Supported shapes are deliberately narrow: one attachment, inner equi-joins, and integer comparison pushdown. Anything else fails with a `PostgresSourceError` that names the supported shape.

## Revisit when

Revisit if pushdown needs outer joins, non-integer predicates, or subqueries, or if a sqlglot upgrade breaks the offset metadata.
