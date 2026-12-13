---
description: Run SQL and classify trace text over an Autopsy dataset
---

Use `ea_run_sql` for filters, counts, and aggregations. With a model provider configured,
SQLite also runs `AI.IF(PROMPT(...))`, `AI.CLASSIFY`, and `AI.MAP` in SQL. Preview the
plan with `dry_run=True`. For classifications you want to save and query later, use
`ea_classify_rows` and query `inference_labels` by the returned run ID.
