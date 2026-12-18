---
description: Import dumped trace files (Claude Code JSONL, OTLP JSON, Langfuse, Braintrust, generic JSONL) into a Debrief LanceDB dataset
---

Import the trace file or directory specified in `$ARGUMENTS` using the `ea_import_traces` MCP tool.
If no dataset slug is provided, infer a clean lowercase slug from the folder or filename.
Report the detected format, imported trace/span counts, and the clickable web UI link.
