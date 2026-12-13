---
name: error-analysis
description: Run a disciplined error-analysis loop over LLM/agent traces using autopsy (LanceDB and model-backed inference): import dumped traces, read failures, write notes, stream open codes, propose & merge Axial Codes, apply them across all traces, compare diverging runs, and create/pin charts to the live UI.
---

# Error Analysis Workflow with `autopsy`

Follow this loop whenever analyzing dumped agent or LLM traces:

1. **Import traces once (`ea_import_traces`):**
   Batch-import JSONL, OTLP JSON, Claude Code session logs (`~/.claude/projects/...`), Codex CLI (`~/.codex/sessions/...`), Cursor transcripts, Antigravity, Langfuse, or Braintrust exports into a named LanceDB dataset.
2. **Read real traces first (`ea_list_traces` + `ea_get_trace` + `ea_show_in_ui`):**
   Inspect failing traces (`outcome="fail"`). Use `ea_show_in_ui` to open specific traces or turns right in the user's browser, and record plain-English observations with `ea_add_note`.
3. **Open coding (`ea_start_open_coding`):**
   Preview the candidate count (`dry_run=True`), then run `mode="uncoded_first"` with the configured backend.
4. **Axial coding (`ea_propose_axial_codes` -> `ea_merge_axial_codes` -> `ea_apply_axial_codes`):**
   Group open codes into Axial Codes, merge overlapping ones with the user, and apply active Axial Codes across every trace with the configured backend.
5. **Interactive charts & Dashboard pinning (`ea_create_chart` + `ea_pin_chart`):**
   Whenever a visualization answers the user's question better than raw text, call `ea_create_chart(..., pin=False)` to preview it live in the browser UI, explain the key takeaway, and ask the user whether they want to pin that chart to their **Dashboard** (`ea_pin_chart`).
