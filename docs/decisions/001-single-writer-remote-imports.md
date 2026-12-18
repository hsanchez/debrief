---
status: accepted
---

# Use one writer per remote dataset

Debrief checks for duplicates, writes spans, and then publishes the trace in a separate LanceDB table. We chose one writer process per remote dataset so these steps can share a process-local lock, while multiple clients can upload concurrently through `debrief push`. This keeps remote ingestion independent of a distributed coordinator while one writer meets deployment needs.

## Revisit when

Add cross-process coordination before deploying multiple writer replicas or allowing independent `debrief import` processes to write directly to the same remote dataset. Before enabling either, verify that two independent writers importing the same trace leave exactly one complete trace and that a retry after interrupting one writer gives the same result.
