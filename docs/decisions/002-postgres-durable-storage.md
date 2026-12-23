---
status: proposed
---

# Add Postgres for durable storage and keep LanceDB for local work

Debrief stores every dataset in LanceDB, which has no cross-process transactions. That gap is why remote imports need one writer per dataset (ADR 001) and a process import lock. We plan to store durable, shared datasets in Postgres, whose transactions replace the single-writer rule and the remote import locks. Local datasets stay on LanceDB: a single local writer already works under a file lock, and LanceDB's columnar Arrow storage suits local analytics.

## Considered Options

- **SQLite for local work**: SQLite and Postgres share a transactional, row-level write model, so one write path and one schema-migration approach could cover both. Rejected because local LanceDB already works, and the switch would mean migrating local mode and giving up columnar analytics for no gain in correctness.
- **DuckDB for local work**: columnar and Arrow-native, but it duplicates what LanceDB already provides locally.
- **LanceDB with a distributed coordinator**: keeps one backend, but means building cross-process coordination that Postgres already provides.
- **Postgres only**: one backend, but local and ephemeral work would require running a server.

## Consequences

- Both backends sit behind one storage interface. Tables are read into Arrow and queried with DataFusion or DuckDB, so saved queries and pinned charts keep one SQL dialect regardless of backend.
- The two backends write differently: LanceDB appends to or overwrites whole tables, while Postgres runs transactional row updates. The interface must support both, and the test suite runs against both, with Postgres in CI.
- Local datasets are promoted to Postgres through Arrow (ADBC ingest), which requires row IDs that stay stable across backends.
- Direct `s3://` and `gs://` dataset storage goes away. Durable data lives in a managed Postgres instance such as Cloud SQL or AlloyDB.
- When this ships, mark ADR 001 superseded and remove the remote import locks in `store.py`. Keep the local `FileLock`.

## Revisit when

Revisit SQLite for local work if supporting two write models in the storage interface proves too costly.
