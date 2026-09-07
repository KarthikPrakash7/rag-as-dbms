# ADR 0006: Embedding versioning as one Qdrant collection per model version

## Status
Accepted (design finalized; migration tooling is Phase 5, not yet built)

## Context
Changing the embedding model (a better BGE checkpoint, a different model
family entirely) re-embeds the whole corpus with different vectors that
aren't comparable to the old ones. A DBMS handles this class of problem as a
schema migration; RAG systems usually handle it by just breaking retrieval
until a manual re-index finishes.

## Decision
Each embedding-model version gets its own Qdrant collection, named
`{prefix}_{model}_{version}` (see `rag_common.config.Settings.collection_name`
and `services/ingestion/app/pipeline.py:collection_name`) -- the "dual
index." Planned migration lifecycle (`scripts/migrate_embeddings.py`, Phase
5):

1. **create** -- new collection for the new model/version.
2. **backfill** -- re-embed the corpus into it while the old collection
   stays live and authoritative.
3. **shadow** -- sample live traffic queries both collections; answers still
   come from the active (old) one.
4. **compare** -- ragas harness + Jaccard@k overlap between old/new.
5. **promote** -- flip the gateway's active collection to the new one.
6. **rollback** -- instant, since the old collection is retained, not
   dropped, at promote time.
7. **drop** -- explicit, separate cleanup step once confidence is high.

## Consequences
- Zero-downtime migration: retrieval never stops serving from *a* valid
  collection during backfill/shadow/compare.
- Storage cost of keeping N collections around until an explicit `drop` --
  accepted, since it's what makes `rollback` instant rather than "re-run
  backfill again."
- The gateway needs to know which collection is "active" per model family;
  Phase 5 will need a small piece of routable state for that (today,
  `QDRANT_COLLECTION_VERSION` is a static env var, i.e. always "v1").
