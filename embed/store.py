"""
Stage 4b: ChromaDB as the persistent vector store.

WHAT CHROMADB STORES, EXACTLY
-----------------------------
A Chroma collection is a table of four parallel columns, all keyed by one id:

    id          "ES2002c#c0012"                  <- ours, so it is traceable
    embedding   [0.013, -0.221, ...] 768 floats  <- the vector
    document    "[00:21:12] Speaker A: ..."      <- the original chunk text
    metadata    {"meeting_id": "ES2002c", ...}   <- filterable scalars

PLUS an index (HNSW) over the vectors so "nearest 5" is not a scan of all
2,339 rows.

Storing the text ourselves, rather than only the vector, is what makes citations
possible: the vector answers "is this relevant?", the document answers "what was
actually said?". A store holding only vectors can never show you a quote.

WHY `hnsw:space = "cosine"`
---------------------------
Distance = 1 - cosine_similarity. Cosine ignores vector length, so a short
chunk and a long chunk about the same topic still match. It is the standard
choice for text embeddings, and it matches how these vectors were normalised in
embed/model.py (unit length, so cosine is a dot product).

WHY CHROMA
----------
Evaluated against the alternatives for this project's constraints: ~2.3k chunks,
one machine, no server to operate, no account, results that must survive a
restart, and metadata filters ("only this meeting / this team"). Chroma is an
embedded library like SQLite - `PersistentClient(path=...)` writes to a local
directory, there is no daemon to run, and it keeps ids, documents, metadata and
vectors in one atomic record. The alternatives (a hosted vector service, or a
separate FAISS index beside SQLite) would add either a network dependency or a
second source of truth that can drift out of sync with the text.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

# One collection for the whole corpus. Filtering by meeting/team is done with
# metadata `where` clauses, not by creating a collection per meeting: 138
# collections would mean 138 indexes too small to be useful.
COLLECTION_NAME = "catalyst_chunks"


def open_client(path: Path):
    """Open the on-disk store, creating the directory on first use.

    `PersistentClient` is the embedded mode: the data lives in `path` as SQLite
    plus index files. Telemetry is switched off - this is a private meeting
    corpus.
    """
    import chromadb
    from chromadb.config import Settings

    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(path),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )


def get_collection(client, create: bool = True):
    """Get the collection, creating it with cosine space if absent.

    `embedding_function=None` is deliberate. Chroma can embed documents for you,
    but then the model is chosen implicitly inside the store - the opposite of
    what we want. We compute vectors ourselves in embed/model.py and hand them
    over, so the model choice is visible in code, recorded in metadata, and
    identical on the query side.
    """
    if not create:
        return client.get_collection(COLLECTION_NAME, embedding_function=None)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        metadata={
            "hnsw:space": "cosine",
            # Human-readable provenance, visible in `collection.metadata`.
            "description": "Catalyst Media meeting chunks (Stage 4)",
        },
    )


def reset_collection(client):
    """Drop and recreate - used by --rebuild only.

    Deleting the collection also deletes its index, which is what makes a model
    change safe: 768-dim vectors cannot be mixed with 384-dim ones, and a full
    rebuild is the only honest way to swap models.
    """
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # nothing to delete on a first run
    return get_collection(client)


def count(collection) -> int:
    return int(collection.count())


def state_for_ids(collection, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Fetch stored metadata for these ids, in batches.

    Returns {id: metadata}. Ids that are not in the store are simply absent from
    the result, which is how the planner distinguishes "never embedded" from
    "already embedded with the same model".
    """
    state: dict[str, dict[str, Any]] = {}
    batch = 500
    for start in range(0, len(ids), batch):
        chunk = list(ids[start : start + batch])
        if not chunk:
            continue
        result = collection.get(ids=chunk, include=["metadatas"])
        for record_id, metadata in zip(result["ids"], result["metadatas"]):
            if metadata:
                state[record_id] = metadata
    return state


def ids_in_scope(collection, where: dict[str, Any] | None = None) -> list[str]:
    """All ids in the store, or only those matching a metadata filter.

    Used for pruning: an id here that no longer exists in SQLite is a leftover
    from an older chunking run, and keeping it would let deleted text keep
    surfacing in search results.
    """
    result = collection.get(where=where, include=[])
    return list(result["ids"])


def upsert_records(
    collection,
    ids: Sequence[str],
    embeddings: Iterable[Sequence[float]],
    documents: Sequence[str],
    metadatas: Sequence[dict[str, Any]],
    batch_size: int = 256,
) -> None:
    """Insert or replace records, in batches.

    UPSERT, not ADD: re-running ingest over an unchanged chunk must converge to
    the same store rather than create a second copy of every row. The id is the
    chunk id, so "same chunk" is decided by us, not by Chroma generating ids.
    """
    ids = list(ids)
    embeddings = list(embeddings)
    for start in range(0, len(ids), batch_size):
        stop = start + batch_size
        collection.upsert(
            ids=ids[start:stop],
            embeddings=[list(map(float, vector)) for vector in embeddings[start:stop]],
            documents=documents[start:stop],
            metadatas=metadatas[start:stop],
        )


def update_metadata(collection, ids: Sequence[str], metadatas: Sequence[dict[str, Any]]) -> None:
    """Replace metadata without touching vectors.

    Needed because a metadata fix (say, a corrected flag) does not change the
    text, so re-embedding would be pure waste. Chroma lets the two be updated
    independently - that separation is the reason incremental ingest can be
    cheap.
    """
    if not ids:
        return
    collection.update(ids=list(ids), metadatas=list(metadatas))


def delete_ids(collection, ids: Sequence[str], batch_size: int = 500) -> int:
    """Delete records by id. Returns how many were requested for deletion."""
    ids = list(ids)
    for start in range(0, len(ids), batch_size):
        collection.delete(ids=ids[start : start + batch_size])
    return len(ids)


def query(
    collection,
    vector: Sequence[float],
    top_k: int = 5,
    where: dict[str, Any] | None = None,
):
    """Nearest-neighbour search by vector, optionally filtered by metadata.

    Returns Chroma's raw result dict: parallel lists under "ids", "documents",
    "metadatas" and "distances" (distance = 1 - cosine similarity here).
    """
    return collection.query(
        query_embeddings=[list(map(float, vector))],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )


def distinct_meetings(collection) -> int:
    """How many meetings are actually represented in the store.

    Counted from stored metadata, not from the chunks table: on a partial run
    those two numbers differ, and the store's own number is the honest one.
    """
    result = collection.get(include=["metadatas"])
    return len(
        {metadata.get("meeting_id") for metadata in result["metadatas"] if metadata}
    )


def all_embeddings(collection, batch: int = 1000):
    """Every id/embedding pair, for verification and diagnostics.

    2,339 x 768 float32 is ~7 MB in memory, so reading the whole index is
    affordable and lets us check *every* vector instead of sampling.
    """
    total = count(collection)
    out_ids: list[str] = []
    out_vectors: list[list[float]] = []
    offset = 0
    while offset < total:
        result = collection.get(
            include=["embeddings"], limit=batch, offset=offset
        )
        out_ids.extend(result["ids"])
        out_vectors.extend(result["embeddings"])
        offset += batch
    return out_ids, out_vectors
