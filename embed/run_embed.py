"""
Stage 4 entry point: chunks in SQLite -> vectors in ChromaDB, incrementally.

Run from the project root:

    python -m embed.run_embed                     # plan only, writes nothing
    python -m embed.run_embed --write             # embed what is missing
    python -m embed.run_embed --meeting ES2002a --write   # reprocess one meeting
    python -m embed.run_embed --rebuild --write   # drop the collection, redo all
    python -m embed.run_embed --limit 3 --write   # smoke test on 3 chunks

THE RULE THAT SHAPES THIS FILE: NEVER RE-EMBED WHAT IS ALREADY CORRECT
----------------------------------------------------------------------
Embedding the corpus takes ~28 minutes on this CPU. If starting the application
re-ran the model over all 2,339 chunks, development would be impossible and the
cost would scale with corpus size rather than with change.

So ingest is a three-way diff per chunk, decided in `plan()`:

    stored?  same text hash?  same model?   ->  do nothing          (skip)
    stored, same text, different metadata   ->  update metadata only (no model)
    stored, text or model differs           ->  embed again         (stale)
    not stored                              ->  embed                (new)

and one collection-wide reconciliation:

    stored id that SQLite no longer has     ->  delete             (orphan)

That is what makes the command idempotent: running it twice in a row embeds
nothing the second time and leaves the collection identical. The same machinery
answers "how do I reprocess one meeting?" - `--meeting` narrows the diff to that
meeting, so only its chunks are considered for re-embedding.

WHY THE TEXT HASH AND NOT A TIMESTAMP
-------------------------------------
A modification time says "something touched this file", which for a source
dataset means nothing about the 300 chunks derived from it. The hash of the
exact embedded text says precisely the thing that matters: would the model
produce the same vector? If the chunker changed and the text changed, the hash
changes and the vector is rebuilt; if the chunker changed but this chunk's text
did not, the vector is still valid and is kept.

The hash is stored in the record's metadata, so the store is self-describing: it
carries, per record, the text it was built from, the model that built it and the
dimensions it used. A store that knows its own provenance can be audited.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from chunk.chunker import TOKENS_PER_WORD
from config import CHROMA_DIR, DB_PATH, SCHEMA_VERSION
from embed import store
from embed.model import DIMENSIONS, Embedder, content_hash
from ingest.db import open_database

# Metadata fields every stored record must carry. Used both to build records and
# to verify them, so the two can never drift apart.
REQUIRED_METADATA = (
    "meeting_id",
    "team",
    "letter",
    "chunk_index",
    "first_turn_idx",
    "last_turn_idx",
    "first_turn_id",
    "last_turn_id",
    "start_time",
    "end_time",
    "n_turns",
    "n_words",
    "speakers",
    "text_sha",
    "model",
    "dims",
)


# --------------------------------------------------------------------------
# SQLite rows -> records
# --------------------------------------------------------------------------


def load_chunk_rows(connection, meeting_id: str | None = None, limit: int | None = None):
    """Read the chunks to embed, in a stable order.

    Ordered by (meeting, ordinal) so a limited run is reproducible and so
    embedding proceeds meeting by meeting - a partial run is then a run over
    complete meetings, not a scattered sample.
    """
    sql = "SELECT * FROM chunks"
    params: tuple[Any, ...] = ()
    if meeting_id:
        sql += " WHERE meeting_id = ?"
        params = (meeting_id,)
    sql += " ORDER BY meeting_id, ordinal"
    if limit:
        sql += " LIMIT ?"
        params = params + (limit,)
    return connection.execute(sql, params).fetchall()


def build_metadata(row, model_id: str, sha: str) -> dict[str, Any]:
    """Everything a retrieval result needs to identify and cite its origin.

    Chroma metadata accepts only scalars (str/int/float/bool), so `speakers`
    stays a comma-joined string here rather than becoming a list. Booleans are
    coerced explicitly because Chroma round-trips them and a later `!=` check
    against an int 0/1 would then look like a change on every run.

    The four fields that make citation possible: meeting_id (which meeting),
    chunk_index (where in it), start_time/end_time (when in the recording), and
    first_turn_id/last_turn_id (the exact turns, resolvable in the turns table).
    """
    return {
        "meeting_id": row["meeting_id"],
        "team": row["team"],
        "letter": row["letter"],
        "chunk_id": row["chunk_id"],
        "chunk_index": int(row["ordinal"]),
        "first_turn_idx": int(row["first_turn_idx"]),
        "last_turn_idx": int(row["last_turn_idx"]),
        "first_turn_id": row["first_turn_id"],
        "last_turn_id": row["last_turn_id"],
        "start_time": row["start_time"],
        "end_time": row["end_time"],
        "n_turns": int(row["n_turns"]),
        "n_words": int(row["n_words"]),
        "speakers": row["speakers"],
        "is_oversize": bool(row["is_oversize"]),
        # provenance: what was embedded, by which model, at which width
        "text_sha": sha,
        "model": model_id,
        "dims": DIMENSIONS,
        "schema": SCHEMA_VERSION,
    }


def plan(rows, existing: dict[str, dict[str, Any]], model_id: str):
    """Decide, per chunk, what this run actually has to do.

    Returns (to_embed, metadata_only, unchanged, orphans). Pure function of the
    rows and the current store state, so it can be printed in a dry run and
    tested without a model.
    """
    to_embed: list[tuple[str, str, dict[str, Any]]] = []
    metadata_only: list[tuple[str, dict[str, Any]]] = []
    unchanged: list[str] = []

    for row in rows:
        record_id = row["chunk_id"]
        document = row["text"]
        sha = content_hash(document)
        metadata = build_metadata(row, model_id, sha)
        previous = existing.get(record_id)

        if previous is None:
            to_embed.append((record_id, document, metadata))
            continue

        stale_vector = (
            previous.get("text_sha") != sha
            or previous.get("model") != model_id
            or int(previous.get("dims", -1)) != DIMENSIONS
        )
        if stale_vector:
            to_embed.append((record_id, document, metadata))
        elif dict(previous) != metadata:
            # Text and model are unchanged, so the vector is still correct; only
            # metadata is out of date (e.g. a flag was fixed). Updating it is a
            # database write, not a model call.
            metadata_only.append((record_id, metadata))
        else:
            unchanged.append(record_id)

    wanted = {row["chunk_id"] for row in rows}
    orphans = [record_id for record_id in existing if record_id not in wanted]
    return to_embed, metadata_only, unchanged, orphans


# --------------------------------------------------------------------------
# Verification of the store against SQLite
# --------------------------------------------------------------------------


def verify_store(
    connection,
    collection,
    embedder: Embedder,
    scope_ids: set[str] | None = None,
    sample: int = 3,
) -> list[str]:
    """Prove the vector store is a faithful copy of the chunks table.

    Five independent checks. The point is that the store is a *derived* artifact:
    any disagreement with SQLite means the vectors no longer describe the text
    the rest of the system cites, and every later answer would be built on the
    wrong passage.

    `scope_ids` narrows the audit to a subset (a --meeting or --limit run). In
    that case the global count check is skipped, because a partial store is the
    expected state: the other meetings were never meant to be in it yet.
    """
    problems: list[str] = []
    expected_total = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    stored_total = store.count(collection)

    # --- 1. counts agree (only meaningful for a whole-corpus run) -------
    if scope_ids is None and stored_total != expected_total:
        problems.append(
            f"store holds {stored_total} records, chunks table has {expected_total}"
        )

    # --- 2/3/4. id, document and metadata, record by record -------------
    rows = connection.execute(
        "SELECT chunk_id, text, meeting_id, team, first_turn_id, last_turn_id, "
        "start_time, end_time, n_words, n_turns FROM chunks ORDER BY chunk_id"
    ).fetchall()
    by_id = {row["chunk_id"]: row for row in rows}
    if scope_ids is not None:
        by_id = {chunk_id: row for chunk_id, row in by_id.items() if chunk_id in scope_ids}

    batch = 500
    ids = list(by_id)
    for start in range(0, len(ids), batch):
        chunk_ids = ids[start : start + batch]
        result = collection.get(ids=chunk_ids, include=["documents", "metadatas"])
        found = set(result["ids"])
        for missing in set(chunk_ids) - found:
            problems.append(f"{missing}: chunk exists in SQLite but not in the store")
        for record_id, document, metadata in zip(
            result["ids"], result["documents"], result["metadatas"]
        ):
            row = by_id.get(record_id)
            if row is None:
                problems.append(f"{record_id}: stored record has no chunk in SQLite")
                continue
            if document != row["text"]:
                problems.append(f"{record_id}: stored text differs from chunks.text")
            if metadata is None:
                problems.append(f"{record_id}: record has no metadata")
                continue
            for key in REQUIRED_METADATA:
                if key not in metadata or metadata[key] in (None, ""):
                    problems.append(f"{record_id}: metadata missing {key!r}")
            if metadata.get("text_sha") != content_hash(row["text"]):
                problems.append(f"{record_id}: text_sha does not match its text")
            if metadata.get("meeting_id") != row["meeting_id"]:
                problems.append(f"{record_id}: metadata meeting_id is wrong")
            if metadata.get("start_time") != row["start_time"]:
                problems.append(f"{record_id}: metadata start_time is wrong")

    # --- 5. vectors are the right shape and are usable ------------------
    stored_ids, vectors = store.all_embeddings(collection)
    if len(stored_ids) != stored_total:
        problems.append(f"read {len(stored_ids)} vectors but count() says {stored_total}")
    if vectors:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.shape[1] != embedder.dimensions:
            problems.append(
                f"stored vectors have {matrix.shape[1]} dims, model emits "
                f"{embedder.dimensions}"
            )
        if not np.isfinite(matrix).all():
            problems.append("stored vectors contain NaN or infinity")
        norms = np.linalg.norm(matrix, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            problems.append(
                f"{int((np.abs(norms - 1) > 1e-3).sum())} vectors are not unit length"
            )

    # --- 6. the index actually finds a chunk from its own text ----------
    # A store can pass every check above and still be unsearchable if the index
    # was built wrong, so this exercises the real query path.
    if sample and stored_ids:
        # Sample from what is actually IN the store: on a partial run the rest of
        # the corpus is not searchable yet, so asking the index for an unstored
        # chunk would fail for the wrong reason.
        ordered = sorted(stored_ids)
        step = max(1, len(ordered) // sample)
        for record_id in ordered[::step][:sample]:
            row = connection.execute(
                "SELECT text FROM chunks WHERE chunk_id = ?", (record_id,)
            ).fetchone()
            if row is None:
                continue
            vector = embedder.embed_query(row["text"][:2000])
            result = store.query(collection, vector, top_k=3)
            hit_ids = result["ids"][0]
            if record_id not in hit_ids:
                problems.append(
                    f"{record_id}: searching its own text did not return it "
                    f"in the top 3 (got {hit_ids})"
                )

    return problems


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def print_record(record_id: str, document: str, metadata: dict, score: float | None = None) -> None:
    """Print one stored record the way the stage asks for it."""
    print()
    print("-" * 72)
    if score is not None:
        print(f"{record_id}   cosine similarity {score:.4f}")
    else:
        print(f"{record_id}")
    print(f"  meeting {metadata['meeting_id']} ({metadata['team']})   "
          f"chunk {metadata['chunk_index']} of the meeting")
    print(f"  span {metadata['start_time']} -> {metadata['end_time']}   "
          f"{metadata['n_turns']} turns   {metadata['n_words']} words   "
          f"~{int(metadata['n_words'] * TOKENS_PER_WORD)} tokens")
    print(f"  turns {metadata['first_turn_id']} .. {metadata['last_turn_id']}   "
          f"speakers {metadata['speakers']}")
    print(f"  model {metadata['model']}   dims {metadata['dims']}   "
          f"text_sha {metadata['text_sha'][:16]}...")
    print()
    for line in document.split("\n")[:6]:
        print(f"    {line[:96]}")
    lines = document.count("\n") + 1
    if lines > 6:
        print(f"    ... ({lines - 6} more turn(s) in this chunk)")


def print_report(
    connection,
    collection,
    embedder: Embedder,
    scope: str,
    to_embed: int,
    metadata_only: int,
    unchanged: int,
    pruned: int,
    generated: int,
    elapsed: float,
    records: list[tuple[str, str, dict]],
    partial: bool = False,
) -> None:
    total_chunks = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    stored_total = store.count(collection)
    stored_ids, vectors = store.all_embeddings(collection)
    dims = np.asarray(vectors).shape[1] if vectors else 0
    meetings = connection.execute("SELECT COUNT(*) FROM meetings").fetchone()[0]
    meetings_stored = store.distinct_meetings(collection)

    print()
    print("=" * 72)
    print("VECTOR STORE REPORT")
    print("=" * 72)
    print(f"  storage                   {CHROMA_DIR}")
    print(f"  collection                {store.COLLECTION_NAME}")
    print(f"  distance metric           cosine (distance = 1 - similarity)")
    print()
    print(f"  embedding model           {embedder.model_name}")
    print(f"  model id (stored)         {embedder.model_id}")
    print(f"  vector dimensions         {dims}")
    print(f"  float32 footprint         {stored_total * dims * 4 / 1e6:.2f} MB of vectors")
    print(f"  on-disk size              {directory_size(CHROMA_DIR) / 1e6:.1f} MB")
    print()
    print(f"  scope of this run         {scope}")
    print(f"  chunks in SQLite          {total_chunks:>8,}  ({meetings:,} meetings)")
    print(f"  planned: embed            {to_embed:>8,}")
    print(f"  planned: metadata only    {metadata_only:>8,}")
    print(f"  planned: skip             {unchanged:>8,}  (text and model unchanged)")
    print(f"  planned: prune            {pruned:>8,}  (stored id no longer in SQLite)")
    print(f"  embeddings generated      {generated:>8,}  (this run)")
    print(f"  records stored            {stored_total:>8,}  ({meetings_stored:,} meetings)")
    if generated:
        print(f"  throughput                {generated / elapsed:>8.2f}  chunks/s")
    print(f"  elapsed                   {elapsed:>8.2f}s")

    missing = stored_total != total_chunks
    count_state = "n/a (partial run)" if partial else ("MISMATCH" if missing else "OK")
    print()
    print("STORE CHECKS")
    print("-" * 72)
    print(f"  records == chunks         {count_state:>8}"
          f"   ({stored_total:,} stored vs {total_chunks:,} chunks)")
    print(f"  vectors readable          {'OK' if len(stored_ids) == stored_total else 'SHORT':>8}"
          f"   ({len(stored_ids):,} read back)")
    print(f"  vectors of width {dims:<4}      {'OK' if dims == embedder.dimensions else 'WRONG':>8}")

    if records:
        print()
        print("SAMPLE STORED RECORD (read back out of the store)")
        print("=" * 72)
        for record_id, document, metadata in records:
            print_record(record_id, document, metadata)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Embed chunks and store them in ChromaDB (Stage 4)."
    )
    parser.add_argument("--write", action="store_true",
                        help="actually embed and store (default: plan only)")
    parser.add_argument("--rebuild", action="store_true",
                        help="drop the collection first, then embed everything")
    parser.add_argument("--meeting", default=None,
                        help="only process this meeting id (reprocess one meeting)")
    parser.add_argument("--limit", type=int, default=None,
                        help="stop after N chunks (smoke tests)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="documents per model call")
    parser.add_argument("--force", action="store_true",
                        help="re-embed every chunk in scope even if unchanged")
    parser.add_argument("--no-prune", action="store_true",
                        help="keep stored records whose chunk no longer exists")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the store verification pass")
    parser.add_argument("--show", type=int, default=1,
                        help="how many stored records to print (0 to skip)")
    args = parser.parse_args(argv)

    if not DB_PATH.is_file():
        raise SystemExit(f"No database at {DB_PATH}. Run: python -m ingest.run_ingest")

    embedder = Embedder(batch_size=args.batch_size)
    # Note: no model is loaded for a plan-only run. The model id is a property of
    # the configuration, not of the loaded weights, so planning stays instant.
    print(f"Database   {DB_PATH}")
    print(f"Store      {CHROMA_DIR}  (collection {store.COLLECTION_NAME})")
    print(f"Model      {embedder.model_id}")

    started = time.perf_counter()
    connection = open_database(DB_PATH)
    try:
        client = store.open_client(CHROMA_DIR)
        if args.rebuild:
            if not args.write:
                print("Rebuild    requested but --write is missing: nothing deleted")
            else:
                print("Rebuild    collection dropped and recreated")
                collection = store.reset_collection(client)
        else:
            collection = store.get_collection(client)

        rows = load_chunk_rows(connection, args.meeting, args.limit)
        if not rows:
            raise SystemExit(
                f"No chunks found{f' for meeting {args.meeting}' if args.meeting else ''}."
            )

        # Only ids that are actually candidates are fetched, so a one-meeting run
        # does not read the whole collection's metadata.
        candidate_ids = [row["chunk_id"] for row in rows]
        existing = store.state_for_ids(collection, candidate_ids)

        # Pruning scope: the meeting when narrowed, otherwise the whole store.
        # The scope is what keeps `--meeting X` from deleting every other meeting.
        prune_scope_ids = (
            store.ids_in_scope(collection, {"meeting_id": args.meeting})
            if args.meeting
            else store.ids_in_scope(collection)
        )
        existing_for_prune = store.state_for_ids(collection, prune_scope_ids)

        to_embed, metadata_only, unchanged, _ = plan(rows, existing, embedder.model_id)
        if args.force:
            # Reprocess on demand: same chunks, same model, new vectors. Needed
            # after any change the diff cannot see - for example re-running with
            # a model whose id was not bumped, or rebuilding a suspicious subset.
            to_embed = [
                (row["chunk_id"], row["text"], build_metadata(row, embedder.model_id, content_hash(row["text"])))
                for row in rows
            ]
            metadata_only, unchanged = [], []
        scope_label = f"meeting {args.meeting}" if args.meeting else "whole corpus"
        if args.limit:
            scope_label += f" (limit {args.limit})"

        print()
        print(f"Plan       {scope_label}: {len(to_embed)} to embed, "
              f"{len(metadata_only)} metadata-only, {len(unchanged)} unchanged")

        if not args.write:
            print("Dry run    nothing written (pass --write to embed and store)")
            if to_embed:
                print(f"           would embed {len(to_embed)} chunks with "
                      f"{embedder.model_id}")
            return 0

        # --- embed (only what is missing or stale) ----------------------
        generated = 0
        if to_embed:
            print()
            print(f"Embedding  {len(to_embed)} chunks in batches of {args.batch_size} "
                  f"(model load + download on first run)")
            for start in range(0, len(to_embed), args.batch_size):
                batch = to_embed[start : start + args.batch_size]
                # Each batch is written before the next model call, so an
                # interrupted run keeps everything it finished and simply
                # resumes on the next invocation - no partial batch is lost,
                # because the plan skips whatever reached the store.
                vectors = embedder.embed_documents([document for _, document, _ in batch])
                store.upsert_records(
                    collection,
                    ids=[record_id for record_id, _, _ in batch],
                    embeddings=vectors,
                    documents=[document for _, document, _ in batch],
                    metadatas=[metadata for _, _, metadata in batch],
                )
                generated += len(batch)
                done = start + len(batch)
                print(f"  {done:>5}/{len(to_embed)} embedded "
                      f"({done / len(to_embed) * 100:5.1f}%)", flush=True)
        else:
            print("Embedding  nothing to do - every chunk already has a current vector")

        # --- metadata-only updates (no model call) ---------------------
        if metadata_only:
            store.update_metadata(
                collection,
                ids=[record_id for record_id, _ in metadata_only],
                metadatas=[metadata for _, metadata in metadata_only],
            )
            print(f"Metadata   updated {len(metadata_only)} records without re-embedding")

        # --- prune stale records ---------------------------------------
        pruned = 0
        if not args.no_prune and prune_scope_ids:
            live_ids = set(candidate_ids) if args.meeting else {
                row["chunk_id"]
                for row in connection.execute("SELECT chunk_id FROM chunks")
            }
            gone = [record_id for record_id in existing_for_prune if record_id not in live_ids]
            if gone:
                pruned = store.delete_ids(collection, gone)
                print(f"Prune      removed {pruned} records whose chunk no longer exists")

        elapsed = time.perf_counter() - started

        if not args.no_verify:
            print()
            print("STORE VERIFICATION")
            print("-" * 72)
            # A --limit run audits only the chunks it was asked for; a --meeting
            # run audits that meeting; otherwise the whole corpus.
            scope_ids = (
                {row["chunk_id"] for row in rows} if (args.limit or args.meeting) else None
            )
            problems = verify_store(connection, collection, embedder, scope_ids=scope_ids)
            if problems:
                print(f"  FAILED - {len(problems)} problem(s):")
                for problem in problems[:20]:
                    print(f"    - {problem}")
                if len(problems) > 20:
                    print(f"    ... and {len(problems) - 20} more")
                return 1
            print("  PASSED - every chunk has a record, stored text matches")
            print("           chunks.text byte for byte, metadata is complete,")
            print("           vectors are 768-d and unit length, and a chunk's own")
            print("           text retrieves itself from the index.")

        # --- sample: read back out of the store, not out of our variables -
        records = []
        if args.show:
            picked = connection.execute(
                "SELECT chunk_id FROM chunks ORDER BY meeting_id, ordinal LIMIT ?",
                (max(1, args.show),),
            ).fetchall()
            want = [row["chunk_id"] for row in picked]
            got = collection.get(ids=want, include=["documents", "metadatas"])
            order = {record_id: index for index, record_id in enumerate(got["ids"])}
            for record_id in want:
                if record_id in order:
                    index = order[record_id]
                    records.append(
                        (record_id, got["documents"][index], got["metadatas"][index])
                    )

        print_report(
            connection, collection, embedder, scope_label,
            to_embed=len(to_embed), metadata_only=len(metadata_only),
            unchanged=len(unchanged), pruned=pruned, generated=generated,
            elapsed=elapsed, records=records,
            partial=bool(args.meeting or args.limit),
        )
        return 0
    finally:
        connection.close()


if __name__ == "__main__":
    sys.exit(main())
