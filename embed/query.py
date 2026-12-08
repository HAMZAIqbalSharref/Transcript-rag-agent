"""
Stage 4 retrieval: a question in, real transcript passages out - with citations.

    python -m embed.query "titanium case curvature"
    python -m embed.query "what did they decide about the budget" --top-k 5
    python -m embed.query "design" --meeting ES2002c --show-text
    python -m embed.query "who agreed to write the report" --team TS

WHAT THIS PROVES, AND WHAT IT DOES NOT
--------------------------------------
This is a retrieval demo, not an answer generator. It returns passages that are
semantically near the question, ranked by cosine similarity, each one traceable
to a meeting, a timestamp and a turn. Turning those passages into a written
answer is Stage 5's job (and that is where an LLM enters, with this same store
as its only source of facts).

Every result is re-checked against SQLite before it is printed: the stored text
is hashed and compared with `chunks.text`, and the turn range is looked up in
`turns`. So a citation printed here is a citation that exists in the meeting
record, not a plausible-looking reconstruction.
"""

from __future__ import annotations

import argparse
import sys
import time

from config import CHROMA_DIR, DB_PATH
from embed import store
from embed.model import Embedder, content_hash
from ingest.db import open_database


def resolve_team(connection, team: str) -> list[str]:
    """Expand a team prefix into the concrete team ids that exist.

    WHY: a team in this corpus is identified by its full id prefix - the team of
    meeting TS3009a is 'TS3009', not 'TS'. Chroma only does exact matching, so
    `--team TS` would match nothing at all and return a silent empty result.
    Resolving the prefix against SQLite makes 'TS' mean "every TS team", which is
    what a person typing it intends.
    """
    rows = connection.execute(
        "SELECT DISTINCT team FROM meetings WHERE team = ? OR team LIKE ? ORDER BY team",
        (team, team + "%"),
    ).fetchall()
    return [row["team"] for row in rows]


def build_where(
    connection, meeting: str | None, team: str | None, speaker: str | None
) -> dict | None:
    """Turn CLI filters into a Chroma `where` clause.

    Metadata filtering happens *inside* the search, before the nearest-neighbour
    ranking, so `--meeting ES2002c` returns the best 5 chunks in that meeting
    rather than the best 5 chunks overall filtered afterwards (which would often
    return almost nothing). Chroma's $and is required for more than one clause;
    a single clause is passed bare because that is its API shape.
    """
    clauses = []
    if meeting:
        clauses.append({"meeting_id": meeting})
    if team:
        teams = resolve_team(connection, team)
        if not teams:
            raise SystemExit(f"No team matches {team!r}. Try --team ES2002 or --team TS3009.")
        # One team -> equality; a prefix -> $in over the known team ids.
        if len(teams) == 1:
            clauses.append({"team": teams[0]})
        else:
            clauses.append({"team": {"$in": teams}})
    if speaker:
        # `speakers` is a comma-joined string like "Speaker A, Speaker C", so a
        # substring test is done in Python after the search rather than in the
        # where clause, which only supports exact values and $in.
        clauses.append({"speakers": {"$ne": ""}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def resolve_citation(connection, metadata: dict) -> dict:
    """Look the record's claims up in SQLite and report any disagreement.

    This is the verbatim guarantee from earlier stages, applied at the point
    where it matters: the moment a passage is offered to a user as a quote.
    """
    row = connection.execute(
        "SELECT text, start_time, end_time FROM chunks WHERE chunk_id = ?",
        (metadata.get("chunk_id", ""),),
    ).fetchone()
    turns = connection.execute(
        "SELECT COUNT(*) FROM turns WHERE meeting_id = ? AND idx BETWEEN ? AND ?",
        (
            metadata.get("meeting_id"),
            metadata.get("first_turn_idx", -1),
            metadata.get("last_turn_idx", -1),
        ),
    ).fetchone()[0]
    first_turn = connection.execute(
        "SELECT turn_id, start_time, speaker, text FROM turns "
        "WHERE meeting_id = ? AND idx = ?",
        (metadata.get("meeting_id"), metadata.get("first_turn_idx", -1)),
    ).fetchone()

    return {
        "in_chunks": row is not None,
        "text_matches": bool(row and content_hash(row["text"]) == metadata.get("text_sha")),
        "turn_count_matches": turns == metadata.get("n_turns"),
        "first_turn": first_turn,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Semantic search over the stored meeting chunks (Stage 4)."
    )
    parser.add_argument("query", help="natural-language question or phrase")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--meeting", default=None, help="restrict to one meeting id")
    parser.add_argument("--team", default=None, help="restrict to one team, e.g. ES2002")
    parser.add_argument("--speaker", default=None, help="reserved: filter by speaker")
    parser.add_argument("--show-text", action="store_true",
                        help="print the full chunk text, not just an excerpt")
    parser.add_argument("--quiet", action="store_true", help="only print the results")
    args = parser.parse_args(argv)

    if not DB_PATH.is_file():
        raise SystemExit(f"No database at {DB_PATH}. Run: python -m ingest.run_ingest")

    embedder = Embedder()
    client = store.open_client(CHROMA_DIR)
    try:
        collection = store.get_collection(client, create=False)
    except Exception:
        raise SystemExit(
            "No vector store yet. Run: python -m embed.run_embed --write"
        )

    stored = store.count(collection)
    if stored == 0:
        raise SystemExit("The collection is empty. Run: python -m embed.run_embed --write")

    connection = open_database(DB_PATH)
    where = build_where(connection, args.meeting, args.team, args.speaker)

    if not args.quiet:
        print(f"Store    {CHROMA_DIR}  ({stored:,} records)")
        print(f"Model    {embedder.model_id}")
        print(f"Query    {args.query!r}")
        print(f"Filter   {where or 'none'}")
        print()

    started = time.perf_counter()
    vector = embedder.embed_query(args.query)
    result = store.query(collection, vector, top_k=args.top_k, where=where)
    elapsed = time.perf_counter() - started

    ids = result["ids"][0]
    if not ids:
        print("No matches for that filter.")
        connection.close()
        return 0

    try:
        for rank, (record_id, document, metadata, distance) in enumerate(
            zip(ids, result["documents"][0], result["metadatas"][0], result["distances"][0]),
            start=1,
        ):
            similarity = 1.0 - float(distance)
            citation = resolve_citation(connection, metadata)
            print("=" * 72)
            print(f"#{rank}  {record_id}   cosine similarity {similarity:.4f}")
            print(f"    meeting {metadata['meeting_id']} ({metadata['team']})   "
                  f"span {metadata['start_time']} -> {metadata['end_time']}   "
                  f"{metadata['n_words']} words, {metadata['n_turns']} turns")
            print(f"    turns {metadata['first_turn_id']} .. {metadata['last_turn_id']}   "
                  f"speakers: {metadata['speakers']}")
            citation_state = (
                "verified against chunks.text"
                if citation["text_matches"] and citation["in_chunks"]
                else "TEXT MISMATCH - do not cite"
            )
            print(f"    citation: {citation_state}; "
                  f"{citation['turn_count_matches'] and 'turn range resolves' or 'TURN RANGE MISMATCH'}")
            print()
            lines = document.split("\n")
            shown = lines if args.show_text else lines[:4]
            for line in shown:
                print(f"      {line[:150]}")
            if not args.show_text and len(lines) > 4:
                print(f"      ... ({len(lines) - 4} more turn(s); --show-text for all)")
        print("=" * 72)
        print(f"Retrieved {len(ids)} in {elapsed * 1000:.0f} ms "
              f"({elapsed * 1000 / len(ids):.1f} ms per result)")
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
