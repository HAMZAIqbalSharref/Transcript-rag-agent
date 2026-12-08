"""
Stage 3 entry point: turns in SQLite -> chunks in SQLite, plus a report.

Run from the project root:

    python -m chunk.run_chunk                      # build + store + verify + report
    python -m chunk.run_chunk --meeting ES2002a --show 3
    python -m chunk.run_chunk --target-words 180 --overlap-words 40
    python -m chunk.run_chunk --write              # persist; without it, dry run
    python -m chunk.run_chunk --no-verify

WHY CHUNKING READS THE DATABASE AND NOT THE FILES
-------------------------------------------------
Stage 1 already parsed and proved every turn verbatim against its source file.
Re-reading the .txt files here would create a second, independent parser path:
if the two ever disagreed, we would have chunks that point at text nobody can
find in the file. There is exactly one reader of the transcripts (ingest), and
chunking consumes its output. The chain is:

    transcript .txt  --ingest-->  turns (verbatim)  --chunk-->  chunks
                                     ^                              |
                                     |  citation verification       |
                                     +------------------------------+

That is why verify() checks every chunk against `turns`, not against
`chunks.text`: if a chunk disagrees with the turns, the chunk is wrong.

WHAT VERIFICATION ACTUALLY PROVES
---------------------------------
1. CORE TILING. The non-repeated parts of consecutive chunks are adjacent and
   start at turn 0, and the last one ends at the final turn. So no turn is lost
   and no turn appears in two "own content" ranges.
2. TEXT ROUND-TRIP. Re-rendering the chunk's turn range reproduces chunks.text
   exactly. So the text in the database is a faithful rendering of those turns.
3. VERBATIM. Every turn's text is a literal substring of its chunk's text, so a
   quote that passes the turn check also exists inside the chunk.
4. LOCATORS. first/last turn ids resolve to the turn indices in the range, and
   the timestamps match those turns.
5. METADATA. Every chunk names its meeting, team, range, speakers, sizes.

Defaults are conservative for a reason: a dry run costs nothing, and a chunking
change rewrites every boundary in the corpus.
"""

from __future__ import annotations

import argparse
import collections
import sys
import time

from chunk.chunker import (
    TOKENS_PER_WORD,
    Chunk,
    ChunkConfig,
    build_all,
    render_chunk_text,
)
from config import DB_PATH
from ingest.db import open_database, replace_chunks
from ingest.parse import Meeting, Turn


# --------------------------------------------------------------------------
# Database  ->  Meeting objects
# --------------------------------------------------------------------------


def load_meetings(connection) -> list[Meeting]:
    """Rebuild Meeting objects from the stored rows.

    The chunker wants the same objects ingestion produced, so we reconstruct
    them rather than teaching the chunker to speak SQL. Reconstructing is safe
    because turns are stored verbatim - this is a read, not a re-parse.
    """
    meetings: list[Meeting] = []
    for row in connection.execute(
        "SELECT meeting_id, team, letter, seq, source, path, source_sha "
        "FROM meetings ORDER BY meeting_id"
    ):
        turn_rows = connection.execute(
            "SELECT idx, start_time, start_seconds, speaker, text "
            "FROM turns WHERE meeting_id = ? ORDER BY idx",
            (row["meeting_id"],),
        ).fetchall()
        turns = tuple(
            Turn(
                meeting_id=row["meeting_id"],
                idx=turn["idx"],
                start_time=turn["start_time"],
                start_seconds=turn["start_seconds"],
                speaker=turn["speaker"],
                text=turn["text"],
            )
            for turn in turn_rows
        )
        meetings.append(
            Meeting(
                meeting_id=row["meeting_id"],
                team=row["team"],
                letter=row["letter"],
                seq=row["seq"],
                source=row["source"],
                path=row["path"],
                source_sha=row["source_sha"],
                turns=turns,
            )
        )
    return meetings


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------


def verify(connection, config: ChunkConfig) -> list[str]:
    """Prove the stored chunks are a faithful, gapless window onto the turns."""
    problems: list[str] = []

    meetings = connection.execute(
        "SELECT meeting_id, n_turns, n_words FROM meetings ORDER BY meeting_id"
    ).fetchall()

    for meeting in meetings:
        meeting_id = meeting["meeting_id"]
        turns = {
            row["idx"]: row
            for row in connection.execute(
                "SELECT idx, turn_id, start_time, start_seconds, speaker, text "
                "FROM turns WHERE meeting_id = ? ORDER BY idx",
                (meeting_id,),
            )
        }
        if not turns:
            problems.append(f"{meeting_id}: has no turns in the database")
            continue

        chunks = connection.execute(
            "SELECT * FROM chunks WHERE meeting_id = ? ORDER BY ordinal",
            (meeting_id,),
        ).fetchall()
        if not chunks:
            problems.append(f"{meeting_id}: has no chunks")
            continue

        expected_core_start = 0
        core_words = 0

        for position, chunk in enumerate(chunks):
            # --- 1. ordering and tiling ---------------------------------
            if chunk["ordinal"] != position:
                problems.append(
                    f"{chunk['chunk_id']}: ordinal {chunk['ordinal']} out of sequence"
                )
            if chunk["core_first_turn_idx"] != expected_core_start:
                problems.append(
                    f"{chunk['chunk_id']}: core starts at turn "
                    f"{chunk['core_first_turn_idx']}, expected {expected_core_start} "
                    f"(turn would be lost or duplicated)"
                )
            expected_core_start = chunk["last_turn_idx"] + 1

            if not (
                0 <= chunk["first_turn_idx"] <= chunk["core_first_turn_idx"]
                <= chunk["last_turn_idx"] < len(turns)
            ):
                problems.append(f"{chunk['chunk_id']}: turn range is out of bounds")
                continue

            window = [turns[i] for i in range(chunk["first_turn_idx"], chunk["last_turn_idx"] + 1)]
            chunk_core = sum(
                len(turns[i]["text"].split())
                for i in range(chunk["core_first_turn_idx"], chunk["last_turn_idx"] + 1)
            )
            core_words += chunk_core

            # The size decomposition must be exact: final = core + overlap.
            # The report reads maximum core size as (n_words - overlap_words),
            # so if this invariant ever broke, the report would quietly lie.
            window_words = sum(len(turn["text"].split()) for turn in window)
            if chunk["n_words"] != window_words:
                problems.append(
                    f"{chunk['chunk_id']}: n_words {chunk['n_words']} != "
                    f"{window_words} words in its turn range"
                )
            if chunk["n_words"] != chunk_core + chunk["overlap_words"]:
                problems.append(
                    f"{chunk['chunk_id']}: n_words {chunk['n_words']} != core "
                    f"{chunk_core} + overlap {chunk['overlap_words']}"
                )
            if chunk["is_oversize"] != int(chunk_core > config.max_words):
                problems.append(
                    f"{chunk['chunk_id']}: is_oversize={chunk['is_oversize']} but "
                    f"core is {chunk_core} words (max_words {config.max_words})"
                )

            # --- 2. text round-trip -------------------------------------
            expected_text = "\n".join(
                f"[{turn['start_time']}] {turn['speaker']}: {turn['text']}" for turn in window
            )
            if chunk["text"] != expected_text:
                problems.append(f"{chunk['chunk_id']}: stored text is not a re-render of its turns")

            # --- 3. verbatim: the turn text survives inside the chunk too -
            for turn in window:
                if turn["text"] not in chunk["text"]:
                    problems.append(
                        f"{chunk['chunk_id']}: turn {turn['idx']:04d} text is missing from chunk text"
                    )

            # --- 4. locators --------------------------------------------
            for key, index in (
                ("first_turn_id", chunk["first_turn_idx"]),
                ("last_turn_id", chunk["last_turn_idx"]),
            ):
                if chunk[key] != turns[index]["turn_id"]:
                    problems.append(
                        f"{chunk['chunk_id']}: {key} {chunk[key]!r} does not match turn "
                        f"{index} ({turns[index]['turn_id']!r})"
                    )
            if chunk["start_time"] != turns[chunk["first_turn_idx"]]["start_time"]:
                problems.append(f"{chunk['chunk_id']}: start_time disagrees with its first turn")
            if chunk["end_time"] != turns[chunk["last_turn_idx"]]["start_time"]:
                problems.append(f"{chunk['chunk_id']}: end_time disagrees with its last turn")

            # --- 5. metadata sanity -------------------------------------
            for column in ("meeting_id", "team", "speakers", "text"):
                if not str(chunk[column]).strip():
                    problems.append(f"{chunk['chunk_id']}: empty {column}")
            if chunk["n_words"] <= 0 or chunk["n_turns"] <= 0:
                problems.append(f"{chunk['chunk_id']}: zero-size chunk")
            if chunk["first_turn_id"].split("#")[0] != meeting_id:
                problems.append(
                    f"{chunk['chunk_id']}: contains turns of another meeting "
                    f"({chunk['first_turn_id']})"
                )

        # --- 1b. tiling must consume the whole meeting ------------------
        if expected_core_start != len(turns):
            problems.append(
                f"{meeting_id}: chunks cover turns 0..{expected_core_start - 1}, "
                f"but the meeting has {len(turns)} turns"
            )
        if core_words != meeting["n_words"]:
            problems.append(
                f"{meeting_id}: chunk cores hold {core_words} words, meeting has "
                f"{meeting['n_words']} (text lost or duplicated in the core)"
            )

    return problems


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def print_chunk(chunk, width: int = 98) -> None:
    """Print one chunk the way a reviewer needs it: identity, locator, text."""
    print()
    print("-" * 72)
    print(f"{chunk['chunk_id']}   meeting {chunk['meeting_id']}   "
          f"team {chunk['team']}   chunk {chunk['ordinal']} of the meeting")
    print(f"  turns {chunk['first_turn_idx']}..{chunk['last_turn_idx']}  "
          f"({chunk['first_turn_id']} .. {chunk['last_turn_id']})")
    print(f"  span {chunk['start_time']} -> {chunk['end_time']}   "
          f"{chunk['n_turns']} turns   {chunk['n_words']} words   "
          f"~{chunk['est_tokens']} tokens")
    print(f"  speakers {chunk['speakers']}")
    print(f"  overlap {chunk['overlap_words']} words   "
          f"oversize {bool(chunk['is_oversize'])}")
    print()
    text = chunk["text"]
    lines = text.split("\n")
    for line in lines[:14]:
        print(f"    {line[:width]}")
    if len(lines) > 14:
        print(f"    ... ({len(lines) - 14} more turn(s) in this chunk)")


def print_report(connection, config: ChunkConfig, elapsed: float, sample: list) -> None:
    """The numbers the stage asks for: counts, sizes, gaps, errors."""
    total_chunks = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    totals = connection.execute(
        "SELECT COUNT(*) AS n, SUM(n_words) AS words, SUM(n_turns) AS turns, "
        "       MIN(n_words) AS min_words, MAX(n_words) AS max_words, "
        "       AVG(n_words) AS avg_words, AVG(n_turns) AS avg_turns, "
        "       SUM(est_tokens) AS tokens, SUM(overlap_words) AS overlap, "
        "       SUM(is_oversize) AS oversize "
        "FROM chunks"
    ).fetchone()
    meetings = connection.execute("SELECT COUNT(*) FROM meetings").fetchone()[0]
    chunked = connection.execute(
        "SELECT COUNT(DISTINCT meeting_id) FROM chunks"
    ).fetchone()[0]
    corpus_words = connection.execute("SELECT SUM(n_words) FROM meetings").fetchone()[0]

    # Core = own content; overlap is repeated text added on top. n_words is
    # always core + overlap, so core is derivable without a join. The report
    # shows both, because max_words is a ceiling on the CORE, not on the final
    # stored size: a 380-word core with 70 words of overlap is a 450-word chunk
    # that never broke the ceiling.
    core = connection.execute(
        "SELECT AVG(n_words - overlap_words) AS avg_core, "
        "       MAX(n_words - overlap_words) AS max_core, "
        "       MIN(n_words - overlap_words) AS min_core FROM chunks"
    ).fetchone()
    over_core = connection.execute(
        "SELECT COUNT(*) FROM chunks WHERE n_words - overlap_words > ?",
        (config.max_words,),
    ).fetchone()[0]
    # Cause 1 of OVERSIZE: the core is a single turn (core_first == last).
    over_single = connection.execute(
        "SELECT COUNT(*) FROM chunks WHERE n_words - overlap_words > ? "
        "AND core_first_turn_idx = last_turn_idx",
        (config.max_words,),
    ).fetchone()[0]
    over_final = connection.execute(
        "SELECT COUNT(*) FROM chunks WHERE n_words > ?", (config.max_words,)
    ).fetchone()[0]

    print()
    print("=" * 72)
    print("CHUNK REPORT")
    print("=" * 72)
    print(f"  meetings processed        {meetings:>8}")
    print(f"  meetings with chunks      {chunked:>8}"
          + ("" if chunked == meetings else "   <- MISMATCH"))
    print(f"  total chunks              {total_chunks:>8,}")
    print(f"  chunks per meeting        {total_chunks / meetings:>8.1f}  (average)")
    print(f"  average chunk size        {totals['avg_words']:>8.1f} words "
          f"({totals['avg_turns']:.1f} turns, "
          f"~{totals['avg_words'] * TOKENS_PER_WORD:.0f} tokens)")
    print(f"    of which overlapping    {totals['overlap'] / total_chunks:>8.1f} words "
          f"(average repeated context per chunk, new content "
          f"{core['avg_core']:.1f})")
    print(f"  minimum chunk size        {totals['min_words']:>8}   words   (final)")
    print(f"  maximum chunk size        {totals['max_words']:>8}   words   (final, "
          f"core + overlap)")
    print(f"  maximum core size         {core['max_core']:>8}   words   "
          f"(own content, before overlap)")
    print(f"  total words in chunks     {totals['words']:>8,}")
    print(f"  total words in meetings   {corpus_words:>8,}")
    duplication = (totals["words"] - corpus_words) / corpus_words * 100
    print(f"  duplicated by overlap     {totals['overlap']:>8,} words "
          f"({duplication:.1f}% of the corpus)")
    print(f"  estimated tokens          {totals['tokens']:>8,}")
    print()
    print(f"  chunks with final size > max_words ({config.max_words}): {over_final:>6}")
    print(f"    own content also > max_words              {over_core:>6}   "
          f"<- is_oversize = 1")
    print(f"        one turn alone > max_words             {over_single:>6}   "
          f"(kept whole, never split)")
    print(f"        a <min_words scrap merged onto one     {over_core - over_single:>6}   "
          f"(bounded by min_words - 1 = {config.min_words - 1})")
    print(f"    own content <= max_words, overlap pushed  {over_final - over_core:>6}")
    print(f"  elapsed                   {elapsed:>8.2f}s")

    # --- size distribution: the shape of the result, not just its mean ---
    print()
    print("CHUNK SIZE DISTRIBUTION (final size, overlap included)")
    print("-" * 72)
    buckets = [(0, 100), (100, 200), (200, 300), (300, 400), (400, 10**9)]
    for low, high in buckets:
        count = connection.execute(
            "SELECT COUNT(*) FROM chunks WHERE n_words >= ? AND n_words < ?",
            (low, high),
        ).fetchone()[0]
        share = count / total_chunks * 100
        bar = "#" * int(round(share / 2))
        label = f"{low}-{high}" if high < 10**9 else f"{low}+"
        print(f"  {label:>10} words  {count:>6,}  {share:>5.1f}%  {bar}")

    print()
    print("CONFIGURATION")
    print("-" * 72)
    print(f"  target_words {config.target_words}   max_words {config.max_words}   "
          f"min_words {config.min_words}")
    print(f"  overlap_words {config.overlap_words}   pause_seconds {config.pause_seconds}   "
          f"lookahead_turns {config.lookahead_turns}")
    print("  pause signal  start-to-start gap, NOT true silence: the corpus records")
    print("                only a START time per turn (no turn end times exist), so")
    print("                the gap includes the previous speaker's talking time.")

    # --- the requested "missing metadata" and "errors" lines -------------
    print()
    print("QUALITY CHECKS")
    print("-" * 72)
    missing = connection.execute(
        "SELECT COUNT(*) FROM chunks WHERE "
        "TRIM(meeting_id) = '' OR TRIM(team) = '' OR TRIM(speakers) = '' "
        "OR TRIM(start_time) = '' OR TRIM(end_time) = '' OR TRIM(first_turn_id) = '' "
        "OR TRIM(last_turn_id) = '' OR TRIM(text) = '' OR n_words <= 0"
    ).fetchone()[0]
    print(f"  chunks with missing metadata      {missing:>6}")
    short = connection.execute(
        "SELECT COUNT(*) FROM chunks WHERE n_words < ?", (config.min_words,)
    ).fetchone()[0]
    print(f"  chunks under min_words            {short:>6}  "
          f"(<{config.min_words}; last chunk of a meeting, or a lone oversize turn)")
    # These are boundaries where the turn immediately before the boundary is
    # itself longer than the overlap ceiling (1.5 x overlap_words), so no
    # overlap could be taken without duplicating 100+ words. Choosing no overlap
    # there is deliberate, not a bug: the alternatives are giant duplication or
    # a mid-turn cut, and we allow neither.
    no_overlap = connection.execute(
        "SELECT COUNT(*) FROM chunks WHERE ordinal > 0 AND overlap_words = 0"
    ).fetchone()[0]
    print(f"  chunks with no overlap            {no_overlap:>6}  "
          f"(previous turn too long to repeat: > "
          f"{int(config.overlap_words * 1.5)} words)")
    spanning = connection.execute(
        "SELECT COUNT(*) FROM chunks WHERE "
        "SUBSTR(first_turn_id, 1, INSTR(first_turn_id, '#') - 1) <> meeting_id"
    ).fetchone()[0]
    print(f"  chunks spanning two meetings      {spanning:>6}")
    unlinked = connection.execute(
        "SELECT COUNT(*) FROM chunks c LEFT JOIN meetings m "
        "ON m.meeting_id = c.meeting_id WHERE m.meeting_id IS NULL"
    ).fetchone()[0]
    print(f"  chunks with no parent meeting     {unlinked:>6}")

    if sample:
        print()
        print("SAMPLE CHUNKS (real, from the database)")
        print("=" * 72)
        for chunk in sample:
            print_chunk(chunk)


def pick_samples(connection, meeting_id: str | None, count: int) -> list:
    """Choose chunks worth showing: a normal one and an oversize one."""
    samples = []
    if meeting_id:
        samples = connection.execute(
            "SELECT * FROM chunks WHERE meeting_id = ? ORDER BY ordinal",
            (meeting_id,),
        ).fetchall()[:count]
        return samples

    # Default: the first meeting in the corpus (small, readable), then one
    # oversize chunk so the edge case is visible rather than only counted.
    first = connection.execute(
        "SELECT * FROM chunks ORDER BY meeting_id, ordinal LIMIT ?", (max(1, count - 1),)
    ).fetchall()
    samples.extend(first)
    oversize = connection.execute(
        "SELECT * FROM chunks WHERE is_oversize = 1 ORDER BY n_words DESC LIMIT 1"
    ).fetchone()
    if oversize:
        samples.append(oversize)
    return samples


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chunk ingested meetings into retrievable units (Stage 3)."
    )
    parser.add_argument("--target-words", type=int, default=250)
    parser.add_argument("--max-words", type=int, default=400)
    parser.add_argument("--min-words", type=int, default=120)
    parser.add_argument("--overlap-words", type=int, default=50)
    parser.add_argument("--pause-seconds", type=int, default=4)
    parser.add_argument("--lookahead-turns", type=int, default=6)
    parser.add_argument("--meeting", default=None,
                        help="show sample chunks from only this meeting id")
    parser.add_argument("--show", type=int, default=2,
                        help="how many sample chunks to print (0 to skip)")
    parser.add_argument("--write", action="store_true",
                        help="store the chunks (default is a dry run)")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the chunk verification pass")
    args = parser.parse_args(argv)

    config = ChunkConfig(
        target_words=args.target_words,
        max_words=args.max_words,
        min_words=args.min_words,
        overlap_words=args.overlap_words,
        pause_seconds=args.pause_seconds,
        lookahead_turns=args.lookahead_turns,
    )

    if not DB_PATH.is_file():
        raise SystemExit(
            f"No database at {DB_PATH}. Run: python -m ingest.run_ingest"
        )

    print(f"Database   {DB_PATH}")
    print(f"Config     target={config.target_words} max={config.max_words} "
          f"min={config.min_words} overlap={config.overlap_words} "
          f"pause={config.pause_seconds}s")

    started = time.perf_counter()
    connection = open_database(DB_PATH)
    try:
        meetings = load_meetings(connection)
        chunks: list[Chunk] = build_all(meetings, config)
        if not chunks:
            raise SystemExit("No chunks were produced - is the database empty?")

        if args.write:
            replace_chunks(connection, chunks)
            print(f"Stored     {len(chunks):,} chunks")
        else:
            print("Dry run    nothing written (pass --write to store)")

        elapsed = time.perf_counter() - started

        # Report straight from the tables, so the numbers describe what was
        # actually stored rather than what we think we built.
        if not args.write:
            return 0

        if args.no_verify:
            print("\nVerification skipped (--no-verify).")
        else:
            print()
            print("CHUNK VERIFICATION")
            print("-" * 72)
            problems = verify(connection, config)
            if problems:
                print(f"  FAILED - {len(problems)} problem(s):")
                for problem in problems[:20]:
                    print(f"    - {problem}")
                if len(problems) > 20:
                    print(f"    ... and {len(problems) - 20} more")
                return 1
            print("  PASSED - chunk cores tile every meeting exactly once, every")
            print("           chunk text re-renders from its turns, every turn's")
            print("           words are inside its chunk, every locator resolves.")

        samples = pick_samples(connection, args.meeting, args.show)
        print_report(connection, config, elapsed, samples)
        return 0
    finally:
        connection.close()


if __name__ == "__main__":
    sys.exit(main())
