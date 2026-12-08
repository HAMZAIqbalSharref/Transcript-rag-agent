"""
Command-line entry point for ingestion: all dataset formats -> SQLite.

Run from the project root:

    python -m ingest.run_ingest                 # full run + audit + verification
    python -m ingest.run_ingest --limit 5       # first 5 transcripts (fast loop)
    python -m ingest.run_ingest --no-verify     # skip the re-read check

WHAT THIS STAGE DOES, IN ORDER
------------------------------
    1. audit      measure the format of every transcript (no trust, no guessing)
    2. read       credits file, task catalog, then each transcript
    3. extract    turns, metadata, candidate speaker claims
    4. store      meetings, turns, sources, links, questions, claims
    5. verify     re-read every source file and prove nothing was altered

Step 1 before step 2 is the point of the stage. The audit says what the files
actually look like; the parser then enforces exactly those invariants. If the
dataset ever changes shape, the audit reports it instead of the parser silently
producing subtly wrong meetings.

FAILURE POLICY
--------------
A transcript that cannot be parsed is recorded as a failure and skipped; the
rest of the corpus still lands. A *silent* skip would be worse than a crash, so
the count and the reasons are printed at the end and the exit code is non-zero.
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

from config import (
    CREDITS_PATH,
    DB_PATH,
    QUESTIONS_PATH,
    TRANSCRIPTS_DIR,
)
from ingest.audit import audit_corpus
from ingest.db import open_database, replace_all
from ingest.parse import (
    TURN_HEADER_RE,
    Meeting,
    count_words_without_fillers,
    parse_transcript,
)
from ingest.sources import parse_credits, parse_questions
from ingest.speakers import extract_all_claims, summarize as summarize_claims


def discover_transcripts(directory: Path) -> list[Path]:
    """Return every .txt transcript, sorted by filename.

    Sorted so runs are comparable and log output is stable. A list (not a
    generator) because --limit needs slicing and the accidental-report counts
    need a length.
    """
    if not directory.is_dir():
        raise SystemExit(
            f"Transcript directory not found: {directory}\n"
            f"Set CATALYST_DATASET to the build-test folder if it lives elsewhere."
        )
    return sorted(directory.glob("*.txt"))


def ingest(
    transcripts_dir: Path,
    db_path: Path,
    limit: int | None = None,
) -> dict:
    """Run the whole ingestion and return a summary dict.

    Returns keys: files, meetings, turns, words, words_no_fillers, teams,
    seconds, db_path, failures, audit, credits, catalog, claims.
    """
    files = discover_transcripts(transcripts_dir)
    selected = files[:limit] if limit is not None else files
    started = time.perf_counter()

    # --- 1. audit before parsing ---------------------------------------
    # The audit reads the same files but builds no objects. Doing it first
    # means a structural surprise is reported even if parsing then fails.
    audit = audit_corpus(transcripts_dir)

    # --- 2/3. parse, capturing per-file failures -----------------------
    meetings: list[Meeting] = []
    failures: list[tuple[str, str]] = []
    for path in selected:
        try:
            meetings.append(parse_transcript(path))
        except Exception as error:            # noqa: BLE001 - we report and continue
            failures.append((path.name, f"{type(error).__name__}: {error}"))

    if not meetings:
        raise SystemExit(f"Every transcript failed to parse. First error: {failures[0][1]}")

    # --- 2. non-transcript artifacts -----------------------------------
    # These are optional in the sense that the code does not crash without
    # them, but their absence is reported rather than ignored: a missing
    # credits file is a licensing gap, a missing catalog is a missing task.
    credits = parse_credits(CREDITS_PATH) if CREDITS_PATH.is_file() else None
    catalog = parse_questions(QUESTIONS_PATH) if QUESTIONS_PATH.is_file() else None

    claims = extract_all_claims(meetings)

    # --- 4. store -------------------------------------------------------
    connection = open_database(db_path)
    try:
        replace_all(connection, meetings, credits=credits, catalog=catalog, claims=claims)
        stored_meetings, stored_turns = _count_rows(connection)
    finally:
        connection.close()

    elapsed = time.perf_counter() - started

    return {
        "files": len(selected),
        "meetings": stored_meetings,
        "turns": stored_turns,
        "words": sum(meeting.n_words for meeting in meetings),
        "words_no_fillers": sum(
            count_words_without_fillers(turn.text)
            for meeting in meetings
            for turn in meeting.turns
        ),
        "teams": len({meeting.team for meeting in meetings}),
        "seconds": elapsed,
        "db_path": db_path,
        "failures": failures,
        "audit": audit,
        "credits": credits,
        "catalog": catalog,
        "claims": summarize_claims(claims),
    }


def _count_rows(connection) -> tuple[int, int]:
    """Read row counts back from the database (not from memory)."""
    meetings = connection.execute("SELECT COUNT(*) FROM meetings").fetchone()[0]
    turns = connection.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
    return meetings, turns


def verify(connection, transcripts_dir: Path) -> list[str]:
    """Re-read every source file and prove the database matches it.

    Checks, in order of importance:

    1. VERBATIM TEXT. Every stored turn text is a literal substring of its
       source file. This is the guarantee the whole project rests on: if a
       quote is inside stored text, and stored text is inside the source, the
       quote is inside the source and passes the citation checker.
    2. Turn count and index continuity, against the file's own headers.
    3. Provenance. Every meeting must be linked to the credits file.
    4. Speaker claims must point at a real turn (no orphan evidence).
    5. The task catalog must be present and internally sane.

    Returns human-readable problems; empty means verified.
    """
    problems: list[str] = []

    rows = connection.execute(
        "SELECT meeting_id, team, path, n_turns FROM meetings ORDER BY meeting_id"
    ).fetchall()

    for row in rows:
        source_path = transcripts_dir / row["path"]
        if not source_path.exists():
            problems.append(f"{row['meeting_id']}: source file missing ({source_path})")
            continue

        raw = source_path.read_text(encoding="utf-8")
        header_turn_count = sum(1 for line in raw.split("\n") if TURN_HEADER_RE.match(line))
        if header_turn_count != row["n_turns"]:
            problems.append(
                f"{row['meeting_id']}: file has {header_turn_count} turns, "
                f"database has {row['n_turns']}"
            )

        turns = connection.execute(
            "SELECT idx, text FROM turns WHERE meeting_id = ? ORDER BY idx",
            (row["meeting_id"],),
        ).fetchall()

        indices = [turn["idx"] for turn in turns]
        if indices != list(range(len(indices))):
            problems.append(f"{row['meeting_id']}: turn indices are not contiguous")

        for turn in turns:
            if turn["text"] not in raw:
                problems.append(
                    f"{row['meeting_id']}#{turn['idx']:04d}: stored text is not a "
                    f"substring of the source file (text was altered)"
                )

    # --- 3. provenance ---------------------------------------------------
    unlinked = connection.execute(
        "SELECT m.meeting_id FROM meetings m "
        "LEFT JOIN meeting_sources ms "
        "  ON ms.meeting_id = m.meeting_id AND ms.relation = 'credits' "
        "WHERE ms.source_id IS NULL"
    ).fetchall()
    for row in unlinked:
        problems.append(f"{row['meeting_id']}: no credits provenance link")

    # --- 4. claims point at real turns ----------------------------------
    orphan_claims = connection.execute(
        "SELECT COUNT(*) FROM speaker_claims c "
        "LEFT JOIN turns t ON t.turn_id = c.turn_id "
        "WHERE t.turn_id IS NULL"
    ).fetchone()[0]
    if orphan_claims:
        problems.append(f"{orphan_claims} speaker claim(s) reference a missing turn")

    # --- 5. catalog -------------------------------------------------------
    catalog_rows = connection.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
    duplicates = connection.execute(
        "SELECT COUNT(*) FROM (SELECT question_id FROM questions "
        "GROUP BY question_id HAVING COUNT(*) > 1)"
    ).fetchone()[0]
    if duplicates:
        problems.append(f"{duplicates} duplicate question_id value(s)")
    if catalog_rows == 0:
        problems.append("task catalog is empty (questions.json not ingested)")

    return problems


def print_audit(audit) -> None:
    """Print what the corpus actually looks like, with counts not adjectives."""
    extra = audit.extra
    print()
    print("FORMAT AUDIT")
    print("-" * 72)
    print(f"  files measured                {extra['files']:>6}")
    print(f"  turns measured                {extra['turns']:>6,}")
    print(f"  distinct header key orders    {len(extra['header_orders']):>6}   {extra['header_orders']}")
    print(f"  distinct speaker-label sets   {len(extra['speaker_sets']):>6}   {extra['speaker_sets']}")
    print(f"  distinct body-line shapes     {len(extra['body_line_shapes']):>6}   {extra['body_line_shapes']}")
    print(f"  CRLF files                    {extra['crlf_files']:>6}")
    print(f"  files with BOM                {extra['bom_files']:>6}")
    print(f"  non-ASCII characters          {extra['non_ascii_total']:>6}")
    print(f"  files with repeated start time{extra['files_with_duplicate_times']:>6}   "
          f"(turn order = file position, not clock)")

    for severity in ("ERROR", "WARNING", "INFO"):
        findings = audit.by_severity(severity)
        if not findings:
            continue
        print(f"\n  {severity} ({len(findings)}):")
        for finding in findings[:12]:
            print(f"    - [{finding.subject}] {finding.message}")
        if len(findings) > 12:
            print(f"    ... and {len(findings) - 12} more")


def print_provenance(summary: dict, connection) -> None:
    """Report what else was ingested and how it links to meetings."""
    credits = summary["credits"]
    catalog = summary["catalog"]

    print()
    print("PROVENANCE AND RELATED FILES")
    print("-" * 72)
    if credits is None:
        print("  CREDITS.txt            NOT FOUND  <- licensing gap, report it")
    else:
        linked = connection.execute(
            "SELECT COUNT(*) FROM meeting_sources WHERE relation = 'credits'"
        ).fetchone()[0]
        print(f"  credits file           {credits.source.path} "
              f"({credits.source.n_bytes:,} bytes, {credits.source.encoding})")
        print(f"  attribution            {credits.source_org[:58]}")
        print(f"  licence                {credits.licence_code or 'not stated in file'}")
        print(f"  scope                  {credits.scope} - applies to {linked} meetings")
    if catalog is None:
        print("  questions.json         NOT FOUND  <- no graded task catalog")
    else:
        print(f"  task catalog           {catalog.source.path}: "
              f"{len(catalog.questions)} questions, {len(catalog.teams)} teams")
        print(f"  brief task             {catalog.brief_task.team} - "
              f"{catalog.brief_task.instruction}")

    # Speaker evidence is reported as candidates, never as facts: the corpus
    # has no speaker table, so names/roles can only come from the dialogue.
    claim_stats = summary["claims"]
    print(f"  speaker claims         {claim_stats['total']} rows of evidence -> "
          f"{claim_stats['distinct']} distinct findings "
          f"({claim_stats['distinct_by_kind']})")
    print(f"  meetings with evidence  names: {claim_stats['meetings_with_a_name_claim']}, "
          f"roles: {claim_stats['meetings_with_a_role_claim']} (of {summary['meetings']})")


def print_coverage_checks(summary: dict, connection) -> None:
    """Cross-check the task catalog against the meetings we actually have.

    This is the kind of validation that only exists if you look at two files at
    once: every team named in a question must exist as a meeting series, and the
    brief team must exist too. Without it, Stage 6 would discover the gap as a
    confusing empty retrieval result.
    """
    catalog = summary["catalog"]
    if catalog is None:
        return

    corpus_teams = {
        row["team"] for row in connection.execute("SELECT DISTINCT team FROM meetings")
    }
    missing_question_teams = [t for t in catalog.teams if t not in corpus_teams]
    brief_missing = catalog.brief_task.team not in corpus_teams

    print()
    print("TASK CATALOG vs CORPUS")
    print("-" * 72)
    print(f"  teams named in questions      {len(catalog.teams):>6}")
    print(f"  teams present in transcripts  {len(corpus_teams):>6}")
    print(f"  question teams with no data   {len(missing_question_teams):>6}"
          + (f"   {missing_question_teams}" if missing_question_teams else ""))
    print(f"  brief team present            {'yes' if not brief_missing else 'NO'}   "
          f"({catalog.brief_task.team})")

    # Meetings per question team: a question that needs a change across time
    # needs at least two meetings, which the spec states explicitly.
    thin = []
    for team in catalog.teams:
        count = connection.execute(
            "SELECT COUNT(*) FROM meetings WHERE team = ?", (team,)
        ).fetchone()[0]
        if count < 2:
            thin.append((team, count))
    print(f"  question teams with <2 meetings{len(thin):>5}"
          + (f"   {thin}" if thin else ""))


def print_report(summary: dict, connection) -> None:
    """Human-readable summary: volume, structure, and corpus shape."""
    print()
    print("=" * 72)
    print("INGEST REPORT")
    print("=" * 72)
    print(f"  transcripts parsed   {summary['files']:>10,}")
    print(f"  meetings stored      {summary['meetings']:>10,}")
    print(f"  turns stored         {summary['turns']:>10,}")
    print(f"  teams                {summary['teams']:>10,}")
    print(f"  words (whitespace)   {summary['words']:>10,}")
    print(f"  words (no fillers)   {summary['words_no_fillers']:>10,}")
    print(f"  elapsed              {summary['seconds']:>10.2f}s")
    print(f"  database             {summary['db_path']}")

    print()
    print("CORPUS SHAPE")
    print("-" * 72)
    per_team = connection.execute(
        "SELECT team, COUNT(*) AS meetings, SUM(n_turns) AS turns, SUM(n_words) AS words "
        "FROM meetings GROUP BY team ORDER BY team"
    ).fetchall()

    distribution = collections.Counter(row["meetings"] for row in per_team)
    for meeting_count, team_count in sorted(distribution.items()):
        print(f"  teams with {meeting_count} meeting(s): {team_count}")

    short = [row for row in per_team if row["meetings"] != 4]
    for row in short:
        ids = connection.execute(
            "SELECT meeting_id FROM meetings WHERE team = ? ORDER BY seq", (row["team"],)
        ).fetchall()
        listed = ", ".join(meeting["meeting_id"] for meeting in ids)
        print(f"  not four meetings: {row['team']} -> {listed}")

    print()
    print("LARGEST / SMALLEST MEETINGS")
    print("-" * 72)
    extremes = connection.execute(
        "SELECT meeting_id, n_turns, n_words FROM meetings ORDER BY n_words DESC LIMIT 3"
    ).fetchall()
    for row in extremes:
        print(f"  largest   {row['meeting_id']:<10} {row['n_words']:>7,} words  "
              f"{row['n_turns']:>4} turns")
    extremes = connection.execute(
        "SELECT meeting_id, n_turns, n_words FROM meetings ORDER BY n_words ASC LIMIT 3"
    ).fetchall()
    for row in extremes:
        print(f"  smallest  {row['meeting_id']:<10} {row['n_words']:>7,} words  "
              f"{row['n_turns']:>4} turns")

    failures = summary["failures"]
    print()
    print("PARSE FAILURES")
    print("-" * 72)
    if not failures:
        print(f"  0 failures - all {summary['files']} transcripts parsed and stored")
    else:
        print(f"  {len(failures)} file(s) skipped:")
        for name, reason in failures[:10]:
            print(f"    - {name}: {reason}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingest the Catalyst Media dataset (transcripts, credits, task catalog)."
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="only ingest the first N transcripts (for quick iteration)",
    )
    parser.add_argument(
        "--no-verify", action="store_true",
        help="skip re-reading source files to prove stored text is verbatim",
    )
    args = parser.parse_args(argv)

    print(f"Dataset root      {TRANSCRIPTS_DIR.parent}")
    print(f"Transcripts       {TRANSCRIPTS_DIR}")
    print(f"Credits           {CREDITS_PATH}")
    print(f"Task catalog      {QUESTIONS_PATH}")

    summary = ingest(TRANSCRIPTS_DIR, DB_PATH, limit=args.limit)

    connection = open_database(DB_PATH)
    try:
        print_report(summary, connection)
        print_audit(summary["audit"])
        print_provenance(summary, connection)
        print_coverage_checks(summary, connection)

        if args.no_verify:
            print("\nVerification skipped (--no-verify).")
            return 1 if summary["failures"] else 0

        print()
        print("VERBATIM VERIFICATION")
        print("-" * 72)
        problems = verify(connection, TRANSCRIPTS_DIR)
        if problems:
            print(f"  FAILED - {len(problems)} problem(s):")
            for problem in problems[:20]:
                print(f"    - {problem}")
            if len(problems) > 20:
                print(f"    ... and {len(problems) - 20} more")
            return 1
        print("  PASSED - every stored turn is a literal substring of its source file,")
        print("           every meeting is linked to its credits, every claim has a turn.")
        return 1 if summary["failures"] else 0
    finally:
        connection.close()


if __name__ == "__main__":
    sys.exit(main())
