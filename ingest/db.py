"""
Storage layer: Turn / Meeting objects  ->  SQLite rows.

WHY SQLITE
----------
The Scheduler persisted state as flat JSON (memory.json, tasks.json) and that
was the right call there: one small client profile, rewritten wholesale, never
queried. Here the data is ~826,000 words that must be *searched and filtered*,
not just loaded. SQLite gives us:

  * real queries (filter by team, order by meeting sequence, range by time)
  * free full-text search (FTS5) in Stage 2 - no extra service
  * referential integrity (a turn cannot exist without its meeting)
  * one file, no server, no install, ships inside the repo

This module knows about tables and SQL and nothing about transscript text.
It never inspects or alters a Turn's words - it moves them.

SCHEMA VERSIONING
-----------------
SQLite has a built-in integer for exactly this: PRAGMA user_version. We stamp
it on creation. If the code later expects version 2 and the file says 1, we can
say "rebuild the database" instead of failing with a confusing missing-column
error five stages from now.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from config import SCHEMA_VERSION
from ingest.parse import Meeting

# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------
#
# Design notes, table by table:
#
# meetings
#   One row per transcript file. meeting_id is the natural primary key - it is
#   unique, stable and it is what citations must name.
#   UNIQUE(team, letter) encodes a real rule of the corpus: a team has at most
#   one meeting 'a', one 'b', and so on. If a feed ever repeated a letter, we
#   want ingestion to fail rather than silently create a duplicate.
#   source_sha is the file fingerprint: detects edited source files, and later
#   becomes the cache key that prevents re-embedding unchanged meetings.
#   n_words is denormalised (derivable by summing turns). Kept because the cost
#   model and the report both need "how big is this meeting" without a join.
#
# turns
#   The unit of evidence. text is stored verbatim - this is the column every
#   citation quote will be checked against, so it is also the column we
#   re-verify byte-for-byte after ingest.
#   turn_id is TEXT ("ES2002c#0466"), deterministic across rebuilds.
#   start_seconds is derived from start_time; both are stored because one is
#   for humans/reports and one is for comparisons and ORDER BY.
#   UNIQUE(meeting_id, idx) makes the ordering explicit and prevents a parser
#   bug from inserting two "turn 5"s.
#   ON DELETE CASCADE: deleting a meeting removes its turns automatically.

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meetings (
    meeting_id      TEXT PRIMARY KEY,
    team            TEXT NOT NULL,
    letter          TEXT NOT NULL,
    seq             INTEGER NOT NULL,
    source          TEXT NOT NULL,
    path            TEXT NOT NULL,
    source_sha      TEXT NOT NULL,
    n_turns         INTEGER NOT NULL,
    n_words         INTEGER NOT NULL,
    UNIQUE (team, letter),
    CHECK (length(letter) = 1),
    CHECK (seq >= 1)
);

CREATE TABLE IF NOT EXISTS turns (
    turn_id         TEXT PRIMARY KEY,
    meeting_id      TEXT NOT NULL REFERENCES meetings (meeting_id) ON DELETE CASCADE,
    idx             INTEGER NOT NULL,
    start_time      TEXT NOT NULL,
    start_seconds   INTEGER NOT NULL,
    speaker         TEXT NOT NULL,
    text            TEXT NOT NULL,
    UNIQUE (meeting_id, idx),
    CHECK (idx >= 0),
    CHECK (length(text) > 0)
);

-- Ordered read of one meeting ("give me ES2002c in order") is the most common
-- access pattern in every later stage, so it gets its own index.
CREATE INDEX IF NOT EXISTS idx_turns_meeting ON turns (meeting_id, idx);

-- "what did Speaker C say" and role analysis both need this one.
CREATE INDEX IF NOT EXISTS idx_turns_speaker ON turns (meeting_id, speaker);

-- Team-level scans ("all meetings of ES2002 in order") drive the brief.
CREATE INDEX IF NOT EXISTS idx_meetings_team ON meetings (team, seq);

-- ----------------------------------------------------------------------
-- Stage 2 additions: provenance, task catalog, speaker evidence
-- ----------------------------------------------------------------------
--
-- sources
--   Every file we read, with the FULL text kept. Why store the text when the
--   file is still on disk? Because the database must be able to answer "what
--   licence covers this quote" without depending on a folder existing, and
--   because keeping the raw text makes provenance auditable after the dataset
--   is handed on. sha256 is over the original bytes.
--
-- meeting_sources
--   The many-to-many link between a meeting and the files that describe it.
--   The corpus ships ONE credits file, so the true shape today is 138 rows all
--   pointing at 'credits' (relation='credits'). We still model it as a link
--   table because that is what the data means: credits APPLY to meetings. If a
--   per-meeting credits export ever arrives, it is new rows, not a schema change.
--
-- questions
--   The graded task catalog. Kept apart from turns on purpose: a question is
--   the thing being asked, never evidence for the answer. Storing it here lets
--   Stage 6 iterate the catalog and validate coverage against real teams.
--
-- speaker_claims
--   Candidate name/role facts, each pinned to the turn that says them. See
--   speakers.py: these are leads with citations, never ground truth.

CREATE TABLE IF NOT EXISTS sources (
    source_id   TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    path        TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    encoding    TEXT NOT NULL,
    n_bytes     INTEGER NOT NULL,
    text        TEXT NOT NULL,
    CHECK (length(text) > 0)
);

CREATE TABLE IF NOT EXISTS meeting_sources (
    meeting_id  TEXT NOT NULL REFERENCES meetings (meeting_id) ON DELETE CASCADE,
    source_id   TEXT NOT NULL REFERENCES sources (source_id) ON DELETE CASCADE,
    relation    TEXT NOT NULL,
    PRIMARY KEY (meeting_id, source_id, relation)
);

CREATE TABLE IF NOT EXISTS questions (
    question_id TEXT PRIMARY KEY,
    team        TEXT NOT NULL,
    question    TEXT NOT NULL,
    ordinal     INTEGER NOT NULL,
    UNIQUE (ordinal)
);

CREATE TABLE IF NOT EXISTS speaker_claims (
    claim_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id  TEXT NOT NULL REFERENCES meetings (meeting_id) ON DELETE CASCADE,
    team        TEXT NOT NULL,
    turn_id     TEXT NOT NULL REFERENCES turns (turn_id) ON DELETE CASCADE,
    speaker     TEXT NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN ('name', 'role')),
    value       TEXT NOT NULL,
    start_time  TEXT NOT NULL,
    evidence    TEXT NOT NULL,
    method      TEXT NOT NULL,
    confidence  TEXT NOT NULL,
    UNIQUE (turn_id, kind, value)
);

-- Look up every claim a meeting makes, and every claim about one label.
CREATE INDEX IF NOT EXISTS idx_claims_meeting ON speaker_claims (meeting_id, speaker);

-- A team is not a table of its own: it is an attribute of its meetings. A
-- view expresses that without duplicating data that could then disagree.
CREATE VIEW IF NOT EXISTS teams AS
    SELECT team,
           COUNT(*)        AS n_meetings,
           MIN(meeting_id) AS first_meeting,
           MAX(meeting_id) AS last_meeting,
           SUM(n_turns)    AS n_turns,
           SUM(n_words)    AS n_words
    FROM meetings
    GROUP BY team;

-- ----------------------------------------------------------------------
-- Stage 3 addition: chunks
-- ----------------------------------------------------------------------
--
-- chunks
--   One row per retrievable unit. A chunk is a contiguous run of whole turns
--   of ONE meeting (see chunk/chunker.py for why turns and not characters).
--
--   Why denormalise team/seq/letter here when meetings already has them?
--   Because Stage 4 filters candidates by team and by meeting order before it
--   ever looks at text ("compare ES2002's meetings 1 and 3"), and at 10,000
--   meetings that filter runs on millions of chunk rows. Joining to meetings
--   for every one of them is the slow path. The values are written from the
--   same object, so they cannot disagree in practice; if they ever did, the
--   meetings table is the authority and verify() would notice.
--
--   first_turn_idx / core_first_turn_idx / last_turn_idx
--       The locator. Together they say exactly where in the transcript the
--       chunk came from and which words are repeated context (overlap) rather
--       than new content. See the "three-boundary model" in chunker.py.
--   text
--       Rendered turn text with [HH:MM:SS] Speaker X: prefixes. This is the
--       embedding input, NOT the citation source: quotes are verified against
--       turns.text, which is verbatim from the file. Both exist so a quote can
--       be checked against the raw utterance rather than against our rendering.
--   est_tokens
--       words * 1.3. An estimate, stored so the report and the cost model can
--       be read without recomputing; replaced by real token counts in Stage 4.

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id            TEXT PRIMARY KEY,
    meeting_id          TEXT NOT NULL REFERENCES meetings (meeting_id) ON DELETE CASCADE,
    team                TEXT NOT NULL,
    seq                 INTEGER NOT NULL,
    letter              TEXT NOT NULL,
    ordinal             INTEGER NOT NULL,
    first_turn_idx      INTEGER NOT NULL,
    core_first_turn_idx INTEGER NOT NULL,
    last_turn_idx       INTEGER NOT NULL,
    first_turn_id       TEXT NOT NULL REFERENCES turns (turn_id),
    last_turn_id        TEXT NOT NULL REFERENCES turns (turn_id),
    start_time          TEXT NOT NULL,
    end_time            TEXT NOT NULL,
    start_seconds       INTEGER NOT NULL,
    end_seconds         INTEGER NOT NULL,
    n_turns             INTEGER NOT NULL,
    n_words             INTEGER NOT NULL,
    est_tokens          INTEGER NOT NULL,
    speakers            TEXT NOT NULL,
    overlap_words       INTEGER NOT NULL,
    is_oversize         INTEGER NOT NULL DEFAULT 0,
    text                TEXT NOT NULL,
    UNIQUE (meeting_id, ordinal),
    CHECK (first_turn_idx >= 0),
    CHECK (first_turn_idx <= core_first_turn_idx),
    CHECK (core_first_turn_idx <= last_turn_idx),
    CHECK (n_turns > 0),
    CHECK (n_words > 0),
    CHECK (overlap_words >= 0),
    CHECK (is_oversize IN (0, 1)),
    CHECK (length(text) > 0)
);

-- Reading a meeting's chunks in order is what retrieval does first.
CREATE INDEX IF NOT EXISTS idx_chunks_meeting ON chunks (meeting_id, ordinal);

-- Cross-meeting comparison ("how did ES2002's plan change between 1 and 3?").
CREATE INDEX IF NOT EXISTS idx_chunks_team ON chunks (team, seq, ordinal);
"""


# --------------------------------------------------------------------------
# Connection handling
# --------------------------------------------------------------------------


def open_database(db_path: Path) -> sqlite3.Connection:
    """Open (or create) the database and make sure the schema exists.

    Three settings worth understanding:

    row_factory = sqlite3.Row
        Rows behave like dicts as well as tuples, so callers can write
        row["text"] instead of row[6]. It makes queries readable and immune to
        column reordering.

    PRAGMA foreign_keys = ON
        SQLite enforces foreign keys only when this is switched on - per
        connection, and OFF by default. Forgetting it is the classic way to end
        up with orphaned rows.

    PRAGMA journal_mode = WAL
        Write-ahead logging: readers don't block the writer. Irrelevant for a
        single ingest run, valuable in Stage 4 when the API reads while a
        batch job writes.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    create_schema(connection)
    return connection


def create_schema(connection: sqlite3.Connection) -> None:
    """Create tables/indexes if missing, and stamp the schema version.

    executescript() runs several statements in one call. Note it issues a
    COMMIT before running, which is why we call it before any transaction.
    """
    connection.executescript(SCHEMA_SQL)
    stored_version = connection.execute("PRAGMA user_version").fetchone()[0]
    if stored_version not in (0, SCHEMA_VERSION):
        raise RuntimeError(
            f"Database schema is version {stored_version}, code expects "
            f"{SCHEMA_VERSION}. Delete {Path('data/catalyst.db')} and re-run ingestion."
        )
    if stored_version == 0:
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        connection.commit()


# --------------------------------------------------------------------------
# Writes
# --------------------------------------------------------------------------


def replace_all(
    connection: sqlite3.Connection,
    meetings: list[Meeting],
    credits=None,
    catalog=None,
    claims=(),
) -> None:
    """Wipe and reload the corpus in a single transaction.

    WHY A FULL REBUILD INSTEAD OF INCREMENTAL UPDATES
    -------------------------------------------------
    At 138 meetings this takes well under a second, and it makes the database a
    pure function of the transcripts: same input files, same database, every
    time. Incremental "update the rows that changed" logic is where drift bugs
    live - and drift in an evidence store means a quote that no longer exists.

    Scale note, because the spec asks about 10,000 meetings: at that size a
    full rebuild is minutes of work, still acceptable as a nightly job. The
    upgrade path is already prepared: source_sha lets Stage 3 skip transcripts
    whose fingerprint is unchanged, turning this into a no-op for the 99% of
    files that didn't change.

    All inserts happen inside one explicit transaction. If the parser hits a
    broken file halfway through, we roll back and keep the previous good
    database rather than leaving it half-populated.
    """
    try:
        # Children first, then parents: foreign keys are enforced, so deleting
        # a meeting before its turns/claims/links would be rejected.
        connection.execute("DELETE FROM chunks")
        connection.execute("DELETE FROM speaker_claims")
        connection.execute("DELETE FROM meeting_sources")
        connection.execute("DELETE FROM turns")
        connection.execute("DELETE FROM meetings")
        connection.execute("DELETE FROM questions")
        connection.execute("DELETE FROM sources")

        for meeting in meetings:
            insert_meeting(connection, meeting)

        # --- provenance: credits and the task catalog -------------------
        if credits is not None:
            insert_source(connection, credits.source)
            # One row per meeting: the credits file applies to every meeting.
            connection.executemany(
                "INSERT INTO meeting_sources (meeting_id, source_id, relation) "
                "VALUES (?, ?, 'credits')",
                [(meeting.meeting_id, credits.source.source_id) for meeting in meetings],
            )

        if catalog is not None:
            insert_source(connection, catalog.source)
            insert_questions(connection, catalog)

        if claims:
            insert_speaker_claims(connection, claims)

        connection.commit()
    except Exception:
        connection.rollback()
        raise


def insert_meeting(connection: sqlite3.Connection, meeting: Meeting) -> None:
    """Insert one meeting and all of its turns."""
    connection.execute(
        """
        INSERT INTO meetings
            (meeting_id, team, letter, seq, source, path, source_sha, n_turns, n_words)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            meeting.meeting_id,
            meeting.team,
            meeting.letter,
            meeting.seq,
            meeting.source,
            meeting.path,
            meeting.source_sha,
            meeting.n_turns,
            meeting.n_words,
        ),
    )

    # executemany() sends many rows in one call - far faster than a loop of
    # execute() and still inside the caller's transaction.
    connection.executemany(
        """
        INSERT INTO turns
            (turn_id, meeting_id, idx, start_time, start_seconds, speaker, text)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                turn.turn_id,
                turn.meeting_id,
                turn.idx,
                turn.start_time,
                turn.start_seconds,
                turn.speaker,
                turn.text,
            )
            for turn in meeting.turns
        ],
    )


# --------------------------------------------------------------------------
# Writes for the Stage 2 tables
# --------------------------------------------------------------------------


def insert_source(connection: sqlite3.Connection, source) -> None:
    """Store one read file, text included.

    INSERT OR REPLACE rather than plain INSERT: the same source_id is written
    on every run, and a rebuild should overwrite, not collide.
    """
    connection.execute(
        """
        INSERT OR REPLACE INTO sources
            (source_id, kind, path, sha256, encoding, n_bytes, text)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            source.source_id,
            source.kind,
            source.path,
            source.sha256,
            source.encoding,
            source.n_bytes,
            source.text,
        ),
    )


def insert_questions(connection: sqlite3.Connection, catalog) -> None:
    """Store the task catalog. ordinal keeps the file's own ordering."""
    connection.executemany(
        """
        INSERT INTO questions (question_id, team, question, ordinal)
        VALUES (?, ?, ?, ?)
        """,
        [
            (question.question_id, question.team, question.question, position)
            for position, question in enumerate(catalog.questions, start=1)
        ],
    )


def replace_chunks(connection: sqlite3.Connection, chunks) -> None:
    """Wipe and reload the chunk table in one transaction.

    Chunks are *derived* from turns, so the correct update is to rebuild them:
    changing target_words changes every boundary in the corpus, and patching
    that incrementally is how you end up with two chunkings interleaved. Turns
    are left alone - they are the evidence and only ingestion may touch them.
    """
    try:
        connection.execute("DELETE FROM chunks")
        insert_chunks(connection, chunks)
        connection.commit()
    except Exception:
        connection.rollback()
        raise


def insert_chunks(connection: sqlite3.Connection, chunks) -> None:
    """Insert chunk rows. Uses executemany: ~6,000 rows in one statement."""
    connection.executemany(
        """
        INSERT INTO chunks
            (chunk_id, meeting_id, team, seq, letter, ordinal,
             first_turn_idx, core_first_turn_idx, last_turn_idx,
             first_turn_id, last_turn_id,
             start_time, end_time, start_seconds, end_seconds,
             n_turns, n_words, est_tokens, speakers,
             overlap_words, is_oversize, text)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                chunk.chunk_id,
                chunk.meeting_id,
                chunk.team,
                chunk.seq,
                chunk.letter,
                chunk.ordinal,
                chunk.first_turn_idx,
                chunk.core_first_turn_idx,
                chunk.last_turn_idx,
                chunk.first_turn_id,
                chunk.last_turn_id,
                chunk.start_time,
                chunk.end_time,
                chunk.start_seconds,
                chunk.end_seconds,
                chunk.n_turns,
                chunk.n_words,
                chunk.est_tokens,
                chunk.speakers,
                chunk.overlap_words,
                chunk.is_oversize,
                chunk.text,
            )
            for chunk in chunks
        ],
    )


def insert_speaker_claims(connection: sqlite3.Connection, claims) -> None:
    """Store candidate name/role evidence, one row per claim.

    claim_id is auto-increment here, unlike turn_id: a claim has no natural
    stable identity (the same sentence can yield two kinds of claim), and
    nothing will ever cite a claim by id - it is cited by turn_id.
    """
    connection.executemany(
        """
        INSERT OR IGNORE INTO speaker_claims
            (meeting_id, team, turn_id, speaker, kind, value,
             start_time, evidence, method, confidence)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                claim.meeting_id,
                claim.team,
                claim.turn_id,
                claim.speaker,
                claim.kind,
                claim.value,
                claim.start_time,
                claim.evidence,
                claim.method,
                claim.confidence,
            )
            for claim in claims
        ],
    )
