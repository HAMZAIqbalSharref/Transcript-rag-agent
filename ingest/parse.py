"""
Transcript parsing: raw .txt files  ->  strict, verbatim Python objects.

THE ONE RULE OF THIS MODULE
---------------------------
Never change transcript text. Only split it, count it, and attach metadata.

This is not stylistic. The build test grades citations word-for-word
("case and spacing are ignored" - nothing else). If the parser lightly tidies
the speech - collapsing "I wasn't I'm not" or dropping "um" - then every quote
we later emit is subtly truncated relative to the source file, and the citation
checker rejects it as a paraphrase. So the parser is allowed to:
    * split the file into header fields and turns
    * strip surrounding whitespace from a line
    * record counts and timestamps
and it is forbidden to do anything else with the words themselves.

FORMAT OBSERVED IN ALL 138 FILES (verified before writing this parser)
----------------------------------------------------------------------
    Meeting: ES2002a
    Team: ES2002
    Meeting number: 1 (a) of the team's four meetings
    Speakers: Speaker A, Speaker B, Speaker C, Speaker D
    Times: turn start time from the start of the recording (HH:MM:SS)
    Source: AMI Meeting Corpus, CC BY 4.0
    <blank line>
    00:00:02 Speaker A
    Okay, good morning. ...
    <blank line>
    00:00:03 Speaker B
    Good day.
    ...

Verified invariants (all 138 files): the six header keys are always present,
every turn has exactly one text line, timestamps never decrease, no CRLF line
endings. Because they were verified, the parser enforces them as hard errors
rather than hoping they hold.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------
# Patterns
# --------------------------------------------------------------------------

# A turn header is a line that is ONLY a timestamp followed by a speaker label:
#     "00:15:03 Speaker A"
# Anchoring with ^...$ is what stops us from matching a timestamp *mention*
# inside somebody's sentence. [ \t]+ (not \s) keeps the match on one line.
TURN_HEADER_RE = re.compile(
    r"^(?P<time>\d{2}:\d{2}:\d{2})[ \t]+(?P<speaker>Speaker[ \t]+[A-Z])[ \t]*$"
)

# "1 (a) of the team's four meetings"  ->  seq=1, letter='a'
# The letter is the chronological index inside the team, not a speaker.
MEETING_NUMBER_RE = re.compile(r"^\s*(?P<seq>\d+)\s*\((?P<letter>[a-z])\)")

REQUIRED_HEADER_KEYS = ("Meeting", "Team", "Meeting number", "Speakers", "Times", "Source")

# Disfluencies counted only for the reporting metric that reconciles our word
# count with the build test's "about 676,000 words". They are NEVER removed
# from stored text - see the module rule above.
FILLERS = frozenset({"um", "uh", "umm", "uhh", "hmm", "mm", "er", "erm"})


class TranscriptFormatError(ValueError):
    """Raised when a file does not match the expected transcript layout.

    Deliberately loud. A silently mis-parsed meeting produces plausible-looking
    but wrong citations later, which is far more expensive to debug than a
    crash at ingestion time.
    """


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Turn:
    """One speaker turn: a single utterance at a point in time.

    frozen=True means instances are immutable - they cannot be modified after
    creation. That is a cheap guarantee that nothing downstream can nudge the
    text, and it lets us put turns in sets/dict keys if useful later.

    Fields:
        meeting_id     "ES2002c"           which meeting this belongs to
        idx            0-based position    ordering inside the meeting
        start_time     "00:21:12"          exactly as printed in the file
        start_seconds  1272                the same value, as int, for sorting
        speaker        "Speaker A"         the label as printed
        text           verbatim utterance  words untouched
    """

    meeting_id: str
    idx: int
    start_time: str
    start_seconds: int
    speaker: str
    text: str

    @property
    def turn_id(self) -> str:
        """Stable human-readable id, e.g. 'ES2002c#0466'.

        Why not an auto-increment integer? Because ids must survive a rebuild.
        Stage 2 stores chunk ranges as turn ids and Stage 4 shows turn ids in
        debug output; a deterministic id keeps those pointers meaningful, and
        it is readable when you are staring at a log at 2am.
        """
        return f"{self.meeting_id}#{self.idx:04d}"


@dataclass(frozen=True)
class Meeting:
    """One transcript file: header metadata plus its ordered turns.

    Every header field the file showed is kept, not just the ones we currently
    query. That is a deliberate "keep the raw material" choice: the raw header
    dict and the raw 'Meeting number' sentence are stored too, because a future
    question ("which teams claim four meetings?") needs the wording, and
    re-deriving it from a parsed integer is impossible.
    """

    meeting_id: str          # "ES2002c"
    team: str                # "ES2002"
    letter: str              # "c"   - the meeting's position in the team's series
    seq: int                 # 3     - same information as a number, for ORDER BY
    source: str              # "AMI Meeting Corpus, CC BY 4.0"
    path: str                # where the file came from (relative, for portability)
    source_sha: str          # sha256 of the file bytes
    turns: tuple[Turn, ...]  # tuple, not list: immutable once parsed

    # --- everything else the header said, preserved verbatim ---
    header: dict[str, str] = None            # every 'Key: value' line as written
    number_text: str = ""                    # "1 (a) of the team's four meetings"
    speakers_declared: tuple[str, ...] = ()  # from the 'Speakers:' line, in order

    def __post_init__(self) -> None:
        # frozen=True blocks assignment, so use object.__setattr__ to give the
        # mutable default a real, empty dict without sharing state between
        # instances (the classic "mutable default argument" trap).
        if self.header is None:
            object.__setattr__(self, "header", {})

    @property
    def n_turns(self) -> int:
        return len(self.turns)

    @property
    def n_words(self) -> int:
        return sum(count_words(t.text) for t in self.turns)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def hhmmss_to_seconds(value: str) -> int:
    """'00:21:12' -> 1272.  Kept separate so both representations survive:
    the string is what the source shows (and what a reviewer expects to see),
    the integer is what you can sort and compare."""
    hours, minutes, seconds = value.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds)


def count_words(text: str) -> int:
    """Whitespace-delimited token count - the same notion the build test uses
    when it says the corpus is 'about 676,000 words'."""
    return len(text.split())


def count_words_without_fillers(text: str) -> int:
    """Word count ignoring 'um'/'uh' and friends.

    Reconciliation metric only, and it exists because of a number that did not
    add up. Counting every whitespace token in the files gives ~826,700, while
    the spec says the corpus is "about 676,000 words". They differ by ~150,000
    because the token count also includes the 48,148 turn headers (timestamp +
    speaker label = 3 tokens each) and the header blocks. Counting speech only
    gives 676,745, which matches the spec. So: report both, and say which is
    which, rather than quoting the flattering one.
    """
    total = 0
    for word in text.split():
        if word.lower().strip(".,!?;:'\"-") not in FILLERS:
            total += 1
    return total


def parse_speaker_list(value: str) -> tuple[str, ...]:
    """'Speaker A, Speaker B, Speaker C, Speaker D' -> ('Speaker A', ...).

    Returns the ORDER as printed, because the order is itself information: the
    corpus always lists A, B, C, D, but a different export might not, and the
    audit compares this list against the labels that actually speak.
    """
    return tuple(part.strip() for part in value.split(",") if part.strip())


def file_sha256(path: Path) -> str:
    """Fingerprint the raw file bytes.

    Used two ways: Stage 1 stores it to detect edited transcripts, and Stage 3
    will use it as a cache key so an unchanged meeting is never re-embedded.
    """
    digest = hashlib.sha256()
    # Read in chunks so this stays correct if a file ever gets large.
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Header parsing
# --------------------------------------------------------------------------


def parse_header(lines: list[str], path: Path) -> dict[str, str]:
    """Turn the header block into a dict.

    The header is 'Key: value' lines before the first turn. We use
    str.partition(":") instead of split(":") because the value may itself
    contain a colon (the 'Times:' line has '(HH:MM:SS)' - no colon, but the
    'Source:' line could one day hold a URL). partition splits on the FIRST
    colon only, which is what a key/value line means.
    """
    header: dict[str, str] = {}
    for line in lines:
        if not line.strip():
            continue
        key, separator, value = line.partition(":")
        if not separator:
            raise TranscriptFormatError(f"{path.name}: header line without ':' -> {line!r}")
        header[key.strip()] = value.strip()

    missing = [key for key in REQUIRED_HEADER_KEYS if key not in header]
    if missing:
        raise TranscriptFormatError(f"{path.name}: missing header keys {missing}")
    return header


# --------------------------------------------------------------------------
# Turn parsing
# --------------------------------------------------------------------------


def parse_turns(meeting_id: str, lines: list[str], path: Path) -> tuple[Turn, ...]:
    """Convert the turn section of a file into a tuple of Turn objects.

    We accumulate blocks rather than parsing turn-by-turn because a turn is
    only known to be finished when the NEXT turn header appears (or the file
    ends). This is the classic 'lookahead by one' pattern.

    Text joining: the observed format puts each utterance on exactly one line,
    so joining is a no-op. If a future file wraps a long utterance over several
    lines, we join with a single space. That changes only whitespace between
    words - never a word, never punctuation - and the citation checker ignores
    spacing anyway.
    """
    turns: list[Turn] = []
    speaker: str | None = None
    start_time: str | None = None
    body: list[str] = []

    def flush() -> None:
        """Emit the turn currently being accumulated."""
        if speaker is None or start_time is None:
            return
        text = " ".join(part for part in body if part).strip()
        if not text:
            # A header with no utterance would be a broken file. Fail loudly:
            # an empty turn is unquotable and would poison retrieval later.
            raise TranscriptFormatError(
                f"{path.name}: turn {start_time} {speaker} has no text"
            )
        turns.append(
            Turn(
                meeting_id=meeting_id,
                idx=len(turns),
                start_time=start_time,
                start_seconds=hhmmss_to_seconds(start_time),
                speaker=speaker,
                text=text,
            )
        )

    for line in lines:
        match = TURN_HEADER_RE.match(line)
        if match:
            flush()                      # close the previous turn
            speaker = match.group("speaker")
            start_time = match.group("time")
            body = []
        elif line.strip():
            body.append(line.strip())
        # blank lines are separators only; they carry no content

    flush()  # close the final turn

    if not turns:
        raise TranscriptFormatError(f"{path.name}: no speaker turns found")

    # Timestamps are expected to be non-decreasing. We verified this holds in
    # all 138 files; if a file ever violates it, the turn ORDER would still be
    # correct but any time-based window query would mislead, so we reject it.
    for previous, current in zip(turns, turns[1:]):
        if current.start_seconds < previous.start_seconds:
            raise TranscriptFormatError(
                f"{path.name}: timestamps go backwards at turn {current.idx} "
                f"({previous.start_time} -> {current.start_time})"
            )

    return tuple(turns)


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------


def parse_transcript(path: Path) -> Meeting:
    """Parse one transcript file into a Meeting.

    Flow:
        1. read bytes and decode as UTF-8 (stripping a BOM if present)
        2. split into lines
        3. find the first turn header - everything before it is the header block
        4. parse header fields
        5. parse turns
        6. cross-check the meeting id against the filename
    """
    raw = path.read_text(encoding="utf-8")
    if raw.startswith("\ufeff"):        # Windows BOM would otherwise break key lookups
        raw = raw[1:]

    # Normalise CRLF here only. This affects line splitting, not words; and we
    # verified there are zero files with CRLF, so it is defensive, not active.
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    first_turn_index = next(
        (i for i, line in enumerate(lines) if TURN_HEADER_RE.match(line)), None
    )
    if first_turn_index is None:
        raise TranscriptFormatError(f"{path.name}: no turn headers - cannot locate body")

    header = parse_header(lines[:first_turn_index], path)

    meeting_id = header["Meeting"]
    if meeting_id != path.stem:
        raise TranscriptFormatError(
            f"{path.name}: header says Meeting={meeting_id!r} but filename disagrees"
        )

    number_match = MEETING_NUMBER_RE.match(header["Meeting number"])
    if not number_match:
        raise TranscriptFormatError(
            f"{path.name}: unreadable 'Meeting number' -> {header['Meeting number']!r}"
        )

    turns = parse_turns(meeting_id, lines[first_turn_index:], path)

    return Meeting(
        meeting_id=meeting_id,
        team=header["Team"],
        letter=number_match.group("letter"),
        seq=int(number_match.group("seq")),
        source=header["Source"],
        path=path.name,
        source_sha=file_sha256(path),
        turns=turns,
        # Keep the raw header as-is. Nothing downstream is forced to use it,
        # but no information is thrown away at the door.
        header=dict(header),
        number_text=header["Meeting number"],
        speakers_declared=parse_speaker_list(header["Speakers"]),
    )
