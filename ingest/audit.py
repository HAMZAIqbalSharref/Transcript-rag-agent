"""
Corpus audit: measure the format of every transcript BEFORE trusting it.

WHY AN AUDIT AND NOT JUST A PARSER
----------------------------------
The instruction was explicit: do not assume every transcript follows the same
format. There are two ways to honour that:

  (a) write a defensive parser that guesses at anything unfamiliar, or
  (b) measure the format, state the facts, and make every assumption a check.

This module is (b). It reads each file at the *line* level and records what it
found, without building Meeting objects. parse.py then enforces the invariants
and refuses to guess. The audit is what turns "we assume one line per turn"
into "we verified one line per turn in 138 of 138 files, and here is the proof".

Every check below reports two things: the measurement, and a severity.
  ERROR    the file cannot be ingested as-is
  WARNING  ingestable, but a human should know
  INFO     a real property of the corpus worth recording
"""

from __future__ import annotations

import collections
import re
from dataclasses import dataclass, field
from pathlib import Path

from ingest.parse import (
    MEETING_NUMBER_RE,
    REQUIRED_HEADER_KEYS,
    TURN_HEADER_RE,
    hhmmss_to_seconds,
    parse_speaker_list,
)

# Any 'Key: value' line, with the key restricted to a plausible metadata key so
# that a transcript utterance like "Okay: sure" inside the body is not mistaken
# for a header. Headers only ever appear before the first turn, but being
# specific costs nothing and documents intent.
HEADER_LINE_RE = re.compile(r"^(?P<key>[A-Z][A-Za-z ]{0,30}):(?P<value>.*)$")

# The canonical header order observed in the corpus.
CANONICAL_HEADER_ORDER = ("Meeting", "Team", "Meeting number", "Speakers", "Times", "Source")

# Something that starts like a turn header but is not one - usually a wrapped
# line or a corrupt timestamp. Worth flagging, never worth crashing on.
NEAR_TURN_RE = re.compile(r"^\d{1,2}[:.]\d{1,2}")


@dataclass(frozen=True)
class FileFacts:
    """What one file actually looked like, measured line by line."""

    meeting_id: str
    path: str
    n_turns: int
    header_keys: tuple[str, ...]
    declared_speakers: tuple[str, ...]
    actual_speakers: tuple[str, ...]
    body_lines_per_turn: dict[int, int]   # {1: 471} means "471 turns had 1 line"
    duplicate_timestamps: int             # timestamps appearing more than once
    timestamps_monotonic: bool
    has_crlf: bool
    has_bom: bool
    non_ascii_chars: int
    near_turn_lines: int                  # lines that look like a broken header
    claims_four_meetings: bool


@dataclass(frozen=True)
class Finding:
    """One audit result. severity is 'ERROR', 'WARNING' or 'INFO'."""

    severity: str
    subject: str   # file or team this is about
    message: str


@dataclass(frozen=True)
class CorpusAudit:
    """Aggregate audit of a whole directory of transcripts."""

    files: tuple[FileFacts, ...]
    findings: tuple[Finding, ...] = ()
    extra: dict = field(default_factory=dict, repr=False)

    def by_severity(self, severity: str) -> list[Finding]:
        return [finding for finding in self.findings if finding.severity == severity]

    def count(self, severity: str) -> int:
        return len(self.by_severity(severity))


def _inspect_file(path: Path) -> FileFacts:
    """Measure one transcript file. Never raises on odd content - records it."""
    raw_bytes = path.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    has_crlf = b"\r\n" in raw_bytes

    # Decode here with utf-8-sig so a BOM would be consumed; the audit reports
    # the BOM separately rather than letting it corrupt the first key.
    text = raw_bytes.decode("utf-8-sig")
    non_ascii = sum(1 for character in text if ord(character) > 127)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    header: dict[str, str] = {}
    header_keys: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        match = HEADER_LINE_RE.match(line)
        if not match:
            break
        header_keys.append(match.group("key"))
        header[match.group("key")] = match.group("value").strip()
        index += 1

    # Body pass: group each turn header with the non-blank lines that follow it.
    actual_speakers: list[str] = []
    times: list[str] = []
    body_counts: collections.Counter[int] = collections.Counter()
    near_turn_lines = 0
    pending = 0

    for line in lines[index:]:
        turn = TURN_HEADER_RE.match(line)
        if turn:
            if times:
                body_counts[pending] += 1     # close the previous turn
            times.append(turn.group("time"))
            actual_speakers.append(turn.group("speaker"))
            pending = 0
        elif line.strip():
            if NEAR_TURN_RE.match(line):
                near_turn_lines += 1
            pending += 1
    if times:
        body_counts[pending] += 1

    seconds = [hhmmss_to_seconds(value) for value in times]
    monotonic = all(a <= b for a, b in zip(seconds, seconds[1:]))

    number_text = header.get("Meeting number", "")
    return FileFacts(
        meeting_id=header.get("Meeting", path.stem),
        path=path.name,
        n_turns=len(times),
        header_keys=tuple(header_keys),
        declared_speakers=parse_speaker_list(header.get("Speakers", "")),
        # Sorted, not in first-appearance order: who happened to speak first is
        # not information, and keeping that order made this summary report 23
        # "distinct speaker sets" that were really one set in 23 permutations.
        actual_speakers=tuple(sorted(set(actual_speakers))),
        body_lines_per_turn=dict(sorted(body_counts.items())),
        duplicate_timestamps=len(times) - len(set(times)),
        timestamps_monotonic=monotonic,
        has_crlf=has_crlf,
        has_bom=has_bom,
        non_ascii_chars=non_ascii,
        near_turn_lines=near_turn_lines,
        claims_four_meetings="four" in number_text.lower(),
    )


def audit_corpus(transcripts_dir: Path) -> CorpusAudit:
    """Audit every .txt transcript in a directory and aggregate the findings."""
    if not transcripts_dir.is_dir():
        raise FileNotFoundError(f"transcript directory not found: {transcripts_dir}")

    paths = sorted(transcripts_dir.glob("*.txt"))
    if not paths:
        raise FileNotFoundError(f"no .txt transcripts in {transcripts_dir}")

    facts = tuple(_inspect_file(path) for path in paths)
    findings: list[Finding] = []

    for fact in facts:
        # --- header shape ------------------------------------------------
        missing = [key for key in REQUIRED_HEADER_KEYS if key not in fact.header_keys]
        if missing:
            findings.append(Finding("ERROR", fact.path, f"missing header keys {missing}"))

        extra = [key for key in fact.header_keys if key not in REQUIRED_HEADER_KEYS]
        if extra:
            findings.append(Finding("WARNING", fact.path, f"unexpected header keys {extra}"))

        if not missing and tuple(fact.header_keys) != CANONICAL_HEADER_ORDER:
            findings.append(
                Finding("INFO", fact.path, f"header order differs: {fact.header_keys}")
            )

        if fact.has_bom:
            findings.append(Finding("WARNING", fact.path, "file starts with a UTF-8 BOM"))
        if fact.has_crlf:
            findings.append(Finding("WARNING", fact.path, "CRLF line endings"))

        # --- identity cross-checks ---------------------------------------
        if fact.meeting_id != Path(fact.path).stem:
            findings.append(
                Finding("ERROR", fact.path,
                        f"header Meeting={fact.meeting_id!r} != filename")
            )

        # --- speaker claims vs reality -----------------------------------
        missing_speakers = [s for s in fact.actual_speakers if s not in fact.declared_speakers]
        if missing_speakers:
            findings.append(
                Finding("ERROR", fact.path,
                        f"speakers who talk but are not declared: {missing_speakers}")
            )
        silent = [s for s in fact.declared_speakers if s not in fact.actual_speakers]
        if silent:
            findings.append(
                Finding("INFO", fact.path, f"declared but silent speakers: {silent}")
            )

        # --- body shape ---------------------------------------------------
        if set(fact.body_lines_per_turn) != {1}:
            findings.append(
                Finding("WARNING", fact.path,
                        f"turn body line counts vary: {fact.body_lines_per_turn}")
            )

        # --- time ----------------------------------------------------------
        if not fact.timestamps_monotonic:
            findings.append(Finding("ERROR", fact.path, "timestamps go backwards"))

        if fact.near_turn_lines:
            findings.append(
                Finding("WARNING", fact.path,
                        f"{fact.near_turn_lines} body line(s) start like a timestamp")
            )

    # Duplicate start times are a real property, not a defect: two people can
    # start speaking in the same second. Record the aggregate so nobody later
    # "fixes" ordering by sorting on the clock.
    files_with_duplicate_times = sum(1 for f in facts if f.duplicate_timestamps)
    findings.append(
        Finding(
            "INFO",
            "corpus",
            f"{files_with_duplicate_times}/{len(facts)} files contain repeated start "
            f"times; turn order therefore comes from file position (idx), not the clock",
        )
    )

    # --- cross-file: the 'four meetings' claim ---------------------------
    # Every header says "of the team's four meetings". Two teams have three
    # files. So the sentence is a template, not a fact, and the audit says so
    # rather than letting a later stage trust it.
    per_team: dict[str, list[str]] = collections.defaultdict(list)
    for fact in facts:
        team = Path(fact.path).stem[:-1]
        per_team[team].append(Path(fact.path).stem)

    for team, meeting_ids in sorted(per_team.items()):
        claiming = [f for f in facts if f.claims_four_meetings
                    and Path(f.path).stem[:-1] == team]
        if len(meeting_ids) != 4 and claiming:
            findings.append(
                Finding(
                    "WARNING",
                    team,
                    f"header claims four meetings but {len(meeting_ids)} files exist "
                    f"({', '.join(sorted(meeting_ids))})",
                )
            )

    # --- cross-file: letter <-> seq consistency --------------------------
    for team, meeting_ids in sorted(per_team.items()):
        for meeting_id in meeting_ids:
            letter = meeting_id[-1]
            fact = next(f for f in facts if f.path == f"{meeting_id}.txt")
            # meeting_id is filename-derived here; the seq lives in the header
            # sentence, so re-read it cheaply from the file's first lines.
            first_lines = (transcripts_dir / fact.path).read_text(
                encoding="utf-8-sig"
            ).split("\n", 6)[:6]
            number_line = next(
                (l for l in first_lines if l.lower().startswith("meeting number:")), ""
            )
            match = MEETING_NUMBER_RE.match(number_line.partition(":")[2])
            if match and (match.group("letter") != letter
                          or int(match.group("seq")) != ord(letter) - ord("a") + 1):
                findings.append(
                    Finding(
                        "ERROR",
                        meeting_id,
                        f"'Meeting number' says {match.group('seq')} "
                        f"({match.group('letter')}) but the filename says {letter}",
                    )
                )

    extra = {
        "files": len(facts),
        "turns": sum(f.n_turns for f in facts),
        "teams": len(per_team),
        "files_with_duplicate_times": files_with_duplicate_times,
        "header_orders": sorted({f.header_keys for f in facts}),
        "speaker_sets": sorted({f.actual_speakers for f in facts}),
        "body_line_shapes": sorted({tuple(f.body_lines_per_turn) for f in facts}),
        "non_ascii_total": sum(f.non_ascii_chars for f in facts),
        "crlf_files": sum(1 for f in facts if f.has_crlf),
        "bom_files": sum(1 for f in facts if f.has_bom),
    }

    return CorpusAudit(files=facts, findings=tuple(findings), extra=extra)
