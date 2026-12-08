"""
Readers for every file format that is actually in the dataset folder.

WHY THIS MODULE EXISTS SEPARATELY FROM parse.py
-----------------------------------------------
parse.py answers one question: "how is a *transcript* laid out?" This module
answers a different one: "what kinds of files did we get, and how does Python
read each kind?"

Splitting them means adding a format later (say a per-meeting JSON export) is a
new function here, not a rewrite of the transcript parser. It also keeps the
verbatim rule of parse.py uncluttered: nothing in this file touches turn text.

THE THREE REAL FORMATS (verified on disk, not assumed)
-----------------------------------------------------
1. transcripts/*.txt     plain text, UTF-8, LF endings, one meeting per file.
2. CREDITS.txt           plain text, ~330 bytes, ONE corpus-level attribution.
3. questions.json        JSON (RFC 8259), with CRLF line endings in the file.

A note on the fourth file: the build-test .pdf is instructions for us humans,
not a meeting record. It is deliberately NOT ingested - putting grading prose
into a meeting-memory store would be a data-quality bug, not a feature.

HOW PYTHON READS EACH FORMAT
---------------------------
  * Text: open the file, decode bytes to str using an encoding, then split into
    lines. Getting the encoding wrong is the most common real failure (it is
    how you get "Ã©" where "é" belongs), so we try a short ladder of encodings
    and record which one won.
  * JSON: json.loads() parses the whole document into dicts/lists in one go.
    It is strict - a trailing comma or a stray comment is an error, and that
    strictness is a gift: malformed JSON fails immediately and loudly.
  * Nothing here uses a third-party library. .txt and .json are both stdlib.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from ingest.parse import file_sha256


class DatasetFormatError(ValueError):
    """Raised when a dataset artifact does not have the shape we expect."""


# Encodings tried in order. utf-8-sig first so a Windows BOM is consumed
# rather than leaving a stray \ufeff in the first key. cp1252 is the common
# Western Windows fallback; latin-1 cannot fail, which makes it a safe last
# resort that still records the fact it was needed.
ENCODING_LADDER = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


# --------------------------------------------------------------------------
# Generic text reading
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceFile:
    """A file we read, plus the facts needed to trust it later.

    source_id   stable handle, used as the primary key in the `sources` table
    kind        'credits' | 'questions' | 'transcript'
    text        the decoded content, kept in full - never a summary
    encoding    which ladder entry decoded it cleanly
    sha256      fingerprint of the BYTES (so encoding choice can't mask edits)
    """

    source_id: str
    kind: str
    path: str
    text: str
    encoding: str
    sha256: str
    n_bytes: int


def read_text_safely(path: Path, kind: str, source_id: str | None = None) -> SourceFile:
    """Read a text file, trying several encodings and recording which one worked.

    We read the raw bytes first, then decode. That order matters: the sha256 is
    taken over bytes, so it stays identical no matter which encoding we settle
    on - otherwise the same unchanged file could fingerprint differently on two
    machines with different default encodings.
    """
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()

    for encoding in ENCODING_LADDER:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        return SourceFile(
            source_id=source_id or kind,
            kind=kind,
            path=path.name,
            text=text,
            encoding=encoding,
            sha256=digest,
            n_bytes=len(data),
        )

    # Unreachable in practice (latin-1 decodes any byte sequence), but a reader
    # that can fail silently is worse than one that says why it stopped.
    raise DatasetFormatError(f"{path.name}: could not decode with any of {ENCODING_LADDER}")


# --------------------------------------------------------------------------
# CREDITS.txt
# --------------------------------------------------------------------------

# "Source: AMI Meeting Corpus (University of Edinburgh and partners), released
#  under the Creative Commons Attribution 4.0 International licence (CC BY 4.0)."
_LICENCE_RE = re.compile(r"\b(CC BY \d\.\d)\b")
_URL_RE = re.compile(r"https?://\S+")


@dataclass(frozen=True)
class Credits:
    """The corpus attribution, parsed but never paraphrased.

    IMPORTANT FINDING, not an assumption: this dataset has exactly ONE credits
    file and it is corpus-level. There are no per-meeting credits, no speaker
    name registry, and no role table. So "associate credits with the meeting"
    cannot mean a per-meeting join on distinct credit records - there is
    nothing to join on. What is true is: every one of the 138 meetings inherits
    this single attribution.

    We model that honestly with a `meeting_sources` link table (one row per
    meeting, relation='credits') rather than copying the same string into 138
    meeting rows. If a future export ships per-meeting credits, the link table
    already supports it and this code does not change shape.

    Fields:
        attribution   the full text, verbatim
        source_org    "AMI Meeting Corpus (University of Edinburgh and partners)"
        licence_code  "CC BY 4.0"
        licence_url   "" when the file names no URL - we do not invent one
        scope         'corpus' (observed). 'meeting' would mean per-meeting file.
    """

    source: SourceFile
    attribution: str
    source_org: str
    licence_code: str
    licence_url: str
    scope: str = "corpus"


def parse_credits(path: Path) -> Credits:
    """Parse CREDITS.txt into a Credits record.

    The file is a single prose paragraph, so this is a light parse: keep the
    text whole, pull out the organisation and the licence identifier if they
    are present, and leave the rest alone. Nothing here rewrites the sentence.
    """
    if not path.is_file():
        raise DatasetFormatError(f"credits file not found: {path}")

    source = read_text_safely(path, kind="credits", source_id="credits")
    text = source.text.strip()
    if not text:
        raise DatasetFormatError(f"{path.name}: credits file is empty")

    organisation = ""
    match = re.search(r"Source:\s*(.+?),\s*released", text, re.IGNORECASE)
    if match:
        organisation = match.group(1).strip()
    else:
        # Fall back to whatever follows "Source:" up to the first comma.
        match = re.search(r"Source:\s*([^,\.]+)", text, re.IGNORECASE)
        if match:
            organisation = match.group(1).strip()

    licence = _LICENCE_RE.search(text)
    url = _URL_RE.search(text)

    return Credits(
        source=source,
        attribution=text,
        source_org=organisation,
        licence_code=licence.group(1) if licence else "",
        # Deliberately blank when absent. The canonical AMI URL is known from
        # questions.json, but a credits record should report what THIS file
        # says, not what we happen to know elsewhere.
        licence_url=url.group(0).rstrip(".,)") if url else "",
        scope="corpus",
    )


# --------------------------------------------------------------------------
# questions.json
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Question:
    """One graded question from the task catalog.

    Kept separate from transcripts: a question is *task definition*, not
    meeting evidence. Mixing the two would let a question's own wording leak
    into retrieval results, which is exactly the shortcut the spec forbids
    ("your system has to find the right meetings and passages itself").
    """

    question_id: str     # "Q01"
    team: str            # "TS3006"
    question: str        # the prompt text, verbatim


@dataclass(frozen=True)
class BriefTask:
    """The extra deliverable: a pre-meeting brief for one named team."""

    team: str
    instruction: str


@dataclass(frozen=True)
class TaskCatalog:
    """questions.json parsed into objects, plus the raw document.

    The raw dict is retained (`raw`) so nothing is lost if a future version of
    the file adds keys we do not model yet.
    """

    source: SourceFile
    title: str
    corpus_description: str
    instructions: tuple[str, ...]
    submission_format: dict
    brief_task: BriefTask
    questions: tuple[Question, ...]
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def teams(self) -> tuple[str, ...]:
        """Question teams in first-appearance order (for validation)."""
        seen: dict[str, None] = {}
        for question in self.questions:
            seen.setdefault(question.team, None)
        return tuple(seen)


def parse_questions(path: Path) -> TaskCatalog:
    """Parse questions.json with explicit validation.

    json.loads is all-or-nothing: either the whole document is valid JSON or
    you get a JSONDecodeError naming the line and column. We then validate the
    *shape* ourselves, because valid JSON can still be the wrong JSON - a
    renamed key would otherwise surface much later as a KeyError in Stage 6.
    """
    if not path.is_file():
        raise DatasetFormatError(f"questions file not found: {path}")

    source = read_text_safely(path, kind="questions", source_id="questions")

    try:
        document = json.loads(source.text)
    except json.JSONDecodeError as error:
        # Re-raise with the filename attached: JSONDecodeError alone does not
        # say WHICH file failed.
        raise DatasetFormatError(
            f"{path.name}: invalid JSON at line {error.lineno}, column {error.colno}: {error.msg}"
        ) from error

    if not isinstance(document, dict):
        raise DatasetFormatError(f"{path.name}: top level must be a JSON object")

    for key in ("title", "questions", "brief_task"):
        if key not in document:
            raise DatasetFormatError(f"{path.name}: missing required key {key!r}")

    raw_questions = document["questions"]
    if not isinstance(raw_questions, list) or not raw_questions:
        raise DatasetFormatError(f"{path.name}: 'questions' must be a non-empty list")

    questions: list[Question] = []
    seen_ids: set[str] = set()
    for position, item in enumerate(raw_questions, start=1):
        if not isinstance(item, dict):
            raise DatasetFormatError(f"{path.name}: question #{position} is not an object")
        for key in ("question_id", "team", "question"):
            if not item.get(key):
                raise DatasetFormatError(
                    f"{path.name}: question #{position} is missing a non-empty {key!r}"
                )
        question_id = item["question_id"]
        if question_id in seen_ids:
            # Duplicate ids would silently overwrite an answer in Stage 6.
            raise DatasetFormatError(f"{path.name}: duplicate question_id {question_id!r}")
        seen_ids.add(question_id)
        questions.append(
            Question(
                question_id=question_id,
                team=item["team"],
                question=item["question"],
            )
        )

    brief = document["brief_task"]
    if not isinstance(brief, dict) or not brief.get("team") or not brief.get("instruction"):
        raise DatasetFormatError(
            f"{path.name}: 'brief_task' needs both 'team' and 'instruction'"
        )

    return TaskCatalog(
        source=source,
        title=document["title"],
        corpus_description=document.get("source", ""),
        instructions=tuple(document.get("instructions", ())),
        submission_format=document.get("submission_format", {}),
        brief_task=BriefTask(team=brief["team"], instruction=brief["instruction"]),
        questions=tuple(questions),
        raw=document,
    )
