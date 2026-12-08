"""
Speaker information: who is "Speaker A", and what is their role?

THE HARD TRUTH ABOUT THIS DATASET
---------------------------------
There is no speaker table. No names file, no roles file, no credits per person.
The transcripts label people only as "Speaker A" ... "Speaker D", and the ONE
place a human name or role exists is inside the spoken text:

    "Hi, I'm David and I'm supposed to be an industrial designer."   ES2002a
    "I'll be your Project Manager for today ... My name is Mark"     TS3012a

And the letter-to-role mapping is NOT stable across teams. In ES2002a,
Speaker B is the project manager; in TS3012a it is Speaker A. Any code that
hard-codes "A = project manager" would silently mislabel most of the corpus.

So this module does not produce facts. It produces CANDIDATE claims, each one
attached to the exact turn that supports it, so that:
  * a later stage can cite the sentence when it reports a role,
  * a human can check it in one click,
  * and nothing here can be mistaken for ground truth.

That distinction (evidence vs assumption) is the whole point of the module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ingest.parse import Meeting, Turn

# Self-introduction patterns. Kept deliberately narrow: a name claim should be
# something a human reading the line would immediately agree with. Wider
# patterns ("I'm going to", "I'm not sure") would flood the output with noise.
NAME_PATTERNS = (
    ("name_my_name_is", re.compile(r"\bmy name is (?P<name>[A-Z][a-z]{2,})\b")),
    ("name_i_am", re.compile(r"\bI am (?P<name>[A-Z][a-z]{2,})\b")),
    ("name_im", re.compile(r"\bI'm (?P<name>[A-Z][a-z]{2,})\b")),
)

# Role vocabulary. Longest phrases first so "user interface designer" is not
# truncated. Deliberately does NOT include a bare "user interface": that phrase
# is usually the topic of discussion ("let's go to the user interface then"),
# not a job title, and including it produced 171 junk claims in the first run.
ROLES = (
    "user interface designer",
    "industrial designer",
    "project manager",
    "marketing expert",
)

# The first-person constructions that make a role word a SELF-description.
# This gate is the important part. Without it, "You're our Marketing Expert"
# in Speaker A's turn was attributed to Speaker A - a wrong fact created by a
# loose pattern. Requiring an explicit "I ..." phrase before the role word
# makes that impossible.
FIRST_PERSON_ROLE = re.compile(
    r"\b(?:"
    r"I'm|I am|I'll be|I will be|"
    r"my role is|my job is|"
    r"I'm supposed to be|I am supposed to be"
    r")\s+(?:the|a|an|your)?\s*$",
    re.IGNORECASE,
)

# Short gap allowed between the first-person phrase and the role noun, so
# "I'll be your Project Manager for today" still matches.
MAX_ROLE_GAP_WORDS = 4

ROLE_RE = re.compile(
    r"\b(?P<role>" + "|".join(re.escape(role) for role in ROLES) + r")\b",
    re.IGNORECASE,
)

# A turn can open like a name badge: "Nick Broer, User Interface Designer."
# There is no first-person verb, so it is graded 'low' - but it is kept, because
# a name plus a role at the start of a turn is a strong self-introduction.
#
# NOTE the missing alternative: an earlier version also accepted a bare role at
# the start of a turn ("Project Manager, what do you think?"). Reviewing those
# rows showed they are mostly the chair READING OUT a list of roles, addressing
# other people - so they attributed roles to the wrong speaker. Requiring the
# name is what makes this rule safe; the role-only form was deleted, not
# downgraded, because a wrong claim with low confidence is still a wrong claim.
INTRO_HEADER_RE = re.compile(
    r"^\s*(?P<name>[A-Z][A-Za-z'-]{1,20})(?:\s+[A-Z][A-Za-z'-]{1,20})?\s*,\s*"
    r"(?:the\s+)?(?P<role>" + "|".join(re.escape(role) for role in ROLES) + r")\b"
)

# Words that look like a capitalised name after "I'm" but are not one.
# Capitalised words that follow "I'm" but are not names. This list exists
# because a first pass confidently "found" a speaker called "What" in
# "this thing isn't doing what I'm What I want". A small blocklist is a blunt
# tool, so claims are stored as evidence rather than as facts.
STOPWORDS = frozenset({
    "Sure", "Okay", "Here", "Just", "Not", "Going", "Sorry", "Glad", "Also",
    "Very", "Really", "Still", "Now", "The", "That", "This", "Doing",
    "Trying", "Gonna", "Happy", "Fine", "Good", "Right", "Kidding",
    "What", "Who", "How", "Where", "Why", "When", "Which", "Whether",
    "Hey", "Hi", "Hello", "Yeah", "Yep", "Nope", "Alright", "Well",
    "Then", "There", "They", "You", "It", "He", "She", "And", "But",
    "Or", "So", "If", "Because", "Actually", "Probably", "Maybe", "Afraid",
    "Looking", "Thinking", "Working", "Talking", "Saying", "Telling", "Seeing",
})


@dataclass(frozen=True)
class SpeakerClaim:
    """One piece of evidence about who a speaker is.

    kind      'name' or 'role'
    value     'David' | 'industrial designer'
    turn_id   the exact turn that says it - the citation anchor
    method    which pattern produced it ('name_my_name_is', 'role_project_manager')
    confidence 'high' for an explicit self-introduction, 'low' for a loose match

    A claim is a lead, not a conclusion. Two claims can disagree; resolving them
    (latest wins? most explicit wins?) is Stage 5's ledger job, done in code and
    with citations, not guessed here.
    """

    meeting_id: str
    team: str
    speaker: str
    kind: str
    value: str
    turn_id: str
    start_time: str
    evidence: str
    method: str
    confidence: str


def _clean_evidence(text: str, limit: int = 160) -> str:
    """A short, verbatim slice of the turn for display. Never rewritten."""
    snippet = text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."
    return snippet


def extract_claims(meeting: Meeting) -> list[SpeakerClaim]:
    """Scan a meeting's turns for self-introduction evidence.

    We look at every turn rather than only the first minute: people introduce
    themselves late ("oh, I never said - I'm Nick"), and a missed name is a
    missing citation later. The cost is a few hundred extra regex calls per
    meeting, which is nothing.
    """
    claims: list[SpeakerClaim] = []

    for turn in meeting.turns:
        claims.extend(_name_claims(meeting, turn))
        claims.extend(_role_claims(meeting, turn))

    return claims


def _name_claims(meeting: Meeting, turn: Turn) -> list[SpeakerClaim]:
    """Find explicit first-person name introductions in one turn."""
    found: list[SpeakerClaim] = []

    for method, pattern in NAME_PATTERNS:
        match = pattern.search(turn.text)
        if not match:
            continue
        name = match.group("name")
        if name in STOPWORDS:
            continue

        found.append(
            SpeakerClaim(
                meeting_id=meeting.meeting_id,
                team=meeting.team,
                speaker=turn.speaker,
                kind="name",
                value=name,
                turn_id=turn.turn_id,
                start_time=turn.start_time,
                evidence=_clean_evidence(turn.text),
                method=method,
                confidence="high",
            )
        )
        # One name per turn is enough: "my name is Dirk, Dirk Meinfeld" would
        # otherwise produce duplicates from overlapping patterns.
        break

    # Second chance: a name-badge opening ("Nick Broer, User Interface
    # Designer."). No first-person verb, so it is evidence at 'low' confidence
    # rather than a fact.
    if not found:
        intro = INTRO_HEADER_RE.match(turn.text)
        if intro and intro.group("name") and intro.group("name") not in STOPWORDS:
            found.append(
                SpeakerClaim(
                    meeting_id=meeting.meeting_id,
                    team=meeting.team,
                    speaker=turn.speaker,
                    kind="name",
                    value=intro.group("name"),
                    turn_id=turn.turn_id,
                    start_time=turn.start_time,
                    evidence=_clean_evidence(turn.text),
                    method="name_intro_header",
                    confidence="low",
                )
            )

    return found


def _role_claims(meeting: Meeting, turn: Turn) -> list[SpeakerClaim]:
    """Find role self-descriptions in one turn.

    Two accepted shapes, with different confidence:

      high-ish  "I'll be your Project Manager"   - explicit first person
      low       "Nick Broer, User Interface Designer." - a name-badge opening

    Everything else is rejected. In particular a role word that merely appears
    in the sentence is NOT a claim about the speaker: that is how the first
    version of this function wrongly labelled Speaker A in TS3012a as the
    marketing expert, because the turn said "You're our Marketing Expert".
    """
    found: list[SpeakerClaim] = []
    claimed_roles: set[str] = set()

    for match in ROLE_RE.finditer(turn.text):
        role = match.group("role").lower()
        if role in claimed_roles:
            continue

        # Look at the words immediately before the role noun and ask whether
        # they form a first-person construction.
        prefix = turn.text[: match.start()]
        prefix_tail = " ".join(prefix.split()[-MAX_ROLE_GAP_WORDS:]) + " "
        if not FIRST_PERSON_ROLE.search(prefix_tail):
            continue

        claimed_roles.add(role)
        found.append(
            SpeakerClaim(
                meeting_id=meeting.meeting_id,
                team=meeting.team,
                speaker=turn.speaker,
                kind="role",
                value=role,
                turn_id=turn.turn_id,
                start_time=turn.start_time,
                evidence=_clean_evidence(turn.text),
                method="role_first_person",
                # 'medium': the speaker says the words, but a sentence can still
                # be read oddly ("I'll ask the marketing expert"). A later stage
                # resolves conflicts; nothing here is treated as ground truth.
                confidence="medium",
            )
        )
    return found




def extract_all_claims(meetings: list[Meeting]) -> list[SpeakerClaim]:
    """Claims for the whole corpus, deduplicated on (turn, kind, value)."""
    seen: set[tuple[str, str, str]] = set()
    claims: list[SpeakerClaim] = []
    for meeting in meetings:
        for claim in extract_claims(meeting):
            key = (claim.turn_id, claim.kind, claim.value)
            if key in seen:
                continue
            seen.add(key)
            claims.append(claim)
    return claims


def summarize(claims: list[SpeakerClaim], transcripts_dir: Path | None = None) -> dict:
    """Aggregate counts for the ingest report (no interpretation).

    Two different numbers matter and they are easy to confuse:
        total           rows of evidence (one speaker can support a claim twice)
        distinct        unique (meeting, speaker, kind, value) findings
    A report that quotes only the first looks like more knowledge than we have.
    """
    by_kind: dict[str, int] = {}
    for claim in claims:
        by_kind[claim.kind] = by_kind.get(claim.kind, 0) + 1

    distinct = {(c.meeting_id, c.speaker, c.kind, c.value) for c in claims}
    distinct_by_kind: dict[str, int] = {}
    for _, _, kind, _ in distinct:
        distinct_by_kind[kind] = distinct_by_kind.get(kind, 0) + 1

    return {
        "total": len(claims),
        "by_kind": by_kind,
        "distinct": len(distinct),
        "distinct_by_kind": distinct_by_kind,
        "meetings_with_a_name_claim": len({c.meeting_id for c in claims if c.kind == "name"}),
        "meetings_with_a_role_claim": len({c.meeting_id for c in claims if c.kind == "role"}),
    }
