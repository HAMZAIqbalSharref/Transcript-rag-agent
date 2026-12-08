"""
Chunking: one Meeting  ->  an ordered list of self-describing, overlapping chunks.

WHAT A CHUNK IS HERE
--------------------
A chunk is a *contiguous run of whole speaker turns* from exactly one meeting.
It is never a slice of the middle of a sentence, and it never spans two
meetings.

WHY WHOLE TURNS (i.e. why structure-aware instead of fixed-size)
----------------------------------------------------------------
The transcripts have exactly one structure: turn headers. Every 3 seconds the
floor changes hands and somebody says a few words (measured on the real data:
median turn = 5 words, mean = 14.1). A fixed-size splitter that cuts every
N characters would routinely cut "I think we should" / "order the titanium
case" apart, and the second half of that sentence - which is the part that
answers a question - would sit in a chunk with a different topic. Worse, the
build test grades citations word-for-word, so a chunk boundary that lands
mid-utterance invites a quote that reads as a fragment of a statement.

Turn boundaries are the only boundaries the data actually provides, so they are
the boundaries we use. Within that frame we still respect a *size budget*
(below), because a chunk is an embedding input and embeddings have limits.

THE SIZE BUDGET, AND THE THREE NUMBERS THAT DEFINE IT
-----------------------------------------------------
target_words   the size we aim for. When a chunk reaches this, we stop adding
               turns - unless a better break is a few turns away.
max_words      the ceiling for a chunk's OWN content (its "core" - everything
               except repeated overlap). Exceeded in exactly two situations,
               both documented under OVERSIZE below. The final stored size can
               be up to overlap_words larger than the core, because overlap is
               added on top and is not part of the core.
min_words      a soft floor, used only to merge a rare scrap (< 120 words) of a
               meeting into the chunk next to it.

Tokens, not words, are ultimately what the embedding model counts. We count
words because words are what the source has and what a human can check by eye,
and we expose est_tokens = words * TOKENS_PER_WORD as an estimate. Stage 4
replaces that estimate with the real tokenizer of whichever embedding model we
pick; no chunking decision depends on the estimate being exact.

OVERSIZE: THE ONE CASE WE DO NOT SPLIT, AND THE TWO WAYS CORE CAN EXCEED MAX
---------------------------------------------------------------------------
95 turns in this corpus are longer than 400 words (the longest is 736: a
monologue in IS1005b). Splitting such a turn would break requirement 9 (never
separate a speaker's statement from its context) and would produce a chunk
whose text is not a clean utterance. So the rule is: a turn is atomic. If one
turn busts the ceiling it gets a chunk of its own.

That leaves exactly two ways a chunk's CORE can exceed max_words:

  1. ONE BIG TURN. The turn alone is bigger than the ceiling. It is not
     truncated and not split; the chunk simply is that big.
  2. A MERGED SCRAP. Such a big turn is adjacent to a chunk whose core is below
     min_words (a 17-word opening prelude, or a 36-word scrap at the end of a
     meeting). Leaving that scrap alone would break the min_words rule and
     produce a 17-word chunk, which is useless for retrieval, so it is merged
     onto its neighbour instead. The result is oversize_turn + scrap, at most
     119 words over the ceiling.

Measured on this corpus: 39 chunks have a core over 400 words - 23 by cause 1,
16 by cause 2. Both are intentional and bounded, and the report prints the
split so neither is hidden.

is_oversize is therefore defined as "this chunk's own content exceeds
max_words", NOT "this chunk contains one giant turn". The flag is what Stage 4
needs to know which chunks may not fit an embedding model's input, whatever the
reason. It does not mean the chunk is malformed.

OVERLAP: WHY IT EXISTS, AND WHY IT IS APPLIED AFTERWARDS
--------------------------------------------------------
Turn-level packing has one failure mode: the sentence that matters starts at
the top of chunk 4 but the question it answers is answered at the bottom of
chunk 3. Overlap of a few dozen words gives the retriever both halves.

It is applied in a second pass, by extending each chunk's *start* backwards
into the previous chunk, never by re-packing. Why: if overlap were applied
during packing, every chunk would start earlier, cover less new ground, and the
chunk count would inflate (a naive simulation at target=250/overlap=60
produced 71% more chunks). Extending the start afterwards leaves the number of
chunks and the core coverage exactly as planned, and makes the cost of overlap
a single number you can read off: sum(overlap_words) / sum(words).

THE THREE-BOUNDARY MODEL OF EACH CHUNK
--------------------------------------
    first_turn_idx ....... where the chunk's text starts (may include overlap)
    core_first_turn_idx .. where this chunk's own, non-repeated content starts
    last_turn_idx ........ the chunk's last turn, inclusive

With that, "no duplicates" means: consecutive chunks satisfy
core_first_turn_idx(k) == last_turn_idx(k-1) + 1, and the cores tile the
meeting exactly once. verify_chunks() in run_chunk.py proves it.

TEXT vs METADATA, AND HOW CITATIONS STAY HONEST
-----------------------------------------------
chunks.text is what gets embedded and what a model reads. It is the verbatim
turn text with a "[HH:MM:SS] Speaker X: " prefix per line - prefixes are
mechanical labels derived from the source, the words are untouched.

Everything synthetic lives in a *column*, not in the text: meeting id, team,
turn range, timestamps, speaker list, size. That keeps text clean and makes the
citation rule trivial: a quote is verified against turns.text, never against
chunks.text. chunk text is a *locator*, turns.text is the *evidence*. Stage 6
re-checks any quote against the source file itself.
"""

from __future__ import annotations

from dataclasses import dataclass

from ingest.parse import Meeting, Turn

# Measured on this corpus: 676,745 spoken words occupy 3,423,000-odd characters,
# i.e. ~5.06 characters per word. Typical English subword tokenizers average
# ~1.3 tokens per word at that length. It is an estimate on purpose - see the
# module docstring. Never let a chunking decision depend on it.
TOKENS_PER_WORD = 1.3


@dataclass(frozen=True)
class ChunkConfig:
    """The knobs of the chunking policy; every one is deliberately explicit.

    Defaults come from the measured corpus and from what an embedding model
    wants as input: 250 words is ~325 tokens, comfortably inside every embedding
    model's limit, and it is ~13 turns of this corpus - enough that a chunk
    contains a question AND its answer, short enough that an embedding vector
    is not diluted across three unrelated topics.
    """

    target_words: int = 250
    # Ceiling for a chunk's own content. See OVERSIZE in the module docstring
    # for the only two ways this is exceeded (one giant turn, or a sub-min_words
    # scrap merged onto one).
    max_words: int = 400
    min_words: int = 120
    overlap_words: int = 50
    # A silence of >= 4 seconds is a structural cue: the speakers stopped, so
    # it is a cheap guess at a topic break with no LLM and no topic model.
    #
    # IMPORTANT: the corpus records only a START time per turn - there are no
    # end times anywhere in the dataset. This threshold is therefore applied to
    # the START-TO-START interval (see start_to_start_gaps below), which is the
    # previous turn's speaking time PLUS the silence. For a short turn the two
    # are close and the cue is meaningful; for a long turn a 4-second start gap
    # may be no pause at all. It is a weak boundary hint, used only to break
    # ties near target_words, never to force a break.
    pause_seconds: int = 4
    # How many turns past the target we will look, looking for such a pause.
    lookahead_turns: int = 6

    def __post_init__(self) -> None:
        # Validate loudly at construction. A config with max < target silently
        # produces every chunk at max size, which looks like it worked.
        if self.target_words <= 0:
            raise ValueError("target_words must be positive")
        if self.max_words < self.target_words:
            raise ValueError("max_words must be >= target_words")
        if self.min_words > self.max_words:
            raise ValueError("min_words must be <= max_words")
        if not 0 <= self.overlap_words < self.target_words:
            raise ValueError("overlap_words must be >= 0 and < target_words")
        if self.pause_seconds < 0:
            raise ValueError("pause_seconds must be >= 0")
        if self.lookahead_turns < 0:
            raise ValueError("lookahead_turns must be >= 0")


@dataclass(frozen=True)
class Chunk:
    """One retrievable unit of a meeting.

    Every field except `text` is a locator: it is enough to find the exact spot
    in the original transcript and to cite it (meeting + turn range +
    timestamps). `overlap_words` and `is_oversize` are quality signals used by
    the report.
    """

    chunk_id: str            # "ES2002c#c0003" - meeting + ordinal
    meeting_id: str          # "ES2002c"
    team: str                # "ES2002"
    seq: int                 # 3
    letter: str              # "c"
    ordinal: int             # 0-based position inside the meeting

    first_turn_idx: int      # first turn in the text (may be overlap)
    core_first_turn_idx: int # first *new* turn; equals previous last_turn_idx + 1
    last_turn_idx: int       # last turn, inclusive
    first_turn_id: str       # "ES2002c#0120"
    last_turn_id: str        # "ES2002c#0133"

    start_time: str          # "00:14:03" - of first_turn_idx
    end_time: str            # "00:15:20" - of last_turn_idx
    start_seconds: int
    end_seconds: int

    n_turns: int
    n_words: int
    est_tokens: int
    speakers: str            # "Speaker A, Speaker C" - order of first appearance
    overlap_words: int       # words repeated from the previous chunk (0 for the first)
    is_oversize: int         # 1 when a single turn exceeded max_words

    text: str                # rendered, embeddable text

    @property
    def turn_range(self) -> tuple[int, int]:
        return self.first_turn_idx, self.last_turn_idx


def start_to_start_gaps(turns: tuple[Turn, ...] | list[Turn]) -> list[int]:
    """Seconds from each turn's START to the next turn's START.

    WHY NOT ACTUAL SILENCE
    ----------------------
    Actual silence is (next start - previous end), and this corpus has no end
    times: a turn header is only 'HH:MM:SS Speaker X'. Verified across all 138
    files and all 48,148 turns - `turns` has start_time/start_seconds and no
    end column, and no header line carries a second timestamp.

    So the gap returned here is start-to-start, which is:

        previous turn's speaking duration  +  the real silence

    We do not estimate the duration from word count, because that would be
    invented data dressed up as a measurement. Consequences, stated plainly:
      * for short turns (median 5 words, ~2 s of speech) the gap is close to
        the real silence and the pause cue works well;
      * for a long turn (up to 736 words, minutes of speech) a 4-second gap may
        contain no silence at all, so the cue can fire on a non-pause;
      * the cue is therefore only a tie-break near target_words. It never
        creates, removes or forces a chunk boundary on its own, and the
        verification pass does not depend on it.

    gaps[0] is 0 by definition: nothing precedes the first turn, so turn 0 can
    never look like a pause boundary.
    """
    return [0] + [
        turns[i].start_seconds - turns[i - 1].start_seconds for i in range(1, len(turns))
    ]


def words_in(turn: Turn) -> int:
    """Whitespace word count of one turn, matching ingest.parse.count_words."""
    return len(turn.text.split())


def render_chunk_text(turns: tuple[Turn, ...] | list[Turn]) -> str:
    """One line per turn: '[00:00:02] Speaker A: Okay, good morning.'

    The label is mechanical and reconstructible from turns, so this function is
    deterministic: same turns in, same string out. verify() relies on that - it
    re-renders every chunk from the database's turns and demands equality.
    """
    return "\n".join(f"[{turn.start_time}] {turn.speaker}: {turn.text}" for turn in turns)


def _plan_core_ranges(
    words: list[int], gaps: list[int], config: ChunkConfig
) -> list[tuple[int, int]]:
    """Split a meeting into non-overlapping [first, last] turn ranges.

    Two phases per chunk:

    1. FILL. Add turns until we reach target_words. Two guards: stop before
       target if adding the next turn would cross max_words, and never add a
       turn when we are already at/over target. The second guard is what makes
       an oversize turn land alone in its own chunk instead of dragging three
       normal turns in with it.

    2. LAND. Prefer to end on a pause. Look up to lookahead_turns turns ahead
       for a gap of >= pause_seconds and, if it fits under max_words, end
       there. This costs a slightly uneven chunk size and buys a boundary that
       line up with where the conversation actually paused, which is the
       cheapest honest approximation of "topic boundary" this data supports.
    """
    n = len(words)
    ranges: list[tuple[int, int]] = []
    start = 0

    while start < n:
        end = start          # exclusive
        total = 0

        while end < n:
            if total >= config.target_words:
                break
            next_words = words[end]
            if total > 0 and total + next_words > config.max_words:
                break
            total += next_words
            end += 1

        # --- phase 2: look for a nearby pause we can land on --------------
        limit = min(n, end + config.lookahead_turns)
        extra = 0
        candidate = end
        while candidate < limit:
            extra += words[candidate]
            if total + extra > config.max_words:
                break
            # gaps[candidate] is the silence *before* turn `candidate`, so a
            # large one means this is a natural place to start a new chunk.
            if gaps[candidate] >= config.pause_seconds and candidate > 0:
                end = candidate + 1
                total += extra
                break
            candidate += 1

        ranges.append((start, end - 1))
        start = end

    return ranges


def _merge_short_tail(
    ranges: list[tuple[int, int]], words: list[int], config: ChunkConfig
) -> list[tuple[int, int]]:
    """Fold a scrap of a chunk (< min_words) into the chunk before it.

    Without this, a meeting whose turn count does not divide evenly ends with an
    8-word chunk - useless for retrieval, and it would dominate the "minimum
    chunk size" line of the report without telling you anything true.

    The merge is unconditional when the scrap is below min_words: it can only
    make the previous chunk at most min_words - 1 words bigger, which is a
    bounded, deliberate exception to max_words rather than an accident. Measured
    on this corpus, no chunk is left below min_words by the end.
    """
    merged: list[tuple[int, int]] = []
    for first, last in ranges:
        size = sum(words[first:last + 1])
        if merged and size < config.min_words:
            prev_first, _prev_last = merged[-1]
            merged[-1] = (prev_first, last)
            continue
        merged.append((first, last))

    # A short *first* chunk cannot be merged backwards, so it is merged
    # forwards instead. That only happens for one reason: the meeting opens with
    # a few words of backchannel and then one turn so long that adding it would
    # cross max_words. Example found in the data: ES2016c opens with 5 turns of
    # 17 words total, then a single 653-word turn. Keeping the 17-word prelude
    # attached to that monologue is both smaller in count and better context
    # than leaving it alone, and by construction it can happen at most once per
    # meeting.
    if len(merged) > 1 and sum(words[merged[0][0]:merged[0][1] + 1]) < config.min_words:
        first_start, _first_last = merged[0]
        _second_first, second_last = merged[1]
        # Ranges are contiguous, so the union is one range and the second
        # range disappears. Nothing is skipped: turns first_last+1 ..
        # second_first were inside it.
        merged[0] = (first_start, second_last)
        del merged[1]

    return merged


def build_chunks(meeting: Meeting, config: ChunkConfig) -> list[Chunk]:
    """Chunk one meeting. Deterministic: same meeting + config -> same output."""
    turns = meeting.turns
    if not turns:
        return []

    words = [words_in(turn) for turn in turns]
    # Start-to-start gap before each turn, in seconds. NOT true silence - the
    # corpus has no turn end times; see start_to_start_gaps().
    gaps = start_to_start_gaps(turns)

    cores = _merge_short_tail(_plan_core_ranges(words, gaps, config), words, config)

    chunks: list[Chunk] = []
    for ordinal, (core_first, last) in enumerate(cores):
        # --- overlap: extend the start backwards into the previous chunk ----
        # Two limits. (1) the intended size, overlap_words. (2) a ceiling of
        # 1.5x, because turns are variable: without it, walking back over one
        # 300-word turn would triple the intended overlap and (measured) push
        # duplication from 17% to 31% of the corpus.
        first = core_first
        repeated = 0
        if ordinal > 0 and config.overlap_words > 0:
            floor = cores[ordinal - 1][0]   # never eat the whole previous chunk
            ceiling = int(config.overlap_words * 1.5)
            while first - 1 >= floor and repeated < config.overlap_words:
                if repeated + words[first - 1] > ceiling:
                    break
                repeated += words[first - 1]
                first -= 1

        window = turns[first:last + 1]
        total_words = sum(words[first:last + 1])
        # Oversize is a property of the chunk's OWN content, not of the window:
        # once overlap is added, a 736-word monologue sits in a window with
        # several turns around it and would otherwise stop being flagged.
        # Two causes, both documented under OVERSIZE in the module docstring:
        # one giant turn, or a sub-min_words scrap merged onto one.
        core_words = sum(words[core_first:last + 1])

        chunks.append(
            Chunk(
                chunk_id=f"{meeting.meeting_id}#c{ordinal:04d}",
                meeting_id=meeting.meeting_id,
                team=meeting.team,
                seq=meeting.seq,
                letter=meeting.letter,
                ordinal=ordinal,
                first_turn_idx=first,
                core_first_turn_idx=core_first,
                last_turn_idx=last,
                first_turn_id=turns[first].turn_id,
                last_turn_id=turns[last].turn_id,
                start_time=turns[first].start_time,
                end_time=turns[last].start_time,
                start_seconds=turns[first].start_seconds,
                end_seconds=turns[last].start_seconds,
                n_turns=len(window),
                n_words=total_words,
                est_tokens=int(round(total_words * TOKENS_PER_WORD)),
                # dict.fromkeys preserves insertion order and de-duplicates,
                # so the list follows first appearance in the chunk.
                speakers=", ".join(dict.fromkeys(turn.speaker for turn in window)),
                overlap_words=repeated,
                is_oversize=int(core_words > config.max_words),
                text=render_chunk_text(window),
            )
        )

    return chunks


def build_all(meetings: list[Meeting], config: ChunkConfig) -> list[Chunk]:
    """Chunk every meeting, preserving meeting order."""
    chunks: list[Chunk] = []
    for meeting in meetings:
        chunks.extend(build_chunks(meeting, config))
    return chunks
