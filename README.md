# Catalyst Media - meeting memory

A retrieval-augmented agent over 138 real meeting transcripts: it ingests what was
said, indexes it so a question can be answered from the actual quotes, and (goal)
can brief a team on what was decided before its next meeting.

Built against the Catalyst Media build test: 138 AMI meeting transcripts
(35 teams, ~676,745 spoken words) plus a credits file, a 25-question task
catalog and a brief for Team TS3012.

**Guiding rule:** every fact the system reports must be traceable to a specific
meeting, turn and speaker. Nothing is invented, and anything the corpus does not
contain is refused rather than guessed.

## Status

| Stage | Scope | State |
|---|---|---|
| 0 | Scaffold: paths, config, ignore rules | done |
| 1 | Transcript parser + SQLite schema (meetings, turns), verbatim verification | done |
| 2 | Full dataset ingestion: format audit, credits + task catalog, speaker evidence | done |
| 3 | Turn-aligned, structure-aware chunking of every meeting | done |
| 4 | Embeddings + persistent vector store (ChromaDB), incremental ingest, retrieval CLI | done |
| 4b | FTS5 keyword index + hybrid fusion (RRF) | not started - deferred out of Stage 4 |
| 5 | Quote verification + first end-to-end answers (LLM reads retrieved passages) | not started |
| 6 | Temporal ledger (supersession) | not started |
| 7 | All 25 answers + TS3012 brief | not started |
| 8 | Eval harness, cost model, failures | not started |
| 9 | Optional FastAPI + React viewer | not started |

## Where the project actually stands

Measured on the real corpus, not estimated:

| Layer | Result |
|---|---|
| Ingestion | 138/138 meetings, 48,148 turns, 676,745 spoken words, verbatim round-trip PASSED |
| Chunking | 2,339 chunks (3-32 per meeting, avg 17), turn-aligned with 50-word overlap, verification PASSED |
| Embeddings | 2,339 vectors, 768 dims, `nomic-ai/nomic-embed-text-v1.5-Q`, cosine |
| Vector store | 2,339 records / 138 meetings in `data/chroma`, 7.19 MB of vectors, 51 MB on disk |
| Build time | 2,082 s one-time on CPU (1.12 chunks/s); incremental re-runs embed only what changed |
| Retrieval | `python -m embed.query "..."` returns ranked passages with meeting, timestamp span and turn ids |

The pipeline is complete through retrieval. There is **no question answering yet**:
Stage 4 returns passages, it does not write prose. That is Stage 5.

Everything under `data/` is derived and rebuildable from the transcripts, so it is
never committed (see `.gitignore`); the dataset itself lives outside this repo and
is only read.

## Dataset

The corpus is read in place, read-only; it is never copied or modified.
By default it is expected as a sibling folder:

    For Project Context/
      Catalist_AI_Intern_Build_Test_Data/
        transcripts/*.txt   138 files
        CREDITS.txt         corpus attribution (CC BY 4.0)
        questions.json      25 questions + brief task
        *.pdf               build-test instructions (not ingested - see below)
      catalyst-media/

Override the location with:

    CATALYST_DATASET="/path/to/Catalist_AI_Intern_Build_Test_Data" python -m ingest.run_ingest

### What the dataset does and does not contain

Verified by inspection, not assumed:

* **Formats:** `.txt` (transcripts, credits), `.json` (task catalog), `.pdf` (instructions).
* **Meetings:** 138 files, 35 teams, 48,148 speaker turns, 676,745 spoken words.
* **Per meeting:** id, team, meeting letter + number, declared speakers, turn
  start times, and the turn text. That is everything a header carries.
* **Credits:** ONE corpus-level attribution for all 138 meetings. There is no
  per-meeting credits file and nothing to join on beyond "applies to".
* **Speaker names and roles:** there is no speaker table anywhere. Names and
  roles exist only inside the dialogue, and the letter-to-role mapping differs
  per team, so they are stored as candidate evidence with the supporting turn.
* **The .pdf is deliberately not ingested.** It is grading instructions, not a
  meeting record. Putting it in a meeting store would leak task wording into
  retrieval, which the spec explicitly forbids.

## Run

Stages 1-3 are pure standard library. **Stage 4 adds two dependencies** (a vector
store and an ONNX embedding model):

    pip install -r requirements.txt

No GPU, no API key, and no account: the model weights (~130 MB) download once on
first use and then run on CPU.

    cd catalyst-media
    python -m ingest.run_ingest               # full run: audit + ingest + verify
    python -m ingest.run_ingest --limit 5     # quick loop on a few files
    python -m ingest.run_ingest --no-verify   # skip the re-read check

A full run prints six sections: ingest report, format audit, provenance,
catalog-vs-corpus coverage, and verbatim verification. Exit code is non-zero if
anything failed, so it is safe to use in a pipeline.

Expected ending:

    VERBATIM VERIFICATION
    PASSED - every stored turn is a literal substring of its source file,
             every meeting is linked to its credits, every claim has a turn.

### Stage 3: chunking

    python -m chunk.run_chunk                 # dry run: build, do not store
    python -m chunk.run_chunk --write         # store + verify + report
    python -m chunk.run_chunk --write --meeting ES2002a --show 3
    python -m chunk.run_chunk --write --target-words 180 --overlap-words 40

Tunable: `--target-words` (250), `--max-words` (400), `--min-words` (120),
`--overlap-words` (50), `--pause-seconds` (4), `--lookahead-turns` (6).

Sizes are words, not tokens. `max_words` is a ceiling on a chunk's **core**
(its own content). The final stored size is core + overlap, so a chunk can be
up to `overlap_words` above `max_words` without breaking the ceiling - the
report prints both sizes. A core can exceed `max_words` for only two reasons,
both reported: one turn is itself bigger than the ceiling (23 chunks), or a
<`min_words` scrap was merged onto such a turn (16 chunks).

`--pause-seconds` is applied to the **start-to-start** gap, not to true silence:
the dataset records only a start time per turn and no end times, so the gap
includes the previous speaker's talking time. It is a weak tie-break used only
near `target_words`, never a rule that creates a boundary on its own.

Expected ending:

    CHUNK VERIFICATION
    PASSED - chunk cores tile every meeting exactly once, every
             chunk text re-renders from its turns, every turn's
             words are inside its chunk, every locator resolves.

### Stage 4: embeddings + vector store

    python -m embed.run_embed                        # plan only, writes nothing
    python -m embed.run_embed --write                # embed what is missing
    python -m embed.run_embed --meeting ES2002a --write   # reprocess one meeting
    python -m embed.run_embed --rebuild --write      # drop the collection, redo all
    python -m embed.run_embed --limit 6 --write      # smoke test

Search it:

    python -m embed.query "titanium case curvature"
    python -m embed.query "what did they decide about the budget" --top-k 5
    python -m embed.query "design" --meeting ES2002c --show-text
    python -m embed.query "who agreed to write the report" --team TS

Model: `nomic-ai/nomic-embed-text-v1.5-Q`, 768 dimensions, 8,192-token context.
Chosen by measuring this corpus: real chunks have a median of 666 word-piece
tokens (max 1,269), so ChromaDB's built-in all-MiniLM-L6-v2 (256 tokens) would
truncate 99.8% of them. Full build takes ~25 min on CPU; incremental runs take
seconds because only new or changed chunks are embedded.

**Ingest is a diff, not a rebuild.** Per chunk: same text hash and same model ->
skip; same text, different metadata -> metadata update only (no model call); text
or model changed -> re-embed; not present -> embed. Stored ids whose chunk no
longer exists in SQLite are pruned. Running the command twice embeds nothing the
second time.

Expected ending:

    STORE VERIFICATION
    PASSED - every chunk has a record, stored text matches
             chunks.text byte for byte, metadata is complete,
             vectors are 768-d and unit length, and a chunk's own
             text retrieves itself from the index.

## Files

    config.py             all paths in one place (dataset, db, schema version)
    ingest/parse.py       .txt -> Meeting / Turn objects. Never alters text.
    ingest/sources.py     readers for CREDITS.txt and questions.json
    ingest/audit.py       measures the format of every file before trusting it
    ingest/speakers.py    candidate name/role claims, each pinned to a turn
    ingest/db.py          SQLite schema + inserts. Knows SQL, not transcripts.
    ingest/run_ingest.py  CLI: audit -> parse -> store -> verify -> report
    chunk/chunker.py      turns -> overlapping, self-describing chunks
    chunk/run_chunk.py    CLI: load turns -> chunk -> store -> verify -> report
    embed/model.py        text -> 768-d unit vector (model choice, prefixes)
    embed/store.py        ChromaDB plumbing: collection, upsert, prune, query
    embed/run_embed.py    CLI: diff chunks vs store -> embed -> verify -> report
    embed/query.py        CLI: query -> nearest chunks -> verified citations
    data/catalyst.db      generated, git-ignored, rebuildable
    data/chroma/          generated vector store, git-ignored, rebuildable
    requirements.txt      chromadb + fastembed (Stage 4 only)

## Schema (version 3)

    meetings(meeting_id PK, team, letter, seq, source, path, source_sha,
             n_turns, n_words)                    UNIQUE(team, letter)
    turns(turn_id PK, meeting_id FK, idx, start_time, start_seconds,
          speaker, text)                          UNIQUE(meeting_id, idx)
    sources(source_id PK, kind, path, sha256, encoding, n_bytes, text)
    meeting_sources(meeting_id FK, source_id FK, relation)   PK(all three)
    questions(question_id PK, team, question, ordinal)
    speaker_claims(claim_id PK, meeting_id FK, turn_id FK, speaker, kind,
                   value, start_time, evidence, method, confidence)
    chunks(chunk_id PK, meeting_id FK, team, seq, letter, ordinal,
           first_turn_idx, core_first_turn_idx, last_turn_idx,
           first_turn_id FK, last_turn_id FK, start_time, end_time,
           start_seconds, end_seconds, n_turns, n_words, est_tokens,
           speakers, overlap_words, is_oversize, text)
                              UNIQUE(meeting_id, ordinal), tiled by core
    teams                     VIEW: one row per team, aggregated from meetings

`turns.text` is verbatim transcript speech - the column every citation quote is
checked against. Ingestion re-reads the source files and fails if any stored
text is not a literal substring of them.

`meeting_sources` is deliberately generic: today it holds 138 rows all pointing
at `credits`, which is what "the credits apply to every meeting" actually means.
A future per-meeting credits export becomes new rows, not a schema change.

`is_oversize` means "this chunk's own content is larger than `max_words`", not
"this chunk contains one giant turn" - see the report for the two causes.

`chunks.text` is the rendered chunk (`[HH:MM:SS] Speaker A: ...` per line) and is
what gets embedded. It is **not** the citation source: a quote is verified
against `turns.text`. A chunk is a locator; turns are the evidence. The three
turn columns say exactly where a chunk sits: `first_turn_idx` (start of text,
including repeated context), `core_first_turn_idx` (start of its own new
content), `last_turn_idx` (last turn, inclusive). Consecutive chunks satisfy
`core_first_turn_idx(k) == last_turn_idx(k-1) + 1`, so the cores tile each
meeting exactly once.

## Vector store (version 1, ChromaDB)

`data/chroma/` holds one Chroma collection, `catalyst_chunks`, with distance
metric `cosine`. Each record is identified by the chunk id and carries four
things:

    id          ES2002c#c0012                      ours, so it is traceable
    embedding   [0.013, -0.221, ...]  768 float32  the vector
    document    "[00:21:12] Speaker A: ..."        the exact chunk text
    metadata    meeting_id, team, letter, chunk_id, chunk_index,
                first_turn_idx, last_turn_idx, first_turn_id, last_turn_id,
                start_time, end_time, n_turns, n_words, speakers,
                is_oversize, text_sha, model, dims, schema

`document` is why citations are possible: the vector says "relevant", the
document says "what was actually said". Metadata is what makes filtering work -
`--meeting`, `--team` are applied inside the search, not after it.

`text_sha` (SHA-256 of the embedded text) plus `model`/`dims` are the store's
provenance. They are how incremental ingest decides a vector is still valid
without re-running the model, and how a hand-edited record becomes detectable.

A chunk and its record are linked by one id: `chunks.chunk_id` == the Chroma record
id. Delete the chunk in SQLite and the record is pruned on the next run; change
the text and its hash changes, so the vector is rebuilt. Nothing is duplicated
because the id decides identity - a rerun upserts, never appends.

## Query the result

    python -c "import sqlite3; c=sqlite3.connect('data/catalyst.db'); \
      print(c.execute('SELECT * FROM teams LIMIT 3').fetchall())"

Who is in TS3012, with evidence for each claim:

    python -c "import sqlite3; c=sqlite3.connect('data/catalyst.db'); \
      [print(r) for r in c.execute(\"SELECT turn_id, speaker, kind, value, confidence \
      FROM speaker_claims WHERE meeting_id='TS3012a' ORDER BY turn_id\")]"

The second chunk of ES2002a, with its locator:

    python -c "import sqlite3; c=sqlite3.connect('data/catalyst.db'); \
      r=c.execute(\"SELECT chunk_id, first_turn_id, last_turn_id, n_words, text \
      FROM chunks WHERE meeting_id='ES2002a' AND ordinal=1\").fetchone(); \
      print(r[0], r[1], r[2], r[3]); print(r[4])"

Semantic search, with citations verified against `chunks.text`:

    python -m embed.query "titanium case curvature" --top-k 3

How many vectors and how big they are:

    python -c "import chromadb; c=chromadb.PersistentClient('data/chroma'); \
      col=c.get_collection('catalyst_chunks'); print(col.count(), col.metadata)"

Chunk sizes and overlap cost:

    python -c "import sqlite3; c=sqlite3.connect('data/catalyst.db'); \
      print(c.execute('SELECT COUNT(*), MIN(n_words), MAX(n_words), AVG(n_words), \
      SUM(overlap_words) FROM chunks').fetchone())"
