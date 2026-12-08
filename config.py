"""
Central configuration for the Catalyst Media meeting-memory project.

Why a config module at all?
---------------------------
Every later stage (chunking, embedding, retrieval, API) needs to know where the
transcripts are and where the database lives. If those paths are written inline
in five different files, moving the project or the dataset means editing five
places and silently missing one.

So: exactly one place defines the paths. Everything else imports from here.

There is deliberately NO API key handling yet. Stages 1-2 make zero network
calls, so an .env file would be an unused artifact. It arrives in Stage 3, when
the first embedding request is actually made.
"""

from __future__ import annotations

import os
from pathlib import Path

# PROJECT_ROOT is the directory containing this file (catalyst-media/).
# Path(__file__).resolve() turns "config.py" into an absolute path, and
# .parent strips the filename, leaving the folder.
PROJECT_ROOT = Path(__file__).resolve().parent

# The dataset is NOT copied into this project. We read it in place, read-only.
# That keeps the provided corpus untouched (it is graded input, not our data)
# and avoids duplicating ~5 MB.
#
# Default location: a sibling folder, one level up from PROJECT_ROOT.
# Override with an environment variable if the dataset moves:
#     CATALYST_DATASET="D:/data/build_test" python -m ingest.run_ingest
_DEFAULT_DATASET = PROJECT_ROOT.parent / "Catalist_AI_Intern_Build_Test_Data"
DATASET_ROOT = Path(os.environ.get("CATALYST_DATASET", _DEFAULT_DATASET))

# The three artifacts that actually exist in the dataset folder (verified):
#   transcripts/*.txt   138 files, the meeting record itself
#   CREDITS.txt         corpus-level attribution/licence, one text file
#   questions.json      the task catalog: 25 graded questions + the brief task
#   *.pdf               the build-test instructions (not meeting data; read once
#                       by hand for the grading rules, never ingested as a record)
TRANSCRIPTS_DIR = DATASET_ROOT / "transcripts"
CREDITS_PATH = DATASET_ROOT / "CREDITS.txt"
QUESTIONS_PATH = DATASET_ROOT / "questions.json"

# The SQLite file. "data/" is git-ignored: it is derived from the transcripts
# and can be rebuilt at any time with one command.
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "catalyst.db"

# Bumped whenever the schema changes shape. Stored in the DB so a stale
# database is detected instead of producing confusing query results.
SCHEMA_VERSION = 3

# ---------------------------------------------------------------------------
# Stage 4: vectors
# ---------------------------------------------------------------------------
# ChromaDB keeps its own files (SQLite + HNSW index) in a directory, exactly the
# way SQLite keeps a database in a file. It lives under data/ because it is
# derived from the transcripts and can be rebuilt with one command; nothing here
# is a source of truth.
CHROMA_DIR = DATA_DIR / "chroma"

# The embedding model. Changing this invalidates every stored vector, which is
# detected per record via the model id in its metadata (see embed/store.py).
EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5-Q"
EMBED_DIMENSIONS = 768
EMBED_BATCH_SIZE = 16

