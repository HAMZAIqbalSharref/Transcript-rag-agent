"""
Stage 4a: turning a chunk of text into a vector.

THE IDEA IN ONE PARAGRAPH
-------------------------
An embedding model is a neural network trained so that two texts that mean
similar things land close together in a high-dimensional space. It reads a
string and emits a fixed-length list of numbers - here 768 of them. That list is
the "vector", and the geometry of the space is the entire product: retrieval
becomes "find the nearest vectors to this query's vector", not "find documents
containing this word".

WHY THIS MODEL
--------------
nomic-ai/nomic-embed-text-v1.5-Q. The choice was made from measurements of THIS
corpus, not from a leaderboard:

  * CONTEXT LENGTH. Real chunks here have a median of 666 word-piece tokens and
    a maximum of 1,269 (measured with the model's own tokenizer, not estimated).
    all-MiniLM-L6-v2 - the default in most tutorials and ChromaDB's built-in
    embedding function - accepts only 256 tokens, so it would silently throw
    away the tail of 2,335 of 2,339 chunks (99.8%). A 512-token model still
    truncates 86%. nomic-embed-text-v1.5 accepts 8,192 tokens: nothing here is
    cut.
  * DIMENSIONS. 768. Enough capacity to separate meeting minutes from chit-chat;
    small enough that 2,339 vectors occupy ~7 MB instead of a gigabyte.
  * COST AND PRIVACY. ONNX runtime on CPU, no GPU, no API key, no per-token
    charge, nothing leaves the machine. The quantized weights are 130 MB.
  * WHY -Q. The quantized variant: ~4x smaller and faster than float32 with a
    negligible retrieval difference. It is the same model, stored at lower
    precision.

The LLM that will eventually write answers is a different model with a different
job. Embeddings map language to geometry; a chat model produces prose. They
never have to match, and they should not be chosen for the same reasons.

THE CONTRACT NOBODY MENTIONS: PREFIXES
--------------------------------------
nomic was trained with task prefixes. Passages must be embedded as
"search_document: <text>" and queries as "search_query: <text>". fastembed does
NOT add these for this model, so this module does it explicitly. Getting this
wrong does not raise an error - it just quietly makes retrieval worse, because
documents and queries end up in slightly different regions of the space. That is
why the prefix lives in one constant and both the ingest and the query path call
the same object.

NORMALISATION
-------------
The raw output is not unit length (norm ~16.9). Cosine similarity is
scale-invariant, so this is not strictly required, but normalising to length 1
makes cosine equal to a plain dot product, makes scores comparable across
models, and removes magnitude as a source of surprise later.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# Chosen by measurement - see the module docstring. Changing either of these is
# a retrieval-quality decision, not a cosmetic one, and it invalidates every
# stored vector (the store detects that via the model id in each record).
MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5-Q"
DIMENSIONS = 768
MAX_TOKENS = 8192

# Task prefixes, part of the model's training contract. Documents and queries
# deliberately differ.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


def content_hash(text: str) -> str:
    """SHA-256 of the exact text we embedded.

    WHY: this is how incremental ingest knows a vector is still valid without
    re-running the model. Hashing the text is cheap; embedding it costs ~0.7 s.
    The hash is stored in the record's metadata, so a later run can compare
    "what text is in the vector store" against "what text is in SQLite" and skip
    the work when they match. It also doubles as a tamper check: if the stored
    document is ever edited by hand, its hash stops matching its metadata.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def l2_normalise(vector: np.ndarray) -> np.ndarray:
    """Scale a vector to unit length so dot product == cosine similarity."""
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:  # a zero vector has no direction; nothing sensible to scale
        return vector
    return vector / norm


@dataclass
class Embedder:
    """Wraps the embedding model; loads the weights lazily, on first use.

    Lazy loading matters: `--dry-run` planning, pruning and the retrieval CLI's
    argument parsing should not pay a ~2 s model load, and a machine without the
    model downloaded should still be able to inspect the store.

    One object is used for both ingest and query so both sides always agree on
    model, dimensions and prefix convention - the classic silent failure here is
    ingesting with one model and querying with another.
    """

    model_name: str = MODEL_NAME
    dimensions: int = DIMENSIONS
    batch_size: int = 16
    threads: int = 10  # measured: ~1.4 chunks/s on this 12-core CPU
    _model: object = field(default=None, repr=False, compare=False)

    # -- identity ---------------------------------------------------------
    @property
    def model_id(self) -> str:
        """Short identity stored next to every vector, e.g. 'nomic...-Q@768'.

        If the model or the dimension changes, every stored vector is stale.
        Recording this per record is what makes that detectable rather than
        silently mixed: a collection containing vectors from two different
        models is worse than useless, because the distances between them are
        meaningless.
        """
        return f"{self.model_name}@{self.dimensions}"

    # -- loading ----------------------------------------------------------
    def _ensure_model(self):
        """Download (first run only) and initialise the ONNX session."""
        if self._model is None:
            # Imported here, not at module import: `python -m embed.query --help`
            # and the planning code stay fast and dependency-light.
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                model_name=self.model_name,
                threads=self.threads,
            )
        return self._model

    # -- embedding --------------------------------------------------------
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed passages (chunks) -> float32 array of shape (len(texts), 768)."""
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)

        model = self._ensure_model()
        prefixed = [DOCUMENT_PREFIX + text for text in texts]
        vectors = np.asarray(
            list(model.embed(prefixed, batch_size=self.batch_size)),
            dtype=np.float32,
        )

        expected = (len(texts), self.dimensions)
        if vectors.shape != expected:
            # Fail loudly: a shape mismatch means a different model is installed
            # than the one configured, and storing those vectors would poison
            # every future search.
            raise RuntimeError(
                f"embedding shape {vectors.shape} != expected {expected} "
                f"for model {self.model_name}"
            )
        return np.stack([l2_normalise(vector) for vector in vectors])

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a search query -> float32 array of shape (768,).

        Different prefix from documents, on purpose: the model was trained with
        asymmetric task prefixes, and using the document prefix for a question
        measurably degrades ranking.
        """
        model = self._ensure_model()
        vector = next(iter(model.embed([QUERY_PREFIX + text], batch_size=1)))
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (self.dimensions,):
            raise RuntimeError(
                f"query embedding shape {vector.shape} != ({self.dimensions},)"
            )
        return l2_normalise(vector)

    def cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity of two already-normalised vectors, in [-1, 1]."""
        return float(np.dot(a, b))
