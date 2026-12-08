"""Stage 3: turn-aligned chunking of meetings into retrievable units."""

from chunk.chunker import (
    TOKENS_PER_WORD,
    Chunk,
    ChunkConfig,
    build_all,
    build_chunks,
    render_chunk_text,
    words_in,
)

__all__ = [
    "TOKENS_PER_WORD",
    "Chunk",
    "ChunkConfig",
    "build_all",
    "build_chunks",
    "render_chunk_text",
    "words_in",
]
