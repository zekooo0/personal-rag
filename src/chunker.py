from dataclasses import dataclass
from src.loader import Document


@dataclass
class Chunk:
    text: str
    metadata: dict


def _split_recursive(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Recursively split text using progressively finer separators until pieces fit chunk_size."""
    if len(text) <= chunk_size or not separators:
        return [text]

    sep = separators[0]
    rest = separators[1:]

    parts = text.split(sep) if sep else list(text)
    pieces: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) <= chunk_size:
            pieces.append(part)
        else:
            pieces.extend(_split_recursive(part, chunk_size, rest))
    return pieces


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    separators: list[str] | None = None,
) -> list[Chunk]:
    """Split documents into overlapping chunks while preserving metadata."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    seps = separators or ["\n\n", "\n", ". ", " ", ""]
    chunks: list[Chunk] = []

    for doc in documents:
        pieces = _split_recursive(doc.text, chunk_size, seps)

        current_chunks: list[str] = []
        buffer = ""
        for piece in pieces:
            candidate = f"{buffer}\n{piece}".strip() if buffer else piece
            if len(candidate) <= chunk_size:
                buffer = candidate
            else:
                if buffer:
                    current_chunks.append(buffer)
                overlap_prefix = buffer[-chunk_overlap:] if chunk_overlap > 0 and buffer else ""
                buffer = f"{overlap_prefix}\n{piece}".strip() if overlap_prefix else piece

        if buffer:
            current_chunks.append(buffer)

        for idx, chunk_text in enumerate(current_chunks):
            chunks.append(
                Chunk(
                    text=chunk_text,
                    metadata={**doc.metadata, "chunk_index": idx},
                )
            )

    return chunks
