import hashlib
import os
import time
from pinecone import Pinecone, ServerlessSpec
from src.chunker import Chunk
from src.embeddings import EMBEDDING_DIMENSION


def make_chunk_id(chunk: Chunk) -> str:
    """Create a deterministic ID so re-ingesting upserts instead of duplicating."""
    raw = f"{chunk.metadata.get('source', '')}::p{chunk.metadata.get('page', 1)}::c{chunk.metadata.get('chunk_index', 0)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def get_or_create_index(
    index_name: str | None = None,
    cloud: str | None = None,
    region: str | None = None,
):
    """Connect to Pinecone and create the serverless cosine index if it doesn't exist."""
    api_key = os.environ["PINECONE_API_KEY"]
    name = index_name or os.getenv("PINECONE_INDEX_NAME", "personal-rag")
    cloud = cloud or os.getenv("PINECONE_CLOUD", "aws")
    region = region or os.getenv("PINECONE_REGION", "us-east-1")

    pc = Pinecone(api_key=api_key)
    existing = [idx.name for idx in pc.list_indexes()]
    if name not in existing:
        pc.create_index(
            name=name,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
        while not pc.describe_index(name).status["ready"]:
            time.sleep(1)

    return pc.Index(name)


def upsert_chunks(index, chunks: list[Chunk], embeddings: list[list[float]], batch_size: int = 100) -> int:
    """Upsert chunk vectors along with raw text and citation metadata into Pinecone."""
    records = []
    for chunk, vector in zip(chunks, embeddings):
        records.append(
            {
                "id": make_chunk_id(chunk),
                "values": vector,
                "metadata": {
                    "text": chunk.text,
                    "source": chunk.metadata.get("source", "unknown"),
                    "page": int(chunk.metadata.get("page", 1)),
                    "chunk_index": int(chunk.metadata.get("chunk_index", 0)),
                },
            }
        )

    for i in range(0, len(records), batch_size):
        index.upsert(vectors=records[i : i + batch_size])

    return len(records)


def query_similar_chunks(
    index,
    query_vector: list[float],
    top_k: int = 5,
    sources: list[str] | None = None,
) -> list[dict]:
    """Retrieve the top-k most similar chunks from Pinecone, with optional metadata pre-filtering."""
    query_kwargs = {
        "vector": query_vector,
        "top_k": top_k,
        "include_metadata": True,
    }
    if sources:
        query_kwargs["filter"] = {"source": {"$in": sources}}

    result = index.query(**query_kwargs)
    matches = []
    for match in result.get("matches", []):
        meta = match.get("metadata", {})
        matches.append(
            {
                "id": match["id"],
                "score": match["score"],
                "text": meta.get("text", ""),
                "source": meta.get("source", "unknown"),
                "page": meta.get("page", 1),
                "chunk_index": meta.get("chunk_index", 0),
            }
        )
    return matches


def rerank_chunks(query: str, chunks: list[dict], top_n: int = 5, model: str = "bge-reranker-v2-m3") -> list[dict]:
    """Stage-2 cross-encoder reranking using Pinecone's hosted reranker."""
    if not chunks:
        return []

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    docs = [{"id": c["id"], "text": c["text"]} for c in chunks]
    result = pc.inference.rerank(
        model=model,
        query=query,
        documents=docs,
        rank_fields=["text"],
        top_n=min(top_n, len(chunks)),
        return_documents=False,
    )

    reranked: list[dict] = []
    for item in result.data:
        original = chunks[item.index]
        reranked.append({**original, "rerank_score": float(item.score)})
    return reranked
