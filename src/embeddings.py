from openai import OpenAI

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536


def embed_texts(texts: list[str], client: OpenAI | None = None, batch_size: int = 100) -> list[list[float]]:
    """Generate OpenAI embeddings for a list of texts in batches."""
    openai_client = client or OpenAI()
    vectors: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        vectors.extend(item.embedding for item in response.data)

    return vectors


def embed_query(query: str, client: OpenAI | None = None) -> list[float]:
    """Generate an embedding for a single user query using the exact same model."""
    return embed_texts([query], client=client)[0]
