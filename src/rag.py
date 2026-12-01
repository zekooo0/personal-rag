from openai import OpenAI
from src.embeddings import embed_query
from src.vector_store import get_or_create_index, query_similar_chunks, rerank_chunks

CHAT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are a helpful personal knowledge-base assistant.
Answer the user's question ONLY using the provided context chunks below.
- Cite your sources inline using the chunk numbers like [1], [2].
- If the context does not contain enough information to answer, say: "I couldn't find the answer in your documents."
- Never make up facts that are not supported by the context."""

REWRITE_PROMPT = """Given the chat history and the latest user question, rewrite the latest question into a clear, standalone search query that can be understood without the chat history.
If the question is already standalone, return it unchanged. Do NOT answer the question—only output the rewritten query."""


def rewrite_query(question: str, chat_history: list[dict], client: OpenAI) -> str:
    """Rewrite a follow-up question into a standalone query using recent chat history."""
    if not chat_history:
        return question

    recent = chat_history[-6:]
    messages = [{"role": "system", "content": REWRITE_PROMPT}]
    for msg in recent:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": f"Rewrite this follow-up as a standalone query: {question}"})

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.0,
        messages=messages,
    )
    return (response.choices[0].message.content or question).strip()


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks with numbered citation headers."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"[{i}] Source: {chunk['source']} (Page {chunk['page']}, Score: {chunk['score']:.3f})"
        blocks.append(f"{header}\n{chunk['text']}")
    return "\n\n---\n\n".join(blocks)


def answer_question(
    question: str,
    top_k: int = 5,
    min_score: float = 0.25,
    temperature: float = 0.1,
    use_reranker: bool = True,
    sources: list[str] | None = None,
    chat_history: list[dict] | None = None,
    index=None,
    client: OpenAI | None = None,
) -> dict:
    """Run the full Retrieval -> (Optional Rerank) -> Augmentation -> Generation pipeline."""
    openai_client = client or OpenAI()
    pinecone_index = index or get_or_create_index()

    # 1. Contextualize follow-up questions before embedding
    standalone_query = rewrite_query(question, chat_history or [], openai_client)

    # 2. Embed the standalone query with the same embedding model used in indexing
    query_vector = embed_query(standalone_query, client=openai_client)

    # 3. Stage-1 Retrieval: fetch a wider candidate pool when reranking is enabled
    fetch_k = max(top_k * 3, 15) if use_reranker else top_k
    matches = query_similar_chunks(pinecone_index, query_vector, top_k=fetch_k, sources=sources)
    relevant = [m for m in matches if m["score"] >= min_score]

    if not relevant:
        return {
            "answer": "I couldn't find any relevant passages in your documents to answer that question.",
            "sources": [],
            "standalone_query": standalone_query,
        }

    # 4. Stage-2 Reranking: cross-encoder scores (query, chunk) pairs together
    if use_reranker:
        relevant = rerank_chunks(standalone_query, relevant, top_n=top_k)

    # 5. Build the augmented prompt
    context = format_context(relevant)
    user_message = f"Context:\n{context}\n\nQuestion: {standalone_query}"

    # 6. Generate a grounded response with low temperature
    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": relevant,
        "standalone_query": standalone_query,
    }
