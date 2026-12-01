from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from src.loader import load_file
from src.chunker import chunk_documents
from src.embeddings import embed_texts
from src.vector_store import get_or_create_index, upsert_chunks
from src.rag import answer_question

load_dotenv()

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="Personal Docs RAG", page_icon="📚", layout="wide")
st.title("📚 Personal Docs Q&A (RAG)")
st.caption("Upload `.pdf`, `.md`, or `.txt` files and ask grounded questions with source citations.")


@st.cache_resource
def get_clients():
    return OpenAI(), get_or_create_index()


openai_client, pinecone_index = get_clients()

# --- Sidebar: Indexing & RAG Controls ---
with st.sidebar:
    st.header("1. Upload & Index Documents")
    uploaded_files = st.file_uploader(
        "Drop PDF, Markdown, or Text files",
        type=["pdf", "md", "txt"],
        accept_multiple_files=True,
    )

    chunk_size = st.slider("Chunk size (chars)", 200, 1500, 800, step=50)
    chunk_overlap = st.slider("Chunk overlap (chars)", 0, 400, 150, step=25)

    if st.button("Index Uploaded Files", disabled=not uploaded_files, use_container_width=True):
        total_chunks = 0
        with st.spinner("Running indexing pipeline (load → chunk → embed → upsert)..."):
            for uploaded in uploaded_files:
                dest = DATA_DIR / uploaded.name
                dest.write_bytes(uploaded.getvalue())
                docs = load_file(dest)
                chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                if chunks:
                    vectors = embed_texts([c.text for c in chunks], client=openai_client)
                    total_chunks += upsert_chunks(pinecone_index, chunks, vectors)
        st.success(f"Indexed {len(uploaded_files)} file(s) ({total_chunks} chunks upserted to Pinecone).")

    st.divider()
    st.header("2. Retrieval & Generation")
    available_files = sorted(
        p.name for p in DATA_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".md", ".txt"}
    )
    selected_sources = st.multiselect(
        "Filter by document (leave empty for all)",
        options=available_files,
    )
    use_reranker = st.toggle("Enable Stage-2 Reranker (bge-reranker-v2-m3)", value=True)
    top_k = st.slider("Final Top-K chunks", 1, 10, 5)
    min_score = st.slider("Min cosine score", 0.0, 0.9, 0.25, step=0.05)
    temperature = st.slider("LLM temperature", 0.0, 1.0, 0.1, step=0.05)

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Chat Area ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("standalone_query") and msg["standalone_query"] != msg.get("original_question"):
            st.caption(f"🔍 Rewritten search query: *{msg['standalone_query']}*")
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])} chunks retrieved)"):
                for i, src in enumerate(msg["sources"], start=1):
                    rerank_part = f", rerank: `{src['rerank_score']:.3f}`" if "rerank_score" in src else ""
                    st.markdown(f"**[{i}] `{src['source']}` — Page {src['page']} (cosine: `{src['score']:.3f}`{rerank_part})**")
                    st.text(src["text"])

if prompt := st.chat_input("Ask a question about your notes..."):
    with st.chat_message("user"):
        st.markdown(prompt)

    history_for_rewrite = [
        {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Searching your notes & generating answer..."):
            result = answer_question(
                question=prompt,
                top_k=top_k,
                min_score=min_score,
                temperature=temperature,
                use_reranker=use_reranker,
                sources=selected_sources or None,
                chat_history=history_for_rewrite,
                index=pinecone_index,
                client=openai_client,
            )

        st.markdown(result["answer"])
        if result["standalone_query"] != prompt:
            st.caption(f"🔍 Rewritten search query: *{result['standalone_query']}*")

        if result["sources"]:
            with st.expander(f"Sources ({len(result['sources'])} chunks retrieved)"):
                for i, src in enumerate(result["sources"], start=1):
                    rerank_part = f", rerank: `{src['rerank_score']:.3f}`" if "rerank_score" in src else ""
                    st.markdown(f"**[{i}] `{src['source']}` — Page {src['page']} (cosine: `{src['score']:.3f}`{rerank_part})**")
                    st.text(src["text"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "standalone_query": result["standalone_query"],
            "original_question": prompt,
        }
    )
