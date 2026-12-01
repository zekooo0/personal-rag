# Personal Docs RAG 📚

A practical, end-to-end **Retrieval-Augmented Generation (RAG)** application built with **Python**, **OpenAI**, **Pinecone**, and **Streamlit**. Upload your own `.pdf`, `.md`, or `.txt` notes and ask grounded questions with inline source citations, follow-up query rewriting, metadata pre-filtering, two-stage reranking, and automated RAG Triad evaluation.

---

## Architecture Overview

A RAG system is split into two distinct pipelines:

```mermaid
flowchart LR
    subgraph P1["Phase 1: Indexing Pipeline (Offline / On Upload)"]
        A["Docs (.pdf, .md, .txt)"] --> B["Loader + Metadata\n(source, page)"]
        B --> C["Recursive Chunker\n(size=800, overlap=150)"]
        C --> D["OpenAI Embeddings\n(text-embedding-3-small)"]
        D --> E["Pinecone Serverless\n(cosine, deterministic upsert)"]
    end

    subgraph P2["Phase 2: Query Pipeline (Online)"]
        Q["User Question +\nChat History"] --> R["Query Rewriter\n(standalone query)"]
        R --> E2["OpenAI Embeddings\n(same model!)"]
        E2 --> S1["Stage 1: Pinecone Search\n(metadata pre-filter, wide top_k)"]
        S1 --> S2["Stage 2: Cross-Encoder Reranker\n(bge-reranker-v2-m3)"]
        S2 --> G["Grounded Generation\n(gpt-4o-mini, low temp + citations)"]
    end

    E -.-> S1
```

---

## How We Built It (Key RAG Concepts & Design Decisions)

This project was built step-by-step to put core RAG concepts into practice without hiding the mechanics behind heavy frameworks:

1. **Document Loading & Metadata ([`src/loader.py`](src/loader.py))**
   - Extracts text from `.md`, `.txt`, and `.pdf` files (page by page) and attaches structured metadata (`source`, `page`) so every retrieved chunk can be cited back to its origin.
2. **Recursive Character Chunking ([`src/chunker.py`](src/chunker.py))**
   - Splits documents using natural boundaries (`\n\n` → `\n` → `. ` → `" "`) with a max `chunk_size` (default `800` chars) and `chunk_overlap` (default `150` chars).
   - *Why:* Too-large chunks dilute specific details in a single vector; too-small chunks lose surrounding context. Overlap prevents cutting ideas across boundaries.
3. **Consistent Embeddings ([`src/embeddings.py`](src/embeddings.py))**
   - Uses OpenAI's `text-embedding-3-small` (1536 dimensions) for **both** indexing and querying—critical because different embedding models produce incompatible vector spaces.
4. **Vector Storage, Cosine Similarity & Safe Upserts ([`src/vector_store.py`](src/vector_store.py))**
   - Stores vectors + raw chunk text + citation metadata in a **Pinecone Serverless** index configured with **cosine similarity** (measuring the angle between vectors).
   - Uses **deterministic chunk IDs** (SHA-256 hash of `source + page + chunk_index`) so re-ingesting files **upserts** cleanly instead of creating duplicate chunks.
5. **Query Rewriting, Metadata Pre-Filtering & Two-Stage Reranking ([`src/rag.py`](src/rag.py))**
   - **Query Rewriting:** Converts conversational follow-ups (e.g., *"Why does it need overlap?"*) into standalone search queries using recent chat history before embedding.
   - **Metadata Pre-Filtering:** Filters by selected document(s) *during* Pinecone search (`$in`) rather than post-filtering, preventing empty results.
   - **Two-Stage Retrieval (Bi-Encoder → Cross-Encoder):** Fetches a wider candidate pool from Pinecone (`top_k × 3`), then scores `(query, chunk)` pairs side-by-side with Pinecone's hosted **`bge-reranker-v2-m3`** to keep only the sharpest top matches.
   - **Grounded Generation:** Uses a low LLM `temperature` (`0.1`), inline citation tags (`[1]`, `[2]`), and an explicit refusal instruction when no relevant context is found.
6. **Automated Evaluation — The RAG Triad ([`eval.py`](eval.py))**
   - Uses an **LLM-as-a-Judge** to score responses on **Context Relevance**, **Faithfulness (Groundedness)**, and **Answer Relevance**—catching hallucinations and parametric memory leaks.

---

## Project Structure

```text
personal-rag/
├── app.py               # Streamlit Web UI (upload, sliders, doc filter, reranker toggle, chat)
├── ingest.py            # CLI script for Phase 1 (Indexing pipeline)
├── ask.py               # Interactive CLI for Phase 2 (Query pipeline)
├── eval.py              # LLM-as-a-Judge RAG Triad evaluation script
├── src/
│   ├── loader.py        # .md, .txt, and .pdf loader with source/page metadata
│   ├── chunker.py       # Recursive character splitter with overlap
│   ├── embeddings.py    # OpenAI text-embedding-3-small wrapper
│   ├── vector_store.py  # Pinecone serverless index, upsert, pre-filtered search, reranker
│   └── rag.py           # Query rewriting, two-stage retrieval, and grounded generation
├── data/
│   └── sample_notes.md  # Sample document to test the pipeline immediately
├── .env.example         # Template for required environment variables
└── requirements.txt
```

---

## Quickstart

### 1. Clone & install dependencies
```bash
git clone https://github.com/zekooo0/personal-rag.git
cd personal-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API keys
```bash
cp .env.example .env
```
Edit `.env` and add your keys:
```env
OPENAI_API_KEY=your_openai_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=personal-rag
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
```

### 3. Index your documents (Phase 1)
Drop `.pdf`, `.md`, or `.txt` files into `data/` (or use the included `data/sample_notes.md`) and run:
```bash
python ingest.py
```

### 4. Ask questions (Phase 2)

**Option A — Streamlit Web UI (recommended):**
```bash
streamlit run app.py
```
Open `http://localhost:8501` to upload & index new files, filter by specific documents, toggle the Stage-2 reranker, tune `top_k` / `min_score` / `temperature`, and inspect cited chunks.

**Option B — Interactive CLI:**
```bash
python ask.py
```

### 5. Run RAG Triad Evaluation
```bash
python eval.py
```
