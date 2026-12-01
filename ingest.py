import argparse
from dotenv import load_dotenv
from src.loader import load_documents
from src.chunker import chunk_documents
from src.embeddings import embed_texts
from src.vector_store import get_or_create_index, upsert_chunks


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="Index personal documents into Pinecone.")
    parser.add_argument("--data-dir", default="data", help="Directory containing .md, .txt, or .pdf files")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    args = parser.parse_args()

    print(f"Loading documents from '{args.data_dir}'...")
    docs = load_documents(args.data_dir)
    if not docs:
        print("No documents found.")
        return
    print(f"Loaded {len(docs)} document page(s).")

    chunks = chunk_documents(docs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    print(f"Created {len(chunks)} chunk(s).")

    print("Generating OpenAI embeddings...")
    embeddings = embed_texts([c.text for c in chunks])

    print("Connecting to Pinecone and upserting chunks...")
    index = get_or_create_index()
    count = upsert_chunks(index, chunks, embeddings)
    print(f"Done! Upserted {count} chunk(s) into Pinecone.")


if __name__ == "__main__":
    main()
