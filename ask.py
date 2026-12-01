import argparse
from dotenv import load_dotenv
from src.rag import answer_question
from src.vector_store import get_or_create_index


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="Ask questions over your personal documents.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    parser.add_argument("--min-score", type=float, default=0.25, help="Minimum cosine similarity score")
    args = parser.parse_args()

    print("Connecting to Pinecone...")
    index = get_or_create_index()
    print("Ready! Ask a question (type 'exit' to quit).\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        result = answer_question(
            question=question,
            top_k=args.top_k,
            min_score=args.min_score,
            index=index,
        )

        print(f"\nAssistant:\n{result['answer']}\n")
        if result["sources"]:
            print("Sources:")
            for i, src in enumerate(result["sources"], start=1):
                print(f"  [{i}] {src['source']} (page {src['page']}, score={src['score']:.3f})")
            print()


if __name__ == "__main__":
    main()
