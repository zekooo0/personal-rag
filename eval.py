import json
from dotenv import load_dotenv
from openai import OpenAI
from src.rag import answer_question, CHAT_MODEL
from src.vector_store import get_or_create_index

JUDGE_PROMPT = """You are an impartial RAG evaluator. Given a user question, the retrieved context chunks, and the assistant's answer, score the response on the RAG Triad from 0.0 to 1.0:
- context_relevance: Are the retrieved chunks actually relevant to answering the question?
- faithfulness: Is every claim in the answer strictly supported by the retrieved chunks (no outside knowledge or hallucinations)?
- answer_relevance: Does the answer directly and clearly address the user's question?

Return ONLY valid JSON with this exact shape:
{
  "context_relevance": 0.0,
  "faithfulness": 0.0,
  "answer_relevance": 0.0,
  "reason": "One concise sentence explaining the scores."
}"""

EVAL_QUESTIONS = [
    "Why does chunking matter in RAG?",
    "How do we reduce hallucinations and show citations?",
    "What is the capital of Mars according to my notes?",
]


def judge_rag_triad(question: str, sources: list[dict], answer: str, client: OpenAI) -> dict:
    context_text = "\n\n".join(
        f"[{i}] ({s['source']} p.{s['page']}): {s['text']}" for i, s in enumerate(sources, start=1)
    ) or "(No chunks retrieved)"

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {
                "role": "user",
                "content": f"Question: {question}\n\nRetrieved Context:\n{context_text}\n\nAssistant Answer:\n{answer}",
            },
        ],
    )
    return json.loads(response.choices[0].message.content)


def main():
    load_dotenv()
    client = OpenAI()
    index = get_or_create_index()

    print("=== RAG Triad Evaluation ===\n")
    totals = {"context_relevance": 0.0, "faithfulness": 0.0, "answer_relevance": 0.0}

    for q in EVAL_QUESTIONS:
        result = answer_question(q, use_reranker=True, index=index, client=client)
        scores = judge_rag_triad(q, result["sources"], result["answer"], client)

        for k in totals:
            totals[k] += float(scores[k])

        print(f"Q: {q}")
        print(f"A: {result['answer']}")
        print(
            f"Scores -> Context: {scores['context_relevance']:.2f} | "
            f"Faithfulness: {scores['faithfulness']:.2f} | "
            f"Answer: {scores['answer_relevance']:.2f}"
        )
        print(f"Judge  -> {scores['reason']}\n")

    n = len(EVAL_QUESTIONS)
    print("=== Averages ===")
    print(
        f"Context Relevance: {totals['context_relevance']/n:.2f} | "
        f"Faithfulness: {totals['faithfulness']/n:.2f} | "
        f"Answer Relevance: {totals['answer_relevance']/n:.2f}"
    )


if __name__ == "__main__":
    main()
