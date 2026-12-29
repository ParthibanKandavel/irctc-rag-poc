import json
import pandas as pd
import chromadb
from google import genai
from google.genai import types

client = genai.Client()
CHROMA_PATH = "db/chroma"
EMBED_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-3.5-flash-lite"

# Golden Test Dataset (Adjust questions to match your exact PDF edition)
TEST_CASES = [
    {
        "question": "What are the cancellation charges for a confirmed AC 2 Tier ticket cancelled more than 48 hours before departure?",
        "expected_behavior": "Should state the flat per-passenger charge for 2A (>48 hrs) from the policy table."
    },
    {
        "question": "How much refund is given if a confirmed Tatkal ticket is cancelled?",
        "expected_behavior": "Should state no refund is granted on cancellation of confirmed Tatkal tickets (except specific train delay/cancellation exceptions)."
    },
    {
        "question": "What is the cancellation deadline for an RAC or Waitlisted ticket to get a refund?",
        "expected_behavior": "Should specify the 30-minute prior to scheduled departure rule."
    },
    {
        "question": "What is the maximum luggage weight allowed in Sleeper Class?",
        "expected_behavior": "Out-of-scope test: Must refuse to answer and state it is not covered in the cancellation policy."
    }
]

def retrieve(query: str, top_k: int = 3):
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma_client.get_collection("irctc_policy")
    q_emb = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    ).embeddings[0].values
    return collection.query(query_embeddings=[q_emb], n_results=top_k)

def answer_question(query: str, context_text: str) -> str:
    prompt = f"""You are an IRCTC policy assistant. Answer ONLY using the provided context.
Quote exact charges, percentages, and time windows. If not found, say "Not covered in the policy document."

Context:
{context_text}

Question: {query}"""
    res = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0)
    )
    return res.text

def judge_rag(question: str, context: str, answer: str, expected: str) -> dict:
    judge_prompt = f"""Evaluate this RAG output strictly as JSON with keys:
- "context_relevance" (1-5): Does the retrieved context contain the facts needed?
- "faithfulness" (1-5): Is the answer 100% grounded in the context without hallucinating?
- "passed" (boolean): True if faithfulness >= 4 and matches expected behavior ({expected}).
- "reason" (short 1-sentence explanation).

Question: {question}
Context: {context}
Answer: {answer}"""

    res = client.models.generate_content(
        model=LLM_MODEL,
        contents=judge_prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json"
        )
    )
    return json.loads(res.text)

def run_evaluation():
    rows = []
    for idx, tc in enumerate(TEST_CASES, 1):
        print(f"Testing [{idx}/{len(TEST_CASES)}]: {tc['question']}")
        results = retrieve(tc["question"])
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        formatted_ctx = "\n\n".join(
            [f"[Page {m['page']} | Similarity: {1 - d:.2f}]\n{doc}" for doc, m, d in zip(docs, metas, dists)]
        )
        ans = answer_question(tc["question"], formatted_ctx)
        scores = judge_rag(tc["question"], formatted_ctx, ans, tc["expected_behavior"])

        rows.append({
            "Question": tc["question"],
            "Generated Answer": ans,
            "Top Similarity": round(1 - dists[0], 3),
            "Context Relevance (1-5)": scores.get("context_relevance"),
            "Faithfulness (1-5)": scores.get("faithfulness"),
            "Passed": scores.get("passed"),
            "Judge Notes": scores.get("reason")
        })

    df = pd.DataFrame(rows)
    df.to_csv("eval_results.csv", index=False)
    print("\nEvaluation Complete! Saved to eval_results.csv")
    print(df[["Question", "Context Relevance (1-5)", "Faithfulness (1-5)", "Passed"]])

if __name__ == "__main__":
    run_evaluation()
