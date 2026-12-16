from pathlib import Path
import pickle
import numpy as np

INDEX_PATH = Path("artifacts") / "rag_index.pkl"


def search_index(query: str, top_k: int = 3, min_score: float = 0.05) -> list[dict]:
    with open(INDEX_PATH, "rb") as f:
        data = pickle.load(f)

    chunk_texts = data["chunk_texts"]
    chunk_sources = data["chunk_sources"]
    vectorizer = data["vectorizer"]
    doc_matrix = data["doc_matrix"]

    query_vec = vectorizer.transform([query]).toarray()[0]
    doc_norms = np.linalg.norm(doc_matrix, axis=1)
    query_norm = np.linalg.norm(query_vec)

    if query_norm == 0:
        return []

    scores = (doc_matrix @ query_vec) / (doc_norms * query_norm + 1e-10)
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        score = float(scores[idx])
        if score >= min_score:
            results.append({
                "score": score,
                "source": chunk_sources[idx],
                "text": chunk_texts[idx].strip(),
            })
    return results


def build_answer(question: str, matches: list[dict]) -> str:
    if not matches:
        return "No relevant information found in the policy document."

    best_match = matches[0]
    if best_match["score"] < 0.15:
        return "No sufficiently relevant information found in the policy document."

    return best_match["text"]


def main():
    if not INDEX_PATH.exists():
        print(f"Index not found at '{INDEX_PATH}'. Run build_index.py first.")
        return

    question = input("Ask a question about the policy: ").strip()
    if not question:
        print("Empty question.")
        return

    matches = search_index(question, top_k=3)
    answer = build_answer(question, matches)

    print("\n=== Answer ===")
    print(answer)


if __name__ == "__main__":
    main()