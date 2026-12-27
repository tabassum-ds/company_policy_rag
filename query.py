import os
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from google import genai

load_dotenv()

CHROMA_PATH = Path("artifacts") / "chroma_db"
COLLECTION_NAME = "company_policy"

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Please add it to your .env file.")

genai_client = genai.Client(api_key=api_key)

ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=ef,
)


def search_index(query: str, top_k: int = 3) -> list[dict]:
    results = collection.query(
        query_texts=[query],
        n_results=top_k,
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    matches = []
    for doc, meta, dist in zip(docs, metas, distances):
        matches.append({
            "text": doc.strip(),
            "source": (meta or {}).get("source", "unknown"),
            "distance": float(dist),
        })
    return matches


def build_answer(question: str, matches: list[dict]) -> str:
    if not matches:
        return "No relevant information found in the policy documents."

    if matches[0]["distance"] > 1.5:
        return "No sufficiently relevant information found in the policy documents."

    context = "\n\n".join(
        f"[{m['source']} | distance={m['distance']:.2f}]\n{m['text']}"
        for m in matches
    )

    prompt = f"""You are a helpful company policy assistant.
Answer the user's question strictly using ONLY the policy context provided below.
If the answer cannot be found in the context, reply: "Not found in the policy documents."
Answer in the same language as the user's question.

Context:
{context}

Question: {question}
Answer:"""

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    response = genai_client.models.generate_content(
        model=model_name,
        contents=prompt,
    )
    return (response.text or "").strip()


def main():
    if not CHROMA_PATH.exists():
        print(f"ChromaDB index not found at '{CHROMA_PATH}'. Run build_index.py first.")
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