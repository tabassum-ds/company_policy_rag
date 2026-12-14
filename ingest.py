import numpy as np
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

loader = TextLoader("company_policy.txt", encoding="utf-8")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=40,
)
chunks = splitter.split_documents(docs)

chunk_texts = [c.page_content for c in chunks]
vectorizer = TfidfVectorizer()
doc_matrix = vectorizer.fit_transform(chunk_texts).toarray()

def retrieve_top_k(query, k=3):
    query_vec = vectorizer.transform([query]).toarray()
    scores = cosine_similarity(query_vec, doc_matrix)[0]
    top_indices = np.argsort(scores)[::-1][:k]
    return [(chunks[i].page_content.strip(), float(scores[i])) for i in top_indices]

query = "What are the rules for expense reimbursement and receipts?"
results = retrieve_top_k(query, k=3)

print(f"Total chunks: {len(chunks)}")
print(f"\nQuery: {query}\n")
for rank, (text, score) in enumerate(results, start=1):
    print(f"--- Rank {rank} (Score: {score:.4f}) ---")
    print(text)
    print()

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


def generate_policy_answer(query: str, top_k: int = 3) -> str:
    top_chunks = retrieve_top_k(query, k=top_k)

    if not top_chunks or top_chunks[0][1] < 0.05:
        return "The provided company policy document does not contain information to answer this question."

    context_blocks = []
    for idx, (chunk, score) in enumerate(top_chunks, start=1):
        context_blocks.append(f"[Source {idx} | Similarity: {score:.2f}]\n{chunk}")
    context_text = "\n\n".join(context_blocks)

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    prompt = f"""Answer the user's question using ONLY the policy context below.
If the answer is not clearly stated in the context, reply exactly:
"The provided company policy document does not contain information to answer this question."
Include inline citations like [Source 1] for factual claims and list the used sources at the end.
Only include a source in "Sources:" if you actually used facts from it in your answer.

Context:
{context_text}

Question:
{query}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            system_instruction="You are a concise, accurate company policy assistant grounded strictly in provided context.",
        ),
    )
    return response.text


if __name__ == "__main__":
    print("Company Policy RAG Assistant ready. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            user_query = input("Ask a policy question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not user_query:
            continue

        if user_query.lower() in {"exit", "quit"}:
            print("Exiting.")
            break

        answer = generate_policy_answer(user_query)
        print("\n--- Answer ---")
        print(answer)
        print("--------------\n")


