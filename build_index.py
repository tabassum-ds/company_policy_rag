from pathlib import Path
import pickle
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer

POLICY_FILE = Path("company_policy.txt")
ARTIFACTS_DIR = Path("artifacts")
INDEX_PATH = ARTIFACTS_DIR / "rag_index.pkl"


def main():
    loader = TextLoader(str(POLICY_FILE), encoding="utf-8")
    docs = loader.load()
    for doc in docs:
        doc.metadata["source"] = POLICY_FILE.name

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=250,
        chunk_overlap=40,
    )
    chunks = splitter.split_documents(docs)

    chunk_texts = [c.page_content for c in chunks]
    chunk_sources = [c.metadata.get("source", POLICY_FILE.name) for c in chunks]

    vectorizer = TfidfVectorizer()
    doc_matrix = vectorizer.fit_transform(chunk_texts).toarray()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "chunk_texts": chunk_texts,
        "chunk_sources": chunk_sources,
        "vectorizer": vectorizer,
        "doc_matrix": doc_matrix,
    }

    with open(INDEX_PATH, "wb") as f:
        pickle.dump(payload, f)

    print(f"Loaded '{POLICY_FILE.name}'.")
    print(f"Created {len(chunks)} chunks.")
    print(f"Saved index to '{INDEX_PATH}'.")


if __name__ == "__main__":
    main()