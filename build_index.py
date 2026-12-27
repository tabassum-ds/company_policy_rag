from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

DATA_PATH = Path("company_policy.txt")
CHROMA_PATH = Path("artifacts") / "chroma_db"
COLLECTION_NAME = "company_policy"


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def main():
    if not DATA_PATH.exists():
        print(f"File not found: {DATA_PATH}")
        return

    text = DATA_PATH.read_text(encoding="utf-8")
    chunks = chunk_text(text)

    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
    )

    ids = [f"chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": DATA_PATH.name} for _ in chunks]

    collection.upsert(
        documents=chunks,
        ids=ids,
        metadatas=metadatas,
    )
    print(f"Indexed {len(chunks)} chunks into ChromaDB at '{CHROMA_PATH}'.")


if __name__ == "__main__":
    main()