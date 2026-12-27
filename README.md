# **Company Policy RAG Question Answering System**

A modular, local CLI-based **Retrieval-Augmented Generation (RAG)** pipeline built in Python to answer questions strictly from company policy documents with reliable grounding and hallucination control.

## **Why This Is a True RAG Pipeline**

Unlike basic keyword search or legacy TF-IDF lookup scripts (which only return raw matching text snippets), this system implements the complete **Retrieve-Augment-Generate** architecture:

1. **Retrieve (Semantic Search):** Converts document chunks and user queries into dense vector embeddings using `all-MiniLM-L6-v2` and stores/searches them locally in **ChromaDB**. This allows the system to understand intent and meaning rather than relying solely on exact word matches.
2. **Augment (Context Grounding):** Fetches the most relevant policy chunks from ChromaDB and injects them into a structured prompt as the sole source of truth.
3. **Generate (Controlled Synthesis):** Uses the **Google Gemini API** to read the retrieved context and synthesize a clear, accurate answer strictly derived from the policy text.

## **Key Highlights**

- **Strict Grounding & Hallucination Control:** Verified with both positive and negative testing. When a query falls outside the indexed policy document, the system explicitly responds with `"Not found in the policy documents."` instead of fabricating an answer.
- **Modular Architecture:** Cleanly separates document ingestion (`ingest.py`), embedding/vector indexing (`build_index.py`), and retrieval/generation (`query.py`).
- **Lightweight & Local-First:** Designed to run efficiently on standard local hardware without heavy background loops, web servers, or unnecessary infrastructure overhead.
- **Privacy & Repository Hygiene:** Excludes sensitive credentials (`.env`) and generated local vector databases (`artifacts/`) via `.gitignore`.

## **Tech Stack**

- **Language:** Python
- **Vector Database:** ChromaDB (local persistent storage)
- **Embedding Model:** `all-MiniLM-L6-v2` (Sentence-Transformers)
- **LLM Generation:** Google Gemini API
- **Interface:** Command-Line Interface (CLI)

## **Project Structure**

```text
company_policy_rag/
├── company_policy.txt   # Sample source knowledge base document
├── ingest.py            # Document loading and text chunking logic
├── build_index.py       # Generates embeddings and stores them in ChromaDB (artifacts/)
├── query.py             # Retrieves relevant context and generates grounded answers via Gemini
├── requirements.txt     # Required Python packages
├── .gitignore           # Excludes local environment files, caches, and generated artifacts
└── README.md            # Project documentation
```

## **Setup & Installation**

1. Clone the repository:
   ```bash
   git clone <your-repository-url>
   cd company_policy_rag
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure your Gemini API key in a local `.env` file (excluded by `.gitignore`) or as an environment variable:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
   *(PowerShell example: `$env:GEMINI_API_KEY="your_api_key_here"`)*

## **Usage**

1. Build the local ChromaDB vector index:
   ```bash
   py build_index.py
   ```

2. Run a policy query from the terminal:
   ```bash
   py query.py
   ```

## **Validation Examples**

- **In-scope query:** `what is the exact annual leave allowance in the policy?`  
  **Output:** `Full-time employees receive 15 days of paid annual leave per calendar year.`
- **Out-of-scope query (Negative Test):** `What is the notice period for resignation?` *(when absent from the document)*  
  **Output:** `Not found in the policy documents.`

## **Current Scope & Intentional Trade-offs**

- **English-only CLI Q&A:** Cross-lingual support and a FastAPI web layer are intentionally kept out of scope to prioritize system reliability, simplicity, and low local resource usage.
- **Single-shot execution:** `query.py` runs on demand per query rather than keeping persistent background processes active.