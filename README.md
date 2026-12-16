# RAG Question Answering System

A modular, lightweight Retrieval-Augmented Generation (RAG) pipeline built in Python to answer questions directly from company policy documents.

## Project Structure

```text
rag_project/
├── company_policy.txt   # Sample source knowledge base document
├── ingest.py            # Document loading and text chunking logic
├── build_index.py       # Builds and saves the vector/TF-IDF index into artifacts/
├── query.py             # Retrieves the single best matching answer for user queries
├── requirements.txt     # Required Python packages
├── .gitignore           # Excludes local environment files and generated artifacts
└── README.md            # Project documentation
```

## Features

- **Modular Pipeline:** Separates document ingestion (`ingest.py`), index creation (`build_index.py`), and querying (`query.py`).
- **Clean Output:** `query.py` returns only the single most relevant answer without cluttering the terminal with similarity scores or multiple raw chunks.
- **Fallback Handling:** Gracefully handles out-of-scope questions when no sufficiently relevant match is found (`score < 0.15`).

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd rag_project
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Build the index** (run once, or whenever `company_policy.txt` is updated):
   ```bash
   python build_index.py
   ```
   This generates the `artifacts/rag_index.pkl` index file locally.

2. **Ask questions:**
   ```bash
   python query.py
   ```
   Enter your question when prompted to receive the best matching answer from the policy document.
