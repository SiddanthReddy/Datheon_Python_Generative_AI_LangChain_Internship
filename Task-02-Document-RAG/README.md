# Task 02 – Document Retrieval-Augmented Generation (RAG)

A production‑grade **Document Q&A Assistant** powered by LangChain, Google Gemini, and ChromaDB.

This application allows users to ask questions against a corpus of PDF and TXT documents. Answers are strictly grounded in the retrieved document context, cite exact source filenames and page numbers, and explicitly refuse to hallucinate when answers are unavailable in the source corpus.

## Python version

Python 3.11

## Technologies

- `langchain`
- `chromadb`
- `google-genai`
- `python-dotenv`

---

## 1. System Architecture

The pipeline consists of two primary stages: **Ingestion & Indexing** and **Retrieval & Generation**.

```
[ Documents (.pdf, .txt) ]
          │
          ▼
   src/loader.py (PyPDF / TextLoader)
          │ Preserves: filename, page, file_path
          ▼
   src/splitter.py (RecursiveCharacterTextSplitter)
          │ Chunks text with overlap & metadata
          ▼
   src/vector_store.py (GoogleGenerativeAIEmbeddings)
          │ Embedding Model: **gemini-embedding-2**
          ▼
   [ ChromaDB Local Vector Store (chroma_db/) ]
          │
          │ User Query
          ▼
   [ ChromaDB Similarity Retriever ] (Top‑k Chunks)
          │
          ▼
   src/rag_chain.py (Prompt + ChatGoogleGenerativeAI)
          │ Model: **gemini-3.8-flash** (default, configurable via .env)
          ▼
   [ Grounded Answer with Source Citations ]
```

---

## 2. Directory Structure

```
Task-02-Document-RAG/
├── .env.example              # Template for API keys and model names
├── .gitignore                # Ignores .venv, .env, chroma_db/, caches
├── requirements.txt          # Reproducible Python dependencies
├── README.md                 # Complete documentation and usage guide
├── main.py                   # Command‑line interface (CLI)
├── sample_docs/              # Fictional corporate documents for testing
│   ├── sample_policy.txt     # Remote Work & Data Protection Policy
│   └── sample_handbook.pdf   # 3‑page Employee Benefits & Travel Handbook
├── src/
│   ├── __init__.py
│   ├── config.py             # Configuration and environment management
│   ├── loader.py             # PDF & TXT document loader with page tracking
│   ├── splitter.py           # Configurable recursive chunking
│   ├── vector_store.py       # ChromaDB persistence and retrieval
│   └── rag_chain.py          # Grounded RAG chain & citation formatter
└── tests/
    ├── __init__.py
    ├── test_loader.py        # Offline loader tests (PDF, TXT, errors)
    ├── test_splitter.py      # Offline splitter and chunking tests
    └── test_rag_chain.py     # Offline RAG & retrieval tests (Fake LLM/Embeddings)
```

---

## 3. Installation & Setup

### Prerequisites
* Python **3.11+**
* Gemini API Key ([Google AI Studio](https://aistudio.google.com/))

### Setup Virtual Environment
```bash
cd Task-02-Document-RAG

# Create virtual environment
python3.11 -m venv .venv

# Activate virtual environment
# On macOS/Linux:
source .venv/bin/activate
# On Windows:
# .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Environment Configuration
Copy `.env.example` to `.env` and set your Gemini API key:
```bash
cp .env.example .env
```
Edit `.env` (or export variables) to customise:
```ini
# Google Gemini API Key
GEMINI_API_KEY=your_gemini_api_key_here

# Model identifiers (defaults shown)
GEMINI_CHAT_MODEL=gemini-3.8-flash          # Gemini chat model
GEMINI_EMBEDDING_MODEL=gemini-embedding-2   # Gemini embedding model

# Chunking options (optional)
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

---

## 4. Usage Instructions

The CLI supports indexing, single‑question querying, and continuous interactive conversation.

### 1. Ingest & Index Documents
Process all documents in `sample_docs/` and build the local Chroma vector database:
```bash
python main.py --index
```
*Output (example):*
```
============================================================
DOCUMENT INGESTION & INDEXING
============================================================
[*] Scanning documents from: .../sample_docs
[+] Loaded 4 document pages/sections.
    - sample_handbook.pdf (Page 1)
    - sample_handbook.pdf (Page 2)
    - sample_handbook.pdf (Page 3)
    - sample_policy.txt (Page 1)
[*] Chunking documents with RecursiveCharacterTextSplitter...
[+] Created 14 total text chunks.
[*] Generating Gemini embeddings and writing to ChromaDB at: .../chroma_db...
[SUCCESS] Indexing complete! Documents are ready for Q&A.
```

### 2. Ask a Single Question
Query the indexed documents directly from the command line:
```bash
python main.py --query "What is the 401(k) company match?"
```
*Sample Output:*
```
============================================================
Question: What is the 401(k) company match?

Answer:
Datheon provides a 401(k) retirement plan with an immediate company match of 100% on the first 6% of base salary contributions, with all company contributions 100% vested from day one.

Sources:
  - sample_handbook.pdf (Page 2)
============================================================
```

### 3. Interactive Q&A Mode
Run a multi‑turn session to ask multiple questions:
```bash
python main.py --interactive
```
*Session example:*
```
============================================================
DOCUMENT Q&A ASSISTANT (INTERACTIVE MODE)
Ask any question regarding the indexed documents.
Type 'exit', 'quit', or 'q' to end the session.
============================================================

Question > What is the annual home office stipend?
------------------------------------------------------------
Question: What is the annual home office stipend?

Answer:
Employees receive an annual recurring stipend of $500 every calendar year for peripherals, maintenance, and high‑speed internet reimbursement.

Sources:
  - sample_policy.txt (Page 1)
------------------------------------------------------------

Question > What is the policy for traveling to Mars?
------------------------------------------------------------
Question: What is the policy for traveling to Mars?

Answer:
I cannot find the answer to this question in the provided documents.

Sources: None
------------------------------------------------------------

Question > exit
Exiting Document Q&A Assistant. Goodbye!
```

---

## 5. Offline Testing Suite

All unit tests run **100 % offline**—no API keys or internet access required. They use `FakeEmbeddings` and `FakeListLLM` together with an in‑memory Chroma store.

Run all tests:
```bash
pytest tests/ -v
```

### Test Coverage
* `tests/test_loader.py` – PDF/TXT loading, empty files, unsupported formats, directory scanning.
* `tests/test_splitter.py` – Chunk size limits, overlap behaviour, metadata preservation.
* `tests/test_rag_chain.py` – Offline vector store, retrieval, grounded LLM output, source citation formatting, fallback handling.

---

## 6. Security & Git Hygiene

* **No hard‑coded keys** – API keys are read only from `.env` via `python‑dotenv`.
* **Ignored files** – `.gitignore` excludes:
  - `.env`
  - `.venv/`
  - `chroma_db/`
  - `__pycache__/`
  - `.pytest_cache/`
* **Environment‑only configuration** – Model identifiers can be overridden via `GEMINI_CHAT_MODEL` and `GEMINI_EMBEDDING_MODEL` without code changes.

---

## 7. Troubleshooting

*If you see `I cannot find the answer…` messages*: the query terms are not present in the indexed corpus.
*If the CLI reports a missing vector store*: run `python main.py --index` first.
*If you receive an import error*: ensure the virtual environment is activated and dependencies are installed (`pip install -r requirements.txt`).

---

Enjoy building and extending your Document Q&A Assistant! 🎉
