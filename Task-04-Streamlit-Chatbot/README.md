# Task 04 – Streamlit Chatbot

## Project overview

This folder implements a **Streamlit** web UI that lets users ask natural‑language questions about the company policy documents that were indexed in **Task‑02 – Document Q&A Assistant with RAG**. The chatbot re‑uses the existing ChromaDB vector store and the LangChain‑based RAG pipeline, so no duplicate embeddings or indexes are created.

**Python version:** 3.11

## Technologies

- `streamlit`
- `langchain`
- `chromadb`
- `google-genai`
- `python-dotenv`

## Reuse of Task‑02 RAG implementation

The chatbot reuses the Document RAG implementation from **Task‑02 – Document Q&A Assistant**. It loads the same ChromaDB vector store, so no new embeddings or indexes are created. The default ChromaDB directory is:

```
../Task-02-Document-RAG/chroma_db/
```
(Verified in `Task-04-Streamlit-Chatbot/src/chatbot.py` where `DEFAULT_CHROMA_DIR` is imported from Task‑02 config.)

## Features
- Clean, professional chat interface built with Streamlit.
- Conversation history stored in `st.session_state`.
- Loading spinner while the Gemini model generates an answer.
- Source citations (filename and page) displayed under every response.
- Sidebar with a brief description and a **Clear chat** button.
- Uses the same `.env` configuration (Gemini API key, optional `CHROMA_DB_PATH`).

## Folder structure
```
Task-04-Streamlit-Chatbot/
├─ app.py               # Streamlit entry point
├─ requirements.txt     # Python dependencies
├─ .gitignore           # Ignored files for this task
├─ .env.example         # Template for required environment variables
├─ src/
│   ├─ __init__.py
│   └─ chatbot.py       # Thin wrapper around Task‑02 RAG implementation
└─ tests/
    ├─ __init__.py
    └─ test_chatbot.py # Unit tests with mocked RAG responses
```

## Installation
```bash
# From the repository root
cd Task-04-Streamlit-Chatbot
python3 -m venv .venv   # Create an isolated virtual environment
source .venv/bin/activate
pip install -r requirements.txt
```

Copy the example environment file and fill in your Gemini API key:
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY (and optionally CHROMA_DB_PATH)
```
The default `CHROMA_DB_PATH` points to the vector store created by Task‑02, so you normally **do not** need to change it.

## Running the application
```bash
streamlit run app.py
```
The app will be served at `http://localhost:8501`. Open that URL in a browser, type a question in the input box at the bottom, and see the answer together with source citations.

## Example questions
- "What is the company's remote work policy?"
- "How many days of annual leave are provided?"
- "What is the equipment reimbursement limit?"

## Testing
Automated tests are located in `tests/`. They mock the RAG backend so no live Gemini calls are made.
```bash
pytest -q
```
All tests should pass (expected exit code 0).

## Troubleshooting
- **Missing API key** – ensure `GEMINI_API_KEY` is set in `.env`.
- **Vector store not found** – verify that Task‑02 indexing has been run and that the `CHROMA_DB_PATH` points to the correct directory.
- **Streamlit version** – the app uses `st.chat_message` and `st.chat_input` introduced in Streamlit 1.30. If you are on an older version, the fallback rendering will still work, but upgrade is recommended.
