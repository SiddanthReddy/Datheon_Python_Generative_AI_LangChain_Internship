# Datheon Python Generative AI LangChain Internship

Welcome to the **Datheon Python Generative AI LangChain Internship** repository. This repository contains three independent tasks that showcase building generative AI applications using LangChain.

## Task Summaries

- **Task 1 – Invoice Extractor** – Extract structured data from PDF invoices. See the [Task‑01 README](Task-01-Invoice-Extractor/README.md).
- **Task 2 – Document Retrieval‑Augmented Generation (RAG)** – Implement a RAG pipeline over a document corpus. See the [Task‑02 README](Task-02-Document-RAG/README.md).
- **Task 4 – Streamlit Chatbot** – Develop an interactive chatbot UI with Streamlit that re‑uses the Task‑02 RAG implementation. See the [Task‑04 README](Task-04-Streamlit-Chatbot/README.md).

## Technologies

| Task | Technologies |
|------|--------------|
| Task 1 | `google-genai`, `pydantic`, `python-dotenv` |
| Task 2 | `langchain`, `chromadb`, `google-genai`, `python-dotenv` |
| Task 4 | `streamlit`, `langchain`, `chromadb`, `google-genai`, `python-dotenv` |

## Python Versions

| Task | Python Version |
|------|----------------|
| Task 1 | 3.9 |
| Task 2 | 3.11 |
| Task 4 | 3.11 |

## Repository Structure

```
Datheon_Python_Generative_AI_LangChain_Internship/
├─ README.md                 # This file
├─ .gitignore                # Python‑specific ignore rules
├─ Task-01-Invoice-Extractor/
│  └─ README.md
├─ Task-02-Document-RAG/
│  └─ README.md
├─ Task-04-Streamlit-Chatbot/
│  └─ README.md
```

## Quick‑Start

Each task has its own virtual environment and `requirements.txt`. Follow the steps below for any task you wish to run:

1. **Navigate to the task directory**
2. **Create and activate a virtual environment**
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate   # macOS/Linux
   # .venv\Scripts\activate   # Windows
   ```
3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY (do NOT commit this file)
   ```

## Run Commands

- **Task 1**: `cd Task-01-Invoice-Extractor && .venv/bin/python main.py`
- **Task 2**: `cd Task-02-Document-RAG && .venv/bin/python main.py --interactive`
- **Task 4**: `cd Task-04-Streamlit-Chatbot && .venv/bin/streamlit run app.py`

## Environment Configuration

All tasks read configuration from a `.env` file (generated from `.env.example`). At a minimum set:
```
GEMINI_API_KEY=your_gemini_api_key_here
```
Additional optional variables (model names, chunk size, etc.) are documented in each task’s README.

*Do not expose your API key in any source file or commit it to the repository.*
