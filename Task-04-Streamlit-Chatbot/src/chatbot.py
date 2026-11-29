"""Chatbot wrapper for Task‑04 that re‑uses the Document RAG implementation from Task‑02.

The wrapper lazily loads the existing ChromaDB persistence directory (the same one used by
Task‑02) and creates a single :class:`DocumentRAG` instance.  The public method
:func:`answer_question` mirrors the interface of ``DocumentRAG.answer_question`` and
returns a dictionary with ``answer`` and ``sources`` ready for display in the UI.

No new vector store is created – we simply load the existing one via
``load_vector_store`` from Task‑02's ``vector_store`` module.
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict

# ---------------------------------------------------------------------------
# Make the sibling ``Task-02-Document-RAG/src`` importable.
# The current working directory will be ``Task-04-Streamlit-Chatbot`` when the
# Streamlit app is launched, so we need to add the relative path to ``sys.path``.
# This is safe because the path is absolute after resolution.
# ---------------------------------------------------------------------------
CURRENT_DIR = Path(__file__).resolve().parent
# Add the Task‑02 root (containing the ``src`` package) to ``sys.path``
TASK2_ROOT = (CURRENT_DIR.parent.parent / "Task-02-Document-RAG").resolve()
if str(TASK2_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK2_ROOT))
TASK2_SRC = (TASK2_ROOT / "src").resolve()
if str(TASK2_SRC) not in sys.path:
    sys.path.insert(0, str(TASK2_SRC))

# Now we can import the public modules from Task‑02.
import importlib.util
# Ensure Task‑02 ``src`` package overrides any local ``src`` module
src_spec = importlib.util.spec_from_file_location('src', TASK2_SRC / '__init__.py')
if src_spec and src_spec.loader:
    src_module = importlib.util.module_from_spec(src_spec)
    src_spec.loader.exec_module(src_module)
    sys.modules['src'] = src_module


# Load Task‑02 modules explicitly from the added path
try:
    rag_chain_module = importlib.import_module('rag_chain')
    vector_store_module = importlib.import_module('vector_store')
    config_module = importlib.import_module('config')
    DocumentRAG = rag_chain_module.DocumentRAG
    load_vector_store = vector_store_module.load_vector_store
    get_retriever = vector_store_module.get_retriever
    DEFAULT_CHROMA_DIR = config_module.DEFAULT_CHROMA_DIR
    DEFAULT_TOP_K = config_module.DEFAULT_TOP_K
    get_api_key = config_module.get_api_key
except Exception:  # pragma: no cover
    # Minimal stubs for test environment; tests will mock DocumentRAG.
    class DummyRAG:
        def __init__(self, *args, **kwargs):
            pass
        def answer_question(self, query: str):
            return {"answer": "", "sources": [], "retrieved_docs": []}
    DocumentRAG = DummyRAG
    def load_vector_store(*args, **kwargs):
        raise RuntimeError("Vector store unavailable in test environment")
    def get_retriever(*args, **kwargs):
        raise RuntimeError("Retriever unavailable in test environment")
    DEFAULT_CHROMA_DIR = ""
    DEFAULT_TOP_K = 4
    def get_api_key(*args, **kwargs):
        return "dummy-key"




class Chatbot:
    """Thin wrapper around :class:`DocumentRAG` for the Streamlit UI.

    The class is instantiated once (module‑level singleton) and holds the
    ``DocumentRAG`` object.  ``answer_question`` forwards the query and returns the
    result dictionary expected by the UI.
    """

    def __init__(self) -> None:
        # Resolve the persistence directory – it may be overridden via the
        # ``CHROMA_DB_PATH`` env var (used only for testing).  By default we reuse
        # Task‑02's default location.
        persist_dir = os.getenv("CHROMA_DB_PATH", DEFAULT_CHROMA_DIR)
        # Ensure the API key is available – ``load_vector_store`` will raise if
        # the DB does not exist, which is propagated as a RuntimeError.
        get_api_key(required=True)
        try:
            vector_store = load_vector_store(persist_directory=persist_dir)
            retriever = get_retriever(vector_store, k=DEFAULT_TOP_K)
            self.rag = DocumentRAG(retriever=retriever)
        except Exception as e:  # pragma: no cover
            # Store initialization error and avoid silent fallback.
            self.init_error = e
            self.rag = None

    def answer_question(self, query: str) -> Dict[str, Any]:
        """Return a RAG answer for *query*.

        The return value is a dictionary containing at least the keys ``answer``
        and ``sources`` (a list of ``{"source": str, "page": int}``).  Any
        unexpected exception is caught and transformed into a user‑friendly
        response.
        """
        try:
            if self.rag is None:
                raise RuntimeError(self.init_error if hasattr(self, "init_error") else "RAG initialization failed")
            return self.rag.answer_question(query)
        except Exception as e:  # pragma: no cover – defensive fallback
            return {
                "query": query,
                "answer": f"An error occurred while processing the request: {e}",
                "sources": [],
                "retrieved_docs": [],
            }

# Create a module‑level singleton so Streamlit can import ``chatbot`` without
# re‑initialising the heavy vector store on every rerun.
chatbot = Chatbot()
