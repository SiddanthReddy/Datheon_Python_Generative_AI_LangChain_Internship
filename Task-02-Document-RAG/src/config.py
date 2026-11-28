"""Configuration module for Document RAG Assistant."""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Model configurations (updated to current Gemini identifiers)
# Users can override these via environment variables GEMINI_CHAT_MODEL and GEMINI_EMBEDDING_MODEL.
DEFAULT_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash")
DEFAULT_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")

# Chunking configurations
DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Vector database and storage configurations
DEFAULT_CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", str(BASE_DIR / "chroma_db"))
DEFAULT_DOCS_DIR = os.getenv("DOCS_DIR", str(BASE_DIR / "sample_docs"))
DEFAULT_TOP_K = int(os.getenv("TOP_K", "4"))


def get_api_key(required: bool = True) -> Optional[str]:
    """Retrieve the Gemini API key from environment variables.
    
    Checks GEMINI_API_KEY first, followed by GOOGLE_API_KEY.
    
    Args:
        required: If True, raises a ValueError when no key is found.
                  If False, returns None when missing.
                  
    Returns:
        The API key string or None.
        
    Raises:
        ValueError: If required is True and no API key is configured.
    """
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key and required:
        raise ValueError(
            "Gemini API key not found. Please set GEMINI_API_KEY in your .env file "
            "or export it as an environment variable."
        )
    return key
