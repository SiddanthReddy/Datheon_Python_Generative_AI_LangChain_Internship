"""ChromaDB vector store module with Google Gemini embeddings and similarity retrieval."""

import os
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.config import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_TOP_K,
    get_api_key,
)


def get_embedding_model(
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> Embeddings:
    """Initialize and return Google Gemini embeddings.
    
    Args:
        api_key: Optional Gemini API key. Defaults to environment config.
        model: Optional embedding model name. Defaults to config.
        
    Returns:
        GoogleGenerativeAIEmbeddings instance.
    """
    effective_api_key = api_key or get_api_key(required=True)
    effective_model = model or DEFAULT_EMBEDDING_MODEL

    return GoogleGenerativeAIEmbeddings(
        google_api_key=effective_api_key,
        model=effective_model,
    )


def vector_store_exists(persist_directory: Optional[str] = None) -> bool:
    """Check if a ChromaDB vector store has been created and persisted.
    
    Args:
        persist_directory: Directory path to check. Defaults to DEFAULT_CHROMA_DIR.
        
    Returns:
        True if the database files exist, False otherwise.
    """
    path = Path(persist_directory or DEFAULT_CHROMA_DIR)
    if not path.exists() or not path.is_dir():
        return False
    # Chroma creates chroma.sqlite3 when persisted
    sqlite_file = path / "chroma.sqlite3"
    return sqlite_file.exists() or any(path.iterdir())


def create_vector_store(
    documents: List[Document],
    embedding_function: Optional[Embeddings] = None,
    persist_directory: Optional[str] = None,
    collection_name: str = "document_rag",
) -> Chroma:
    """Create a new Chroma vector store from documents and persist it to disk.
    
    Args:
        documents: List of chunked Document objects.
        embedding_function: Embedding instance (defaults to Gemini embeddings).
        persist_directory: Directory path to persist vector database.
        collection_name: Name of the Chroma collection.
        
    Returns:
        Chroma vector store instance.
    """
    if not documents:
        raise ValueError("Cannot create a vector store from an empty list of documents.")

    emb = embedding_function or get_embedding_model()
    target_dir = persist_directory or DEFAULT_CHROMA_DIR
    os.makedirs(target_dir, exist_ok=True)

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=emb,
        persist_directory=target_dir,
        collection_name=collection_name,
    )
    return vector_store


def load_vector_store(
    embedding_function: Optional[Embeddings] = None,
    persist_directory: Optional[str] = None,
    collection_name: str = "document_rag",
) -> Chroma:
    """Load an existing persisted Chroma vector store.
    
    Args:
        embedding_function: Embedding instance (defaults to Gemini embeddings).
        persist_directory: Directory path of the persisted vector database.
        collection_name: Name of the Chroma collection.
        
    Returns:
        Chroma vector store instance.
        
    Raises:
        FileNotFoundError: If the persist directory does not exist or has not been initialized.
    """
    target_dir = persist_directory or DEFAULT_CHROMA_DIR
    if not vector_store_exists(target_dir):
        raise FileNotFoundError(
            f"No existing vector database found at '{target_dir}'. "
            "Please run indexing first using: python main.py --index"
        )

    emb = embedding_function or get_embedding_model()

    return Chroma(
        persist_directory=target_dir,
        embedding_function=emb,
        collection_name=collection_name,
    )


def get_retriever(
    vector_store: Chroma,
    k: Optional[int] = None,
):
    """Create a similarity retriever from a Chroma vector store.
    
    Args:
        vector_store: Chroma vector store instance.
        k: Number of relevant chunks to retrieve (defaults to config).
        
    Returns:
        Retriever object.
    """
    top_k = k if k is not None else DEFAULT_TOP_K
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
