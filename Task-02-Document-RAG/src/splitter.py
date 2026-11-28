"""Document text splitting module with configurable chunk size and overlap."""

from typing import List, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP


def get_text_splitter(
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> RecursiveCharacterTextSplitter:
    """Create a configured RecursiveCharacterTextSplitter instance.
    
    Args:
        chunk_size: Maximum characters per chunk (defaults to config).
        chunk_overlap: Number of characters to overlap between chunks (defaults to config).
        
    Returns:
        RecursiveCharacterTextSplitter instance.
    """
    effective_chunk_size = chunk_size if chunk_size is not None else DEFAULT_CHUNK_SIZE
    effective_chunk_overlap = chunk_overlap if chunk_overlap is not None else DEFAULT_CHUNK_OVERLAP

    if effective_chunk_overlap >= effective_chunk_size:
        raise ValueError(
            f"chunk_overlap ({effective_chunk_overlap}) must be less than chunk_size ({effective_chunk_size})"
        )

    return RecursiveCharacterTextSplitter(
        chunk_size=effective_chunk_size,
        chunk_overlap=effective_chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )


def split_documents(
    documents: List[Document],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Document]:
    """Split a list of documents into smaller chunks while preserving metadata.
    
    Args:
        documents: List of input Document objects.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Number of overlapping characters.
        
    Returns:
        List of chunked Document objects with preserved and enriched metadata.
    """
    if not documents:
        return []

    splitter = get_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)

    # Enrich metadata with chunk_id for better traceability
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    return chunks
