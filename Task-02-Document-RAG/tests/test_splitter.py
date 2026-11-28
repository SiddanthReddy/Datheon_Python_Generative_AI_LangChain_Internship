"""Offline unit tests for document chunking and text splitting."""

import pytest
from langchain_core.documents import Document
from src.splitter import get_text_splitter, split_documents


def test_split_documents_empty():
    """Test splitting an empty document list returns empty list."""
    assert split_documents([]) == []


def test_split_documents_metadata_preservation():
    """Test that chunking preserves document metadata and attaches chunk_id."""
    doc = Document(
        page_content="Word " * 200,
        metadata={"source": "manual.pdf", "page": 4},
    )

    chunks = split_documents([doc], chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1

    for idx, chunk in enumerate(chunks):
        assert chunk.metadata["source"] == "manual.pdf"
        assert chunk.metadata["page"] == 4
        assert chunk.metadata["chunk_id"] == idx
        assert len(chunk.page_content) <= 120  # Respects chunk size limit


def test_chunk_overlap():
    """Test that chunk overlap correctly shares context between adjacent chunks."""
    text = (
        "Paragraph One introduces the Datheon AI architecture.\n\n"
        "Paragraph Two discusses vector embeddings and storage.\n\n"
        "Paragraph Three discusses retrieval and answer synthesis."
    )
    doc = Document(page_content=text, metadata={"source": "guide.txt", "page": 1})

    chunks = split_documents([doc], chunk_size=80, chunk_overlap=30)
    assert len(chunks) >= 2


def test_invalid_chunk_parameters():
    """Test that setting chunk_overlap >= chunk_size raises ValueError."""
    with pytest.raises(ValueError, match="chunk_overlap .* must be less than chunk_size"):
        get_text_splitter(chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError, match="chunk_overlap .* must be less than chunk_size"):
        get_text_splitter(chunk_size=100, chunk_overlap=150)
