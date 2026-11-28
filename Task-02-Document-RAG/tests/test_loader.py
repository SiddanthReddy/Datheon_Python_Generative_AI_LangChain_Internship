"""Offline unit tests for document loading (PDF and TXT)."""

import pytest
from pathlib import Path
from src.loader import (
    load_document,
    load_directory,
    load_pdf,
    load_txt,
)


@pytest.fixture
def temp_docs_dir(tmp_path):
    """Create a temporary directory with test files."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    # 1. Valid TXT
    txt_file = docs_dir / "test_notes.txt"
    txt_file.write_text("This is a test note about Datheon AI workflows.\nSecond line.", encoding="utf-8")

    # 2. Empty TXT
    empty_txt = docs_dir / "empty.txt"
    empty_txt.write_text("   \n  \n", encoding="utf-8")

    # 3. Unsupported file
    csv_file = docs_dir / "data.csv"
    csv_file.write_text("id,name\n1,Alpha", encoding="utf-8")

    # 4. Hidden file
    hidden_file = docs_dir / ".hidden.txt"
    hidden_file.write_text("Hidden content", encoding="utf-8")

    return docs_dir


def test_load_txt_valid(temp_docs_dir):
    """Test loading a non-empty text file."""
    txt_path = temp_docs_dir / "test_notes.txt"
    docs = load_txt(txt_path)
    assert len(docs) == 1
    assert "Datheon AI workflows" in docs[0].page_content
    assert docs[0].metadata["source"] == "test_notes.txt"
    assert docs[0].metadata["page"] == 1
    assert "file_path" in docs[0].metadata


def test_load_txt_empty(temp_docs_dir):
    """Test that an empty/whitespace-only text file returns an empty list."""
    empty_path = temp_docs_dir / "empty.txt"
    docs = load_txt(empty_path)
    assert docs == []


def test_load_pdf_from_sample_docs():
    """Test loading the multi-page sample_handbook.pdf."""
    pdf_path = Path(__file__).resolve().parent.parent / "sample_docs" / "sample_handbook.pdf"
    assert pdf_path.exists(), "sample_handbook.pdf should exist in sample_docs"

    docs = load_pdf(pdf_path)
    assert len(docs) == 3
    # Check page numbers
    assert docs[0].metadata["page"] == 1
    assert docs[1].metadata["page"] == 2
    assert docs[2].metadata["page"] == 3

    # Check source metadata
    for d in docs:
        assert d.metadata["source"] == "sample_handbook.pdf"

    # Check contents
    assert "Organizational Culture" in docs[0].page_content
    assert "Comprehensive Benefits" in docs[1].page_content
    assert "Business Travel" in docs[2].page_content


def test_load_document_dispatch(temp_docs_dir):
    """Test load_document dispatches appropriately and raises for unsupported extensions."""
    txt_path = temp_docs_dir / "test_notes.txt"
    docs = load_document(txt_path)
    assert len(docs) == 1

    # Unsupported format
    csv_path = temp_docs_dir / "data.csv"
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_document(csv_path)

    # Missing file
    with pytest.raises(FileNotFoundError):
        load_document(temp_docs_dir / "non_existent.txt")


def test_load_directory(temp_docs_dir):
    """Test loading a directory filters supported files and skips hidden/unsupported."""
    docs = load_directory(temp_docs_dir)
    # Only test_notes.txt should be loaded (empty.txt has no content, .csv is unsupported, .hidden is ignored)
    assert len(docs) == 1
    assert docs[0].metadata["source"] == "test_notes.txt"
