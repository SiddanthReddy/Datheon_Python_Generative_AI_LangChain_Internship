"""Offline unit tests for RAG pipeline, vector retrieval, and source citation formatting."""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.language_models.fake import FakeListLLM

from src.rag_chain import (
    NOT_FOUND_MESSAGE,
    DocumentRAG,
    extract_unique_sources,
    format_docs_context,
)
from src.vector_store import (
    create_vector_store,
    get_retriever,
    vector_store_exists,
)


@pytest.fixture
def fake_embeddings():
    """Return deterministic fake embeddings for offline testing."""
    return FakeEmbeddings(size=768)


@pytest.fixture
def sample_test_chunks():
    """Create sample chunks for offline vector store tests."""
    return [
        Document(
            page_content="Datheon matches 100% of 401(k) contributions up to 6% of base salary.",
            metadata={"source": "sample_handbook.pdf", "page": 2, "chunk_id": 0},
        ),
        Document(
            page_content="Remote employees receive an annual home office stipend of $500.",
            metadata={"source": "sample_policy.txt", "page": 1, "chunk_id": 1},
        ),
        Document(
            page_content="Core collaboration hours are 10:00 AM to 4:00 PM Eastern Time.",
            metadata={"source": "sample_policy.txt", "page": 1, "chunk_id": 2},
        ),
    ]


def test_offline_vector_store_and_retriever(tmp_path, fake_embeddings, sample_test_chunks):
    """Test creating Chroma vector store and retrieving relevant documents offline."""
    persist_dir = str(tmp_path / "offline_chroma")
    assert not vector_store_exists(persist_dir)

    vector_store = create_vector_store(
        documents=sample_test_chunks,
        embedding_function=fake_embeddings,
        persist_directory=persist_dir,
    )
    assert vector_store_exists(persist_dir)

    retriever = get_retriever(vector_store, k=2)
    results = retriever.invoke("What is the 401k match?")
    assert len(results) == 2
    assert all(isinstance(r, Document) for r in results)


def test_format_docs_context_and_extract_sources(sample_test_chunks):
    """Test context formatting with document and page annotations."""
    context = format_docs_context(sample_test_chunks)
    assert "--- Document: sample_handbook.pdf (Page 2) ---" in context
    assert "--- Document: sample_policy.txt (Page 1) ---" in context

    sources = extract_unique_sources(sample_test_chunks)
    # 3 chunks, but 2 unique (source, page) combinations
    assert len(sources) == 2
    assert {"source": "sample_handbook.pdf", "page": 2} in sources
    assert {"source": "sample_policy.txt", "page": 1} in sources


def test_document_rag_offline_qa(tmp_path, fake_embeddings, sample_test_chunks):
    """Test full RAG question answering pipeline using FakeListLLM and FakeEmbeddings."""
    persist_dir = str(tmp_path / "offline_chroma_rag")
    vector_store = create_vector_store(
        documents=sample_test_chunks,
        embedding_function=fake_embeddings,
        persist_directory=persist_dir,
    )
    retriever = get_retriever(vector_store, k=2)

    expected_answer = "Datheon matches 100% of 401(k) contributions up to 6% of base salary."
    fake_llm = FakeListLLM(responses=[expected_answer])

    rag = DocumentRAG(retriever=retriever, llm=fake_llm)
    result = rag.answer_question("What is the 401k company match?")

    assert result["query"] == "What is the 401k company match?"
    assert result["answer"] == expected_answer
    assert len(result["sources"]) > 0
    assert any(s["source"] == "sample_handbook.pdf" for s in result["sources"])

    # Test formatted output
    formatted = DocumentRAG.format_output(result)
    assert "Question: What is the 401k company match?" in formatted
    assert "Answer:\nDatheon matches 100%" in formatted
    assert "Sources:" in formatted
    assert "sample_handbook.pdf (Page 2)" in formatted


def test_document_rag_empty_or_unavailable_answer(tmp_path, fake_embeddings):
    """Test DocumentRAG fallback when empty query or no documents match."""
    # Empty query
    class EmptyRetriever:
        def invoke(self, q):
            return []

    rag = DocumentRAG(retriever=EmptyRetriever(), llm=FakeListLLM(responses=[""]))

    empty_res = rag.answer_question("")
    assert "Please provide a valid question" in empty_res["answer"]

    # No matching documents
    no_doc_res = rag.answer_question("What is the travel reimbursement for Mars?")
    assert no_doc_res["answer"] == NOT_FOUND_MESSAGE
    assert no_doc_res["sources"] == []

    formatted_not_found = DocumentRAG.format_output(no_doc_res)
    assert NOT_FOUND_MESSAGE in formatted_not_found
    assert "Sources: None" in formatted_not_found
