# Task 02 – Document Retrieval-Augmented Generation (RAG)

## Objective
Build a Retrieval-Augmented Generation pipeline that can answer questions over a corpus of documents using LangChain, vector stores, and LLMs.

## Suggested Approach
1. **Document Ingestion** – Load documents (PDF, TXT, Markdown) using LangChain document loaders.
2. **Embedding Generation** – Compute embeddings with an embedding model (e.g., sentence-transformers or OpenAI).
3. **Vector Store** – Store embeddings in a vector database (e.g., FAISS, Chroma).
4. **Retriever + LLM Chain** – Combine a retriever with an LLM chain to generate answers grounded in retrieved context.
5. **Evaluation** – Test with query-answer pairs and assess context retrieval and answer relevance.

## Expected Output
An interface or script where a user queries a document set and receives grounded answers with source citations.

---

*This README is a scaffold – implementation details will be added later.*
