"""Main entry point and CLI for Document Q&A Assistant with RAG."""

import argparse
import sys
from pathlib import Path

from src.config import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_DOCS_DIR,
    DEFAULT_TOP_K,
    get_api_key,
)
from src.loader import load_directory
from src.rag_chain import DocumentRAG
from src.splitter import split_documents
from src.vector_store import (
    create_vector_store,
    get_retriever,
    load_vector_store,
    vector_store_exists,
)


def run_indexing(docs_dir: str, persist_dir: str) -> None:
    """Load documents, split into chunks, compute embeddings, and persist in ChromaDB."""
    print("=" * 60)
    print("DOCUMENT INGESTION & INDEXING")
    print("=" * 60)

    docs_path = Path(docs_dir)
    if not docs_path.exists():
        print(f"[Error] Documents directory does not exist: {docs_path}")
        sys.exit(1)

    print(f"[*] Scanning documents from: {docs_path.resolve()}")
    docs = load_directory(docs_path)

    if not docs:
        print("[!] No supported documents (.pdf, .txt) found to index.")
        sys.exit(1)

    print(f"[+] Loaded {len(docs)} document pages/sections.")
    for d in docs:
        print(f"    - {d.metadata.get('source')} (Page {d.metadata.get('page')})")

    print("[*] Chunking documents with RecursiveCharacterTextSplitter...")
    chunks = split_documents(docs)
    print(f"[+] Created {len(chunks)} total text chunks.")

    print(f"[*] Generating Gemini embeddings and writing to ChromaDB at: {persist_dir}...")
    try:
        get_api_key(required=True)
        create_vector_store(chunks, persist_directory=persist_dir)
        print("[SUCCESS] Indexing complete! Documents are ready for Q&A.")
    except Exception as e:
        print(f"[Error] Failed to create vector store: {e}")
        sys.exit(1)


def run_query(query_text: str, persist_dir: str, k: int) -> None:
    """Answer a single question against the indexed documents."""
    if not vector_store_exists(persist_dir):
        print(
            f"[Error] No indexed database found at '{persist_dir}'.\n"
            "Please index your documents first using: python main.py --index"
        )
        sys.exit(1)

    try:
        get_api_key(required=True)
        vector_store = load_vector_store(persist_directory=persist_dir)
        retriever = get_retriever(vector_store, k=k)
        rag_assistant = DocumentRAG(retriever=retriever)

        result = rag_assistant.answer_question(query_text)
        print("\n" + "=" * 60)
        print(DocumentRAG.format_output(result))
        print("=" * 60)
    except Exception as e:
        print(f"[Error] Query execution failed: {e}")
        sys.exit(1)


def run_interactive(persist_dir: str, k: int) -> None:
    """Launch an interactive session for continuous Q&A."""
    if not vector_store_exists(persist_dir):
        print(
            f"[Error] No indexed database found at '{persist_dir}'.\n"
            "Please index your documents first using: python main.py --index"
        )
        sys.exit(1)

    try:
        get_api_key(required=True)
        print("[*] Loading vector database and initializing Gemini RAG chain...")
        vector_store = load_vector_store(persist_directory=persist_dir)
        retriever = get_retriever(vector_store, k=k)
        rag_assistant = DocumentRAG(retriever=retriever)
    except Exception as e:
        print(f"[Error] Failed to initialize RAG assistant: {e}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("DOCUMENT Q&A ASSISTANT (INTERACTIVE MODE)")
    print("Ask any question regarding the indexed documents.")
    print("Type 'exit', 'quit', or 'q' to end the session.")
    print("=" * 60 + "\n")

    while True:
        try:
            query = input("Question > ").strip()
            if not query:
                continue
            if query.lower() in ("exit", "quit", "q"):
                print("Exiting Document Q&A Assistant. Goodbye!")
                break

            result = rag_assistant.answer_question(query)
            print("-" * 60)
            print(DocumentRAG.format_output(result))
            print("-" * 60 + "\n")
        except (KeyboardInterrupt, EOFError):
            print("\nSession ended. Goodbye!")
            break


def main():
    parser = argparse.ArgumentParser(
        description="Document Q&A Assistant using RAG (LangChain + Gemini + ChromaDB)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --index
  python main.py --query "What is the 401(k) company match?"
  python main.py --interactive
        """,
    )

    action_group = parser.add_mutually_exclusive_group()
    action_group.add_argument(
        "--index",
        action="store_true",
        help="Index all documents in the sample_docs directory into ChromaDB.",
    )
    action_group.add_argument(
        "--query",
        type=str,
        metavar="QUESTION",
        help="Ask a single question against the indexed documents.",
    )
    action_group.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive Q&A session.",
    )

    parser.add_argument(
        "--docs-dir",
        type=str,
        default=DEFAULT_DOCS_DIR,
        help=f"Directory containing PDF and TXT documents (default: {DEFAULT_DOCS_DIR}).",
    )
    parser.add_argument(
        "--persist-dir",
        type=str,
        default=DEFAULT_CHROMA_DIR,
        help=f"ChromaDB persistence directory (default: {DEFAULT_CHROMA_DIR}).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of document chunks to retrieve (default: {DEFAULT_TOP_K}).",
    )

    args = parser.parse_args()

    if args.index:
        run_indexing(args.docs_dir, args.persist_dir)
    elif args.query:
        run_query(args.query, args.persist_dir, args.k)
    elif args.interactive:
        run_interactive(args.persist_dir, args.k)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
