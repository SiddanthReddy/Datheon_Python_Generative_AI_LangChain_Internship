"""Document loader module supporting PDF and TXT documents with metadata preservation."""

import logging
from pathlib import Path
from typing import List, Union
import pypdf
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def load_pdf(file_path: Union[str, Path]) -> List[Document]:
    """Load a PDF document page by page, preserving page numbers and source metadata.
    
    Args:
        file_path: Path to the PDF file.
        
    Returns:
        List of Document objects representing non-empty pages.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    docs: List[Document] = []
    try:
        reader = pypdf.PdfReader(str(path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": path.name,
                            "page": page_num,
                            "file_path": str(path.resolve()),
                        },
                    )
                )
    except Exception as e:
        logger.error(f"Error loading PDF '{path}': {e}")
        raise

    return docs


def load_txt(file_path: Union[str, Path]) -> List[Document]:
    """Load a text file, preserving filename metadata.
    
    Args:
        file_path: Path to the TXT file.
        
    Returns:
        List containing a single Document object if non-empty, else empty list.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    content = ""
    # Try UTF-8 first, fallback to Latin-1
    for encoding in ("utf-8", "latin-1"):
        try:
            with open(path, "r", encoding=encoding) as f:
                content = f.read().strip()
            break
        except UnicodeDecodeError:
            continue

    if not content:
        return []

    return [
        Document(
            page_content=content,
            metadata={
                "source": path.name,
                "page": 1,
                "file_path": str(path.resolve()),
            },
        )
    ]


def load_document(file_path: Union[str, Path]) -> List[Document]:
    """Load a single document based on its extension (.pdf or .txt).
    
    Args:
        file_path: Path to the file.
        
    Returns:
        List of Document objects.
        
    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is unsupported.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    elif suffix == ".txt":
        return load_txt(path)
    else:
        raise ValueError(
            f"Unsupported file format '{suffix}'. Supported formats are: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )


def load_directory(dir_path: Union[str, Path]) -> List[Document]:
    """Scan and load all supported documents (.pdf, .txt) from a directory.
    
    Args:
        dir_path: Path to directory containing documents.
        
    Returns:
        List of Document objects from all loaded files.
        
    Raises:
        FileNotFoundError: If the directory does not exist.
        NotADirectoryError: If the path is not a directory.
    """
    path = Path(dir_path)
    if not path.exists():
        raise FileNotFoundError(f"Directory not found: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {path}")

    all_docs: List[Document] = []
    # Sort for deterministic processing order
    for item in sorted(path.iterdir()):
        if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS and not item.name.startswith("."):
            docs = load_document(item)
            all_docs.extend(docs)

    return all_docs
