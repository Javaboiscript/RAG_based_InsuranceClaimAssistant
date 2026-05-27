import os
import pdfplumber
from typing import List

try:
    from langchain_core.documents import Document
except Exception:
    try:
        from langchain.schema import Document
    except Exception:
        # Minimal shim Document if LangChain not available
        class Document:
            def __init__(self, page_content: str, metadata: dict = None):
                self.page_content = page_content
                self.metadata = metadata or {}


def load_pdfs(path: str) -> List[Document]:
    """Load one or more PDF files.

    - If `path` is a directory, load all PDFs inside it.
    - If `path` is a PDF file, load that single file.

    Returns a list of `Document` objects with `page_content` and `metadata`.
    """
    docs: List[Document] = []

    def _process_file(file_path: str):
        try:
            with pdfplumber.open(file_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text:
                        docs.append(Document(
                            page_content=text.strip(),
                            metadata={
                                "source": os.path.basename(file_path),
                                "page": i + 1,
                            }
                        ))
        except Exception:
            # Skip unreadable files
            return

    # If path is a directory, iterate PDF files inside it
    if os.path.isdir(path):
        for entry in os.listdir(path):
            if entry.lower().endswith(".pdf"):
                _process_file(os.path.join(path, entry))
    else:
        # If it's a file and ends with .pdf, process it; otherwise, try treating
        # the input as a file path (some callers pass a file path).
        if os.path.isfile(path) and path.lower().endswith(".pdf"):
            _process_file(path)
        else:
            # Not a directory and not a single pdf file — return empty list
            return []

    return docs

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def load_and_chunk_pdfs(path: str, chunk_size: int = 500, overlap: int = 50) -> List[Document]:
    raw_docs = load_pdfs(path)
    all_chunks: List[Document] = []
    chunk_id = 0

    for doc in raw_docs:
        text = getattr(doc, "page_content", "")
        source = doc.metadata.get("source", "unknown") if getattr(doc, "metadata", None) else "unknown"
        page = doc.metadata.get("page") if getattr(doc, "metadata", None) else None

        chunks = chunk_text(text, chunk_size, overlap)
        for chunk in chunks:
            all_chunks.append(Document(
                page_content=chunk,
                metadata={
                    "source": source,
                    "page": page,
                    "chunk_id": chunk_id,
                }
            ))
            chunk_id += 1

    return all_chunks
