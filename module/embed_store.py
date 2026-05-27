import os
import glob
from dotenv import load_dotenv
from typing import List
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS

# Import your existing loaders
from module.pdf_loader import load_pdfs
from module.file_loader import load_uploaded_files  # can handle docx, emails, txt, etc.

# Load environment variables
load_dotenv()
HF_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# Constants
PDF_FOLDER_PATH = "data"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


# --------------------------
# 🔹 Load default PDFs from data/
# --------------------------
def load_all_documents(folder_path: str) -> List[Document]:
    all_docs = []
    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))

    for file_path in pdf_files:
        docs = load_pdfs(file_path)  # using your custom PDF loader
        for doc in docs:
            doc.metadata["source"] = os.path.basename(file_path)
        all_docs.extend(docs)

    return all_docs


# --------------------------
# 🔹 Load uploaded files (any format your loader supports)
# --------------------------
def load_uploaded_files(file_paths: List[str]) -> List[Document]:
    all_docs = []
    for file_path in file_paths:
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".pdf":
            docs = load_pdfs(file_path)
        else:
            docs = load_uploaded_files(file_path)  # your generic loader

        for doc in docs:
            doc.metadata["source"] = os.path.basename(file_path)
        all_docs.extend(docs)

    return all_docs


# --------------------------
# 🔹 Simple sentence-aware chunking (no NLTK dependency)
# --------------------------
def split_and_tag_chunks(docs: List[Document]) -> List[Document]:
    chunks = []
    chunk_id = 0
    for doc in docs:
        # Simple sentence splitting on ". " and "\n\n"
        text = doc.page_content
        sentences = text.replace('\n\n', '. ').split('. ')
        
        buffer = ""
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(buffer) + len(sentence) < CHUNK_SIZE:
                buffer += " " + sentence if buffer else sentence
            else:
                if buffer.strip():
                    chunks.append(Document(
                        page_content=buffer.strip(),
                        metadata={
                            "source": doc.metadata["source"],
                            "chunk_id": chunk_id
                        }
                    ))
                    chunk_id += 1
                buffer = sentence
        
        if buffer.strip():
            chunks.append(Document(
                page_content=buffer.strip(),
                metadata={
                    "source": doc.metadata["source"],
                    "chunk_id": chunk_id
                }
            ))
            chunk_id += 1

    return chunks


# --------------------------
# 🔹 Embedding model via HuggingFace Inference API
# --------------------------
def get_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> HuggingFaceEndpointEmbeddings:
    """
    Get embeddings from HuggingFace Inference API (requires API key).
    
    Uses serverless inference endpoint for reliable, scalable embeddings.
    The model_name can be any HF model; the endpoint will handle execution.
    
    API Key required: HUGGINGFACEHUB_API_TOKEN in environment
    """
    if not HF_API_TOKEN:
        raise ValueError(
            "HUGGINGFACEHUB_API_TOKEN environment variable is required for embeddings. "
            "Please add it to .env or set it in your deployment environment."
        )
    
    return HuggingFaceEndpointEmbeddings(
        model=model_name,
        task="feature-extraction",
        huggingfacehub_api_token=HF_API_TOKEN,
    )


# --------------------------
# 🔹 Create vector store (Note: we use Neo4j for storage; this is kept for reference)


# --------------------------
# ✅ Main execution: Document loading only
# --------------------------
if __name__ == "__main__":
    print("📄 Loading all PDFs from data/ folder...")
    raw_docs = load_all_documents(PDF_FOLDER_PATH)

    print(f"📑 Loaded {len(raw_docs)} pages. Splitting and tagging...")
    chunks = split_and_tag_chunks(raw_docs)

    print(f"✅ Prepared {len(chunks)} chunks for embedding.")
    print("📝 Note: Embeddings are generated via HuggingFace Inference API in app.py")
    print("   and stored in Neo4j for retrieval and graph traversal.")
