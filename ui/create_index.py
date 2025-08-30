import os
from typing import List

# Loaders live in langchain_community
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, TextLoader
# Text splitter is its own package
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document


def load_file_and_split(file_path: str) -> List[Document]:
    """
    Load a PDF/CSV/TXT and split into chunks for indexing.
    NOTE: Do NOT create embeddings here—app.py handles that (cached, CPU, with hosted fallback).
    """
    ext = os.path.splitext(file_path.lower())[1]
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".csv":
        # Adjust encoding/delimiter here if your CSVs vary
        loader = CSVLoader(file_path, encoding="utf-8")
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError("❌ Unsupported file type. Only PDF, CSV, and TXT are allowed.")

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        # reasonable defaults; Recursive splitter handles separators internally
    )
    return splitter.split_documents(documents)


# Optional helper if you want to index from here (not used by app.py currently)
def save_index(docs: List[Document], embeddings, index_dir: str = "faiss_index") -> None:
    """
    Save FAISS index using the embeddings instance passed from app.py.
    """
    import shutil
    from langchain_community.vectorstores import FAISS

    if os.path.exists(index_dir):
        shutil.rmtree(index_dir)

    db = FAISS.from_documents(docs, embeddings)
    db.save_local(index_dir)
