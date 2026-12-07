"""Independent product knowledge base indexing module.

This module indexes administrator-maintained product documentation located in
the ``product_knowledge_base/`` directory into a separate, persistent ChromaDB
vector store. It does not touch the existing customer-uploaded document index.

Supported document types: PDF, TXT, Markdown.
"""

import hashlib
import json
import shutil
from pathlib import Path

import streamlit as st
from langchain_core.documents import Document

PRODUCT_KB_DIR = Path("product_knowledge_base")
PRODUCT_PERSIST_DIR = Path("chroma_db/products")
PRODUCT_MANIFEST_FILE = Path("chroma_db/products_manifest.json")

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def clean_text(text):
    import re
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def create_chunks(documents):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=250,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )
    return splitter.split_documents(documents)


@st.cache_resource
def load_product_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embeddings


def discover_product_documents():
    """Return sorted list of supported document paths under the product KB dir."""
    if not PRODUCT_KB_DIR.exists():
        return []
    files = []
    for path in PRODUCT_KB_DIR.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)
    return sorted(files, key=lambda p: str(p))


def file_fingerprint(path):
    """Size, mtime and content hash used to detect added/modified/deleted files."""
    stat = path.stat()
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return {
        "size": stat.st_size,
        "mtime": stat.st_mtime,
        "hash": h.hexdigest(),
    }


def load_manifest():
    if PRODUCT_MANIFEST_FILE.exists():
        try:
            with open(PRODUCT_MANIFEST_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def save_manifest(manifest):
    PRODUCT_MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(PRODUCT_MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def extract_documents_from_file(path):
    """Extract text from a single product document into Document objects.

    Preserves the relative source path and page number in metadata.
    """
    from PyPDF2 import PdfReader
    ext = path.suffix.lower()
    relative_source = str(path.relative_to(PRODUCT_KB_DIR))
    docs = []

    if ext == ".pdf":
        try:
            reader = PdfReader(str(path))
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                cleaned = clean_text(page_text)
                if cleaned:
                    docs.append(Document(
                        page_content=cleaned,
                        metadata={"source": relative_source, "page": page_num + 1}
                    ))
        except Exception as exc:
            print(f"[product_kb] Error parsing PDF {path}: {exc}")
    else:
        # TXT and Markdown are read as a single text document (page 1).
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            cleaned = clean_text(text)
            if cleaned:
                docs.append(Document(
                    page_content=cleaned,
                    metadata={"source": relative_source, "page": 1}
                ))
        except Exception as exc:
            print(f"[product_kb] Error reading {path}: {exc}")

    return docs


def count_indexed_products():
    """Number of product subdirectories containing at least one supported doc."""
    if not PRODUCT_KB_DIR.exists():
        return 0
    product_dirs = set()
    for path in discover_product_documents():
        product_dirs.add(path.parent.name)
    return len(product_dirs)


def _build_index_from_scratch(embeddings):
    """Build the product Chroma index from current documents on disk."""
    if PRODUCT_PERSIST_DIR.exists():
        shutil.rmtree(PRODUCT_PERSIST_DIR)
    PRODUCT_PERSIST_DIR.parent.mkdir(parents=True, exist_ok=True)

    all_docs = []
    for path in discover_product_documents():
        all_docs.extend(extract_documents_from_file(path))

    if not all_docs:
        return None, 0

    chunks = create_chunks(all_docs)
    from langchain_chroma import Chroma
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(PRODUCT_PERSIST_DIR),
    )
    return vector_store, len(chunks)


def _load_existing_index(embeddings):
    """Load the persisted product Chroma index without re-embedding."""
    from langchain_chroma import Chroma
    if not PRODUCT_PERSIST_DIR.exists():
        return None
    try:
        return Chroma(
            persist_directory=str(PRODUCT_PERSIST_DIR),
            embedding_function=embeddings,
        )
    except Exception:
        return None


def build_or_load_product_index():
    """Return the product vector store, rebuilding only when documents change.

    Detects added, modified and deleted documents via a content manifest and
    reindexes only when required. Avoids regenerating embeddings on every run.
    """
    embeddings = load_product_embeddings()
    current_files = discover_product_documents()
    current_fingerprint = {str(p): file_fingerprint(p) for p in current_files}

    manifest = load_manifest()
    stored_fingerprint = manifest.get("files", {})

    persist_exists = PRODUCT_PERSIST_DIR.exists()

    if (not persist_exists) or (current_fingerprint != stored_fingerprint):
        # Documents were added, modified or deleted (or index is missing).
        vector_store, chunk_count = _build_index_from_scratch(embeddings)
        manifest = {
            "files": current_fingerprint,
            "product_count": count_indexed_products(),
            "document_count": len(current_files),
            "chunk_count": chunk_count if vector_store is not None else 0,
        }
        save_manifest(manifest)
        return vector_store

    # No changes: load the existing persisted index without re-embedding.
    vector_store = _load_existing_index(embeddings)
    if vector_store is None:
        vector_store, chunk_count = _build_index_from_scratch(embeddings)
        manifest["chunk_count"] = chunk_count
        save_manifest(manifest)
    return vector_store


def get_product_stats():
    """Return product KB statistics for the UI indicator."""
    manifest = load_manifest()
    return {
        "product_count": manifest.get("product_count", count_indexed_products()),
        "document_count": manifest.get("document_count", len(discover_product_documents())),
        "chunk_count": manifest.get("chunk_count", 0),
        "index_exists": PRODUCT_PERSIST_DIR.exists(),
    }
