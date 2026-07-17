"""Persistent LangChain/Chroma knowledge base used by ResearchPilot RAG."""

import os
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
CHROMA_DIR = BASE_DIR / "chroma_db"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def save_knowledge_file(filename: str, content: bytes) -> tuple[str, Path]:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Knowledge documents must be PDF, TXT, or Markdown files.")
    if not content:
        raise ValueError("Uploaded knowledge document is empty.")
    knowledge_id = uuid4().hex
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    path = KNOWLEDGE_DIR / f"{knowledge_id}_{Path(filename).name}"
    path.write_bytes(content)
    return knowledge_id, path


def index_document(knowledge_id: str, path: Path) -> dict:
    documents = _load_document(path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "1000")),
        chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "150")),
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("No readable text was found in the document.")
    ids = []
    for index, chunk in enumerate(chunks):
        chunk.metadata.update({
            "knowledge_id": knowledge_id,
            "filename": path.name.split("_", 1)[-1],
            "chunk_index": index,
        })
        ids.append(f"{knowledge_id}:{index}")
    _vector_store().add_documents(chunks, ids=ids)
    return {"knowledge_id": knowledge_id, "filename": path.name.split("_", 1)[-1], "chunk_count": len(chunks)}


def retrieve_knowledge(query: str, knowledge_id: str, k: int = 4) -> dict:
    query = query.strip()
    if not query:
        raise ValueError("Retrieval query is required.")
    documents = _vector_store().similarity_search(
        query, k=max(1, min(int(k), 8)), filter={"knowledge_id": knowledge_id}
    )
    sources = [{
        "content": doc.page_content,
        "filename": doc.metadata.get("filename"),
        "page": doc.metadata.get("page"),
        "chunk_index": doc.metadata.get("chunk_index"),
    } for doc in documents]
    return {"query": query, "knowledge_id": knowledge_id, "sources": sources, "source_count": len(sources)}


def _load_document(path: Path):
    if path.suffix.lower() == ".pdf":
        return PyPDFLoader(str(path)).load()
    return TextLoader(str(path), encoding="utf-8", autodetect_encoding=True).load()


def _vector_store() -> Chroma:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(collection_name="researchpilot_knowledge", embedding_function=_embeddings(), persist_directory=str(CHROMA_DIR))


@lru_cache(maxsize=1)
def _embeddings():
    """Build an embedding model independently from the chat provider."""
    provider = os.getenv("EMBEDDING_PROVIDER", "local").lower()
    if provider == "local":
        from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

        return FastEmbedEmbeddings(
            model_name=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"),
            cache_dir=str(BASE_DIR / "models"),
            threads=int(os.getenv("EMBEDDING_THREADS", "4")),
        )

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("EMBEDDING_API_KEY is required for OpenAI embeddings.")
        kwargs = {
            "model": os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            "api_key": api_key,
        }
        if os.getenv("EMBEDDING_BASE_URL"):
            kwargs["base_url"] = os.environ["EMBEDDING_BASE_URL"]
        return OpenAIEmbeddings(**kwargs)

    raise RuntimeError("EMBEDDING_PROVIDER must be 'local' or 'openai'.")
