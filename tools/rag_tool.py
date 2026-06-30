"""
Milestone 2 - RAG search tool.

Builds (and caches) a FAISS vector index over every resume in data/resumes,
chunked at the document level (resumes are short enough that one chunk per
resume preserves full context for retrieval). Exposes a `search_resumes`
tool the agent uses to semantically retrieve the most relevant candidates
for a free-text query (e.g. "React engineer with 3+ years experience").
"""

import os
from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESUME_DIR = os.path.join(BASE_DIR, "data", "resumes")
INDEX_DIR = os.path.join(BASE_DIR, "data", "faiss_index")

_vector_store = None


def _load_resumes_as_documents() -> list[Document]:
    docs = []
    for fname in sorted(os.listdir(RESUME_DIR)):
        if not fname.endswith(".txt"):
            continue
        candidate_id = os.path.splitext(fname)[0]
        with open(os.path.join(RESUME_DIR, fname), "r") as f:
            text = f.read()
        docs.append(Document(page_content=text, metadata={"candidate_id": candidate_id}))
    return docs


def get_vector_store(force_rebuild: bool = False) -> FAISS:
    """Loads the cached FAISS index if present, otherwise builds it from
    the resume corpus and caches it to disk."""
    global _vector_store
    if _vector_store is not None and not force_rebuild:
        return _vector_store

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    if os.path.exists(INDEX_DIR) and not force_rebuild:
        _vector_store = FAISS.load_local(
            INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )
        return _vector_store

    docs = _load_resumes_as_documents()
    # Resumes are short; one chunk each is sufficient and keeps full context
    # for the embedding, but we still run them through a splitter in case
    # any resume exceeds a reasonable chunk size.
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=100)
    split_docs = splitter.split_documents(docs)

    _vector_store = FAISS.from_documents(split_docs, embeddings)
    os.makedirs(INDEX_DIR, exist_ok=True)
    _vector_store.save_local(INDEX_DIR)
    return _vector_store


@tool
def search_resumes(query: str, k: int = 10) -> list[dict]:
    """Semantically search the resume corpus (RAG) for candidates matching
    a free-text query, e.g. 'React engineer with 3+ years experience and
    AWS exposure'. Returns up to k candidates with candidate_id, a relevance
    score, and a text snippet."""
    store = get_vector_store()
    results = store.similarity_search_with_relevance_scores(query, k=k)
    out = []
    for doc, score in results:
        out.append({
            "candidate_id": doc.metadata.get("candidate_id"),
            "relevance_score": round(float(score), 4),
            "snippet": doc.page_content[:400],
        })
    return out


RAG_TOOLS = [search_resumes]
