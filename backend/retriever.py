import re
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from backend.config import (
    DB_DIR,
    TOP_K,
    HYBRID_ENABLED,
    FETCH_K,
    SEMANTIC_WEIGHT,
    KEYWORD_WEIGHT,
    RRF_K,
)
from backend.ingest import get_collection_name, get_embeddings


# ---------- Keyword (BM25) helpers ----------
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "of", "in", "on", "at", "to",
    "for", "and", "or", "with", "what", "which", "who", "does", "did", "do",
    "has", "have", "his", "her", "their", "he", "she", "they", "me", "tell",
    "about", "any", "can", "you",
}


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens. Keeps things like c++, c#, node.js intact."""
    tokens = re.findall(r"[a-z0-9][a-z0-9+#.]*", text.lower())
    tokens = [t.rstrip(".") for t in tokens]
    return [t for t in tokens if t and t not in STOPWORDS]


def _key(doc: Document):
    """Identity of a chunk, used to merge the semantic and keyword result lists."""
    return (
        doc.metadata.get("source"),
        doc.metadata.get("page"),
        doc.page_content,
    )


# ---------- Hybrid retriever ----------
class HybridRetriever:
    """
    Semantic search (Chroma) + keyword search (BM25), merged with
    Reciprocal Rank Fusion. Has .invoke(query) like any LangChain retriever,
    so graph.py works without any change.
    """

    def __init__(self, db: Chroma, k: int = TOP_K):
        self.db = db
        self.k = k  # how many chunks invoke() returns

        # Load every chunk of this session's collection and build the BM25 index.
        data = db.get(include=["documents", "metadatas"])
        self.docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(data["documents"], data["metadatas"])
        ]
        corpus = [tokenize(d.page_content) for d in self.docs]
        self.bm25 = BM25Okapi(corpus) if any(corpus) else None

    def _keyword_search(self, query: str, k: int) -> List[Document]:
        if self.bm25 is None:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)
        # skip chunks with no keyword match at all
        return [self.docs[i] for i in ranked[:k] if scores[i] > 0]

    def invoke(self, query: str) -> List[Document]:
        semantic = self.db.similarity_search(query, k=FETCH_K)  # this is the "semantic" part of the hybrid retriever
        keyword = self._keyword_search(query, FETCH_K)          # this is the "keyword" part of the hybrid retriever

        # Reciprocal Rank Fusion: score = weight / (RRF_K + rank)
        scores, by_key = {}, {}
        for weight, results in ((SEMANTIC_WEIGHT, semantic), (KEYWORD_WEIGHT, keyword)):
            for rank, doc in enumerate(results, start=1):
                k = _key(doc)
                by_key[k] = doc
                scores[k] = scores.get(k, 0.0) + weight / (RRF_K + rank)

        best = sorted(scores, key=scores.get, reverse=True)[:TOP_K]
        return [by_key[k] for k in best]


def get_retriever(session_id: str):
    """
    Opens the session's Chroma collection (created by ingest_pdf) and returns
    a retriever: hybrid (semantic + BM25) or plain semantic, based on config.
    """
    db = Chroma(
        collection_name=get_collection_name(session_id),
        embedding_function=get_embeddings(),
        persist_directory=str(DB_DIR),
    )
    if HYBRID_ENABLED:
        return HybridRetriever(db)
    return db.as_retriever(search_kwargs={"k": TOP_K})