"""
Retrieval metrics for the golden set. Pure functions, no LLM calls.

A golden item says: "this question is answered by chunk X of file F".
A retrieval is a HIT if chunk X (or, with window > 0, a chunk next to X
in the same file) is among the retrieved documents.
"""
from typing import Optional


def first_hit_rank(retrieved_docs: list, item: dict, window: int = 0) -> Optional[int]:
    """1-based rank of the first retrieved chunk that counts as a hit, else None."""
    for rank, doc in enumerate(retrieved_docs, start=1):
        same_file = doc.metadata.get("source") == item["source"]
        index = doc.metadata.get("chunk_index")
        if same_file and index is not None and abs(index - item["chunk_index"]) <= window:
            return rank
    return None


def recall_at_k(ranks: list[Optional[int]], k: int) -> float:
    """Fraction of questions whose right chunk appeared in the top k."""
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr_at_k(ranks: list[Optional[int]], k: int) -> float:
    """Mean reciprocal rank: 1 if the right chunk is first, 1/2 if second, ..."""
    if not ranks:
        return 0.0
    return sum(1 / r for r in ranks if r is not None and r <= k) / len(ranks)


def improvement_pct(baseline: float, new: float) -> Optional[float]:
    """Relative improvement in %. None if the baseline is 0."""
    if baseline == 0:
        return None
    return (new - baseline) / baseline * 100


# ---------- Set-based precision / recall (chunk-ID style) ----------
def doc_id(doc) -> str:
    """Chunk ID of a retrieved document, same format as the golden set's chunk_id."""
    return f"{doc.metadata.get('source')}::{doc.metadata.get('chunk_index')}"


def relevant_ids(item: dict, window: int = 0) -> set:
    """IDs counted as relevant for a golden item: its chunk, plus neighbours if window > 0."""
    return {
        f"{item['source']}::{item['chunk_index'] + offset}"
        for offset in range(-window, window + 1)
    }


def precision_at_k(retrieved: list, relevant, k: int) -> float:
    """Share of the top k retrieved IDs that are relevant."""
    if k <= 0:
        return 0.0

    relevant = set(relevant)

    hits = 0
    for doc in retrieved[:k]:
        if doc in relevant:
            hits += 1

    return hits / k