r"""
Compares semantic vs hybrid retrieval on a golden set. No LLM calls (embeddings only).
Reports Precision@k, Recall@k and MRR@k.

A retrieved chunk counts as relevant if it is the golden chunk, or a neighbour
within EVAL_NEIGHBOR_WINDOW chunks in the same file (0 = exact chunk only).

    python -m evaluation.evaluator                  (uses the only golden set)
    python -m evaluation.evaluator golden_mydoc     (pick one by name)
"""
import sys
from datetime import datetime

from langchain_chroma import Chroma

from backend.config import (
    DB_DIR,
    EVAL_K,
    EVAL_NEIGHBOR_WINDOW,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    FETCH_K,
    SEMANTIC_WEIGHT,
    KEYWORD_WEIGHT,
    RRF_K,
)
from backend.ingest import get_collection_name, get_embeddings
from backend.retriever import HybridRetriever
from evaluation.metrics import (
    first_hit_rank, recall_at_k, mrr_at_k, improvement_pct,
    doc_id, relevant_ids, precision_at_k,
)
from evaluation.store import load_json, save_json, list_sets


def summarize(ranks: list, precisions: list, k: int) -> dict:
    return {
        "questions": len(ranks),
        "precision": sum(precisions) / len(precisions) if precisions else 0.0,
        "recall": recall_at_k(ranks, k),
        "mrr": mrr_at_k(ranks, k),
    }


def fmt_row(label: str, sem: float, hyb: float) -> str:
    pct = improvement_pct(sem, hyb)
    pct_text = "n/a" if pct is None else f"{pct:+.1f}%"
    return f"  {label:<16}{sem:>9.3f}{hyb:>9.3f}{pct_text:>10}"


def print_block(title: str, sem: dict, hyb: dict, k: int) -> None:
    print(f"\n{title}  ({sem['questions']} questions)")
    print(f"  {'':<16}{'semantic':>9}{'hybrid':>9}{'change':>10}")
    print(fmt_row(f"Precision@{k}", sem["precision"], hyb["precision"]))
    print(fmt_row(f"Recall@{k}", sem["recall"], hyb["recall"]))
    print(fmt_row(f"MRR@{k}", sem["mrr"], hyb["mrr"]))


def pick_dataset_name() -> str:
    if len(sys.argv) > 1:
        return sys.argv[1]
    sets = [s for s in list_sets() if s.startswith("golden_")]
    if len(sets) == 1:
        return sets[0]
    sys.exit(f"Pass the golden set name. Available: {sets or 'none, run golden_generator first'}")


def evaluate(name: str) -> None:
    data = load_json(name)
    items = data["items"]
    k = EVAL_K
    window = EVAL_NEIGHBOR_WINDOW

    if (data["chunk_size"], data["chunk_overlap"]) != (CHUNK_SIZE, CHUNK_OVERLAP):
        print("WARNING: chunk settings changed since this golden set was made. "
              "Re-run golden_generator before trusting the numbers.")

    db = Chroma(
        collection_name=get_collection_name(data["session_id"]),
        embedding_function=get_embeddings(),
        persist_directory=str(DB_DIR),
    )
    if not db.get(limit=1)["ids"]:
        sys.exit("The Chroma collection for this golden set is empty. Re-run golden_generator.")

    retrievers = {
        "semantic": db.as_retriever(search_kwargs={"k": k}),
        "hybrid": HybridRetriever(db, k=k),
    }

    # Retrieve once per question per retriever
    ranks = {n: [] for n in retrievers}        # rank of first relevant chunk (None = miss)
    precisions = {n: [] for n in retrievers}   # precision@k per question
    for i, item in enumerate(items, start=1):
        relevant = relevant_ids(item, window=window)
        for n, retriever in retrievers.items():
            docs = retriever.invoke(item["question"])
            ranks[n].append(first_hit_rank(docs, item, window=window))
            precisions[n].append(precision_at_k([doc_id(d) for d in docs], relevant, k))
        if i % 10 == 0 or i == len(items):
            print(f"  retrieved {i}/{len(items)} questions")

    print(f"\nk = {k}, neighbour window = {window}")

    # Overall + per question style
    groups = {"OVERALL": list(range(len(items)))}
    for style in sorted({it["style"] for it in items}):
        groups[f"{style.upper()} questions"] = [j for j, it in enumerate(items) if it["style"] == style]

    report_groups = {}
    for title, idx in groups.items():
        sem = summarize([ranks["semantic"][j] for j in idx], [precisions["semantic"][j] for j in idx], k)
        hyb = summarize([ranks["hybrid"][j] for j in idx], [precisions["hybrid"][j] for j in idx], k)
        report_groups[title] = {"semantic": sem, "hybrid": hyb}
        print_block(title, sem, hyb, k)

    # Question-by-question: where did hybrid win or lose?
    big = 10 ** 6
    better = worse = same = 0
    per_question = []
    for j, item in enumerate(items):
        rs, rh = ranks["semantic"][j], ranks["hybrid"][j]
        a, b = (rs or big), (rh or big)
        better += b < a
        worse += b > a
        same += b == a
        per_question.append({
            "question": item["question"], "style": item["style"], "chunk_id": item["chunk_id"],
            "semantic_rank": rs, "hybrid_rank": rh,
        })
    print(f"\nHybrid ranked the right chunk better on {better}, worse on {worse}, same on {same} questions")

    # Save the report with the settings used
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = save_json(f"report_{name}_{stamp}", {
        "dataset": name,
        "k": k,
        "neighbor_window": window,
        "hybrid_settings": {
            "fetch_k": FETCH_K, "semantic_weight": SEMANTIC_WEIGHT,
            "keyword_weight": KEYWORD_WEIGHT, "rrf_k": RRF_K,
        },
        "results": report_groups,
        "hybrid_better": better, "hybrid_worse": worse, "same": same,
        "per_question": per_question,
    })
    print(f"\nReport saved to {path}")


if __name__ == "__main__":
    evaluate(pick_dataset_name())