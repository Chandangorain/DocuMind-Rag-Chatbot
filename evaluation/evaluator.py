r"""
Compares semantic vs hybrid retrieval on a golden set. No LLM calls (embeddings only).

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
from evaluation.metrics import first_hit_rank, recall_at_k, mrr_at_k, improvement_pct
from evaluation.store import load_json, save_json, list_sets


def summarize(strict: list, lenient: list, k: int) -> dict:
    return {
        "questions": len(strict),
        "recall_strict": recall_at_k(strict, k),
        "recall_lenient": recall_at_k(lenient, k),
        "mrr_strict": mrr_at_k(strict, k),
        "mrr_lenient": mrr_at_k(lenient, k),
    }


def fmt_row(label: str, sem: float, hyb: float) -> str:
    pct = improvement_pct(sem, hyb)
    pct_text = "n/a" if pct is None else f"{pct:+.1f}%"
    return f"  {label:<24}{sem:>9.3f}{hyb:>9.3f}{pct_text:>10}"


def print_block(title: str, sem: dict, hyb: dict, k: int) -> None:
    print(f"\n{title}  ({sem['questions']} questions)")
    print(f"  {'':<24}{'semantic':>9}{'hybrid':>9}{'change':>10}")
    print(fmt_row(f"Recall@{k} (strict)", sem["recall_strict"], hyb["recall_strict"]))
    print(fmt_row(f"Recall@{k} (lenient)", sem["recall_lenient"], hyb["recall_lenient"]))
    print(fmt_row(f"MRR@{k} (strict)", sem["mrr_strict"], hyb["mrr_strict"]))
    print(fmt_row(f"MRR@{k} (lenient)", sem["mrr_lenient"], hyb["mrr_lenient"]))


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
    ranks = {n: {"strict": [], "lenient": []} for n in retrievers}
    for i, item in enumerate(items, start=1):
        for n, retriever in retrievers.items():
            docs = retriever.invoke(item["question"])
            ranks[n]["strict"].append(first_hit_rank(docs, item, window=0))
            ranks[n]["lenient"].append(first_hit_rank(docs, item, window=EVAL_NEIGHBOR_WINDOW))
        if i % 10 == 0 or i == len(items):
            print(f"  retrieved {i}/{len(items)} questions")

    # Overall + per style
    def pick(n, idx):
        return {m: [ranks[n][m][j] for j in idx] for m in ("strict", "lenient")}

    groups = {"OVERALL": list(range(len(items)))}
    for style in sorted({it["style"] for it in items}):
        groups[f"{style.upper()} questions"] = [j for j, it in enumerate(items) if it["style"] == style]

    report_groups = {}
    for title, idx in groups.items():
        s = pick("semantic", idx)
        h = pick("hybrid", idx)
        sem, hyb = summarize(s["strict"], s["lenient"], k), summarize(h["strict"], h["lenient"], k)
        report_groups[title] = {"semantic": sem, "hybrid": hyb}
        print_block(title, sem, hyb, k)

    # Question-by-question: where did hybrid win or lose?
    big = 10 ** 6
    better = worse = same = 0
    per_question = []
    for j, item in enumerate(items):
        rs, rh = ranks["semantic"]["strict"][j], ranks["hybrid"]["strict"][j]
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
        "neighbor_window": EVAL_NEIGHBOR_WINDOW,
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