#  pdf -> ingest -> chunks - > select chunks -> ask LLM for questions ->Save questions + expected chunk IDs - >  save JSON



r"""
Builds a golden set from a PDF: test questions + the chunk that answers each one.

    python -m evaluation.golden_generator path\to\document.pdf

The PDF is ingested into its own Chroma collection (kept after the run, so the
evaluator searches exactly the same chunks). The questions are saved as JSON.
"""
import json
import random
import re   #Clean the PDF filename using regular expressions
import sys  #Read command-line arguments and exit
from datetime import datetime, timezone # for timestamp in the JSON
from pathlib import Path

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI

from backend.config import (
    DB_DIR,
    OPENAI_API_KEY,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EVAL_GENERATOR_MODEL,
    EVAL_MAX_CHUNKS,    #Maximum number of chunks selected for generating questions.
    EVAL_QUESTIONS_PER_CHUNK,
    EVAL_SEED,
)
from backend.ingest import ingest_pdf, clear_session, get_collection_name, get_embeddings
from evaluation.store import save_json

MIN_CHUNK_CHARS = 150   # min chunks needed , skip tiny chunks (headers, page numbers)

# Alternate the two styles so the set is not biased towards keyword search.
STYLES = {
    "specific": "Ask about a specific detail (a name, tool, number, project or date) that appears in the passage.",
    "conceptual": "Ask a general, natural question about the idea of the passage. Paraphrase: do NOT reuse the passage's distinctive words or names.",
}

PROMPT = """You write test questions for a document search system.

Passage:
\"\"\"{chunk}\"\"\"

Write {n} question(s) that this passage answers and that a real user might ask.
Rules:
- {style}
- The question must make sense on its own. Never say "the passage", "the text" or "the document".
- It must be answerable from this passage.
Return JSON only: {{"questions": ["..."]}}"""


class _FakeUpload:
    """Mimics Streamlit's UploadedFile so we can reuse ingest_pdf()."""
    def __init__(self, path: Path):
        self.name = path.name
        self._data = path.read_bytes()

    def getvalue(self):
        return self._data

#this creates a clean session_id which will be saved in json
def make_session_id(pdf_path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", pdf_path.stem)[:40].strip("_-") or "doc"
    return f"golden_{stem}"


def load_chunks(session_id: str) -> list[dict]:
    db = Chroma(
        collection_name=get_collection_name(session_id),
        embedding_function=get_embeddings(),
        persist_directory=str(DB_DIR),
    )
    data = db.get(include=["documents", "metadatas"])
    chunks = [
        {"text": text, **(meta or {})}
        for text, meta in zip(data["documents"], data["metadatas"])
    ]
    return sorted(chunks, key=lambda c: c.get("chunk_index", 0))  # sort the chunks by their index so the questions


def ask_llm(llm, chunk_text: str, style: str, n: int) -> list[str]:
    prompt = PROMPT.format(chunk=chunk_text, n=n, style=STYLES[style]) #creatte prompt for the LLM using the chunk text, number of questions, and style 
    reply = llm.invoke(prompt).content
    questions = json.loads(reply)["questions"]
    return [q.strip() for q in questions if isinstance(q, str) and q.strip()][:n]


def generate(pdf_path: Path) -> Path:
    session_id = make_session_id(pdf_path)

    # 1. Fresh ingest (clear any older copy so chunks are not duplicated)
    try:
        clear_session(session_id)
    except Exception:
        pass
    total = ingest_pdf(_FakeUpload(pdf_path), session_id)
    print(f"Ingested {pdf_path.name}: {total} chunks")

    # 2. Pick which chunks get questions
    chunks = [c for c in load_chunks(session_id) if len(c["text"]) >= MIN_CHUNK_CHARS]
    rng = random.Random(EVAL_SEED)
    sampled = rng.sample(chunks, min(EVAL_MAX_CHUNKS, len(chunks)))
    sampled.sort(key=lambda c: c["chunk_index"])

    # 3. Ask the LLM for questions
    llm = ChatOpenAI(
        model=EVAL_GENERATOR_MODEL,
        api_key=OPENAI_API_KEY,
        temperature=0.7,
    ).bind(response_format={"type": "json_object"})

    items = []
    style_names = list(STYLES)
    for i, chunk in enumerate(sampled):
        style = style_names[i % len(style_names)]
        try:
            questions = ask_llm(llm, chunk["text"], style, EVAL_QUESTIONS_PER_CHUNK)
        except Exception as e:
            print(f"  skipped chunk {chunk['chunk_index']}: {e}")
            continue
        for q in questions:
            items.append({
                "question": q,
                "style": style,
                "chunk_id": f"{chunk['source']}::{chunk['chunk_index']}",
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
                "page": chunk.get("page"),
                "chunk_text": chunk["text"],
            })

    # 4. Save (with the chunking settings, so we know when the set is outdated)
    dataset = {
        "name": session_id,
        "session_id": session_id,
        "pdf": pdf_path.name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "num_chunks_total": total,
        "items": items,
    }
    return save_json(session_id, dataset)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m evaluation.golden_generator path\\to\\document.pdf")
    out = generate(Path(sys.argv[1]))
    data = json.loads(out.read_text(encoding="utf-8"))
    print(f"\nSaved {len(data['items'])} questions to {out}\n")
    for item in data["items"][:10]:
        print(f"[{item['style']:10}] {item['question']}")
    print("\nOpen the JSON file and read the questions before evaluating.")