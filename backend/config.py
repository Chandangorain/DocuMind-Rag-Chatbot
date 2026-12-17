import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
DB_DIR = BASE_DIR / "db"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DB_DIR.mkdir(parents=True, exist_ok=True)

# ---------- OpenAI ----------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"

# ---------- RAG settings ----------
CHUNK_SIZE = 600        # characters per chunk (resumes are short)
CHUNK_OVERLAP = 100     # overlap so sentences aren't cut off
TOP_K = 4               # chunks retrieved per question
MAX_REWRITES = 2        # max query rewrites in the graph

# ---------- Semantic cache ----------
CACHE_ENABLED = True
CACHE_DISTANCE_THRESHOLD = 0.20   # cosine distance; 0 = identical, lower = stricter

# ---------- Evaluation (golden set + retrieval comparison) ----------
EVAL_DATA_DIR = BASE_DIR / "evaluation" / "data"
EVAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

EVAL_GENERATOR_MODEL = "gpt-4o-mini"   # LLM that writes the questions
EVAL_MAX_CHUNKS = 50                   # how many chunks to sample for questions
EVAL_QUESTIONS_PER_CHUNK = 1           # 1 keeps the set clean; 2 gives more questions
EVAL_K = 5                             # Recall@k: is the right chunk in the top k?
EVAL_NEIGHBOR_WINDOW = 0              # chunks next to the source chunk also count as a hit
EVAL_SEED = 42                         # same sample every run

# ---------- Upload limits ----------
MAX_FILE_MB = 5

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found. Add it to your .env file.")

#for hybrid retriever
HYBRID_ENABLED = False  # Set to True to enable hybrid retriever (semantic + BM25)
FETCH_K = 10    #Retrieves up to 10 candidates from each retrieval method
SEMANTIC_WEIGHT = 1.0  #how  much contibutes to final hybrid score from semantic retriever
KEYWORD_WEIGHT = 0.3   # how much contributes to final hybrid score from keyword retriever
RRF_K = 60