"""
Storage for golden sets and reports (JSON files).

This is the ONLY file that touches storage. To move to MongoDB later,
rewrite these three functions and nothing else needs to change.
"""
import json
from pathlib import Path
from typing import Any

from backend.config import EVAL_DATA_DIR


def _path(name: str) -> Path:
    return EVAL_DATA_DIR / f"{Path(name).stem}.json"


def save_json(name: str, data: Any) -> Path:
    path = _path(name)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_json(name: str) -> Any:
    path = _path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Generate the golden set first.")
    return json.loads(path.read_text(encoding="utf-8"))


def list_sets() -> list[str]:
    return sorted(p.stem for p in EVAL_DATA_DIR.glob("*.json"))