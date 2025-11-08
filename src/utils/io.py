"""
I/O utilities for saving and loading data.
"""

import json
from pathlib import Path
from typing import Any, Dict, List


def save_json(path: Path, data: Dict, indent: int = 2):
    """Save data as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_json(path: Path) -> Dict:
    """Load JSON data."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_jsonl(path: Path, data: List[Dict]):
    """Save data as JSONL (one JSON per line)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def load_jsonl(path: Path) -> List[Dict]:
    """Load JSONL data."""
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def save_text(path: Path, lines: List[str]):
    """Save lines of text to file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for line in lines:
            f.write(line.strip() + '\n')


def load_text(path: Path) -> List[str]:
    """Load lines of text from file."""
    with open(path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

