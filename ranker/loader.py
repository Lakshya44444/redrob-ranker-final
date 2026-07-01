"""Streaming loader for the candidate pool (.jsonl or .jsonl.gz)."""

import gzip
import io
import json
from typing import Dict, Iterator


def open_text(path: str) -> io.TextIOBase:
    """Open a .jsonl or .jsonl.gz file as a UTF-8 text stream."""
    if str(path).endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def iter_candidates(path: str) -> Iterator[Dict]:
    """Yield candidate dicts one at a time (constant memory for parsing)."""
    with open_text(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_candidates(path: str) -> list:
    """Load all candidates into a list. ~100K records fits comfortably in 16GB."""
    return list(iter_candidates(path))
