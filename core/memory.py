"""Long-term memory: facts the agent was told to remember.

Stored as one JSON object per line (JSONL) so the file is human-readable and
easy to turn into training data later. Retrieval is simple keyword overlap.
Phase 3 can swap `search` for embeddings without changing anything else.
"""
import json
import re
import time
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "i", "my", "me", "you", "your",
    "to", "of", "and", "or", "in", "on", "it", "that", "this", "do", "does",
    "what", "about", "know", "for", "with", "at", "be",
}


def tokens(text: str) -> set:
    return {w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS}


class Memory:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.facts = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.facts.append(json.loads(line))

    def add(self, text: str) -> bool:
        """Store a fact. Returns False if it was already known."""
        text = text.strip()
        if not text or any(f["text"].lower() == text.lower() for f in self.facts):
            return False
        entry = {"ts": time.time(), "text": text}
        self.facts.append(entry)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return True

    def search(self, query: str, k: int = 3) -> list:
        q = tokens(query)
        scored = []
        for fact in self.facts:
            score = len(q & tokens(fact["text"]))
            if score > 0:
                scored.append((score, fact["ts"], fact["text"]))
        scored.sort(reverse=True)  # best score first, newest breaks ties
        return [text for _, _, text in scored[:k]]
