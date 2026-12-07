"""Everything the agent needs to learn from you, saved as JSONL.

- chats.jsonl:     every exchange (future training data for your own model)
- feedback.jsonl:  your /good, /bad and /fix ratings
- Corrections you give with /fix are used immediately: if you ask the same
  thing again, the agent answers with your correction.
"""
import json
import re
import time
from pathlib import Path


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


class Journal:
    def __init__(self, data_dir):
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.chats = self.dir / "chats.jsonl"
        self.feedback = self.dir / "feedback.jsonl"

    def _append(self, path, obj):
        obj["ts"] = time.time()
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def log_turn(self, prompt, response, trace=None):
        row = {"prompt": prompt, "response": response}
        if trace:
            row["trace"] = trace
        self._append(self.chats, row)

    def log_feedback(self, prompt, response, rating, correction=None):
        self._append(self.feedback, {
            "prompt": prompt, "response": response,
            "rating": rating, "correction": correction,
        })

    def find_correction(self, prompt):
        """Latest correction you gave for this exact prompt, if any."""
        if not self.feedback.exists():
            return None
        key, found = normalize(prompt), None
        for line in self.feedback.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("correction") and normalize(row["prompt"]) == key:
                found = row["correction"]
        return found
