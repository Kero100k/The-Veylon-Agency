"""Character-level tokenizer: every distinct character is one token.

Simple on purpose. A character vocabulary is tiny (~65 for English text), which
keeps your first model small. Later you can replace this with BPE as long as
it keeps the same interface: encode, decode, vocab_size, save, load.
"""
import json
from pathlib import Path


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str, skip_unknown: bool = False) -> list:
        if skip_unknown:
            return [self.stoi[c] for c in text if c in self.stoi]
        return [self.stoi[c] for c in text]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def save(self, path):
        Path(path).write_text(json.dumps(self.chars, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
