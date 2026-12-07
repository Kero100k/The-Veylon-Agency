"""How a conversation is written as text for training your own model.

    <|user|>what is 6*7<|assistant|><tool>calc(6*7)</tool><|result|>calc: 42<|assistant|>42<|endoftext|>

Every marker is one reserved token in the BPE tokenizer.
"""

ROLE_TOKEN = {"user": "<|user|>", "assistant": "<|assistant|>", "tool": "<|result|>"}


def trace_to_text(trace) -> str:
    return "".join(ROLE_TOKEN[m["role"]] + m["content"] for m in trace) + "<|endoftext|>"
