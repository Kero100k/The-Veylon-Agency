# Kero Agent (Phase 0)

A local AI agent skeleton: **body first, brain swappable**.

## Run
    python main.py            # no dependencies, Python 3.10+
    python -m unittest discover -s tests -t .

Commands: `/good`, `/bad`, `/fix <better answer>`, `/tools`, `/exit`

## Layout
| File | Job |
|---|---|
| `agent/core.py` | The loop: brain -> tool calls -> results -> answer |
| `agent/brain.py` | `RuleBrain` (Phase 0). Replace with your own trained model in Phase 1 |
| `agent/tools.py` | calc, time, remember, recall, read_file. Add your own here |
| `agent/memory.py` | Long-term facts in `data/memory.jsonl` (keyword search for now) |
| `agent/feedback.py` | Logs chats and your ratings/fixes to `data/*.jsonl` |

## The contract that makes upgrades easy
A brain is any object with `respond(history, memories) -> str`, returning either
plain text or tool calls like `<tool>calc(2+2)</tool>`.
Your future transformer will be trained to produce exactly this format.

## Roadmap
- [x] Phase 0: agent loop, tools, memory, feedback logging
- [ ] Phase 1: tokenizer + your own small transformer, trained on your GPU
- [ ] Phase 2: fine-tune it on chats and tool-call examples (`data/chats.jsonl`)
- [ ] Phase 3: better retrieval (embeddings)
- [ ] Phase 4: weekly retrain from your /fix corrections + an eval set

scraped idea saved for later use 
