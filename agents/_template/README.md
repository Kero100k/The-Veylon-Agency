# Agent template

To make a new agent:

1. Copy this folder and rename it (for example `agents/coder`).
2. In the copy, change `"template"` in `__main__.py` to the new name. The name is also used for the agent's data folder.
3. Write its job in `prompt.py` and give it only the tools it needs in `tools.py`.
4. Run it: `python -m agents.coder --model NAME`
5. Add tests for its tools in `tests/`.
