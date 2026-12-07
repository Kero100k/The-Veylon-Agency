# Changelog

## 0.4.1 - 6 Dec 2026
- First real coder run on llama3.2:3b: it wrote the file 8/8 times but wrote `<tool>run_python sum.py</tool>` (no brackets), so nothing ran 0/8, and it asked for approval in words. The run check correctly reported "untested"
- Core loop accepts near-miss tool calls (`name arg`, `name: arg`, missing closing bracket) for real tools only, and saves them in the proper format
- A tool call that still can't be read gets up to two private reminders; the mistake and the reminder are not kept in the saved conversation
- Coder prompt shows the exact `run_python(...)` call and says the program asks for approval, so never ask in words
- 86 tests

## 0.4.0 - 6 Dec 2026
- Researcher confirmed on llama3.2:3b after the fallback fix: 14/14 correct, 14/14 pages read, 0 invented links
- Added the coder agent: write, read and list files in `workspace/coder/`, and run Python only after you approve the exact code
- Sandbox: files cannot leave the folder, 10-second timeout, no keyboard input, stripped environment, capped output. It protects against accidents, not malicious code
- The coder's answer always ends with a run check (ran successfully / failed / timed out / not run / untested)
- `python -m agents.coder.evaluate --auto-approve`: 8 small tasks with known outputs; refuses to run without the flag
- 77 tests

## 0.3.2 - 6 Dec 2026
- Evaluation on llama3.2:3b with the stricter scoring: 14/14 correct, 14/14 supported by retrieved text, 13/14 pages read, 0 invented links. The three similar-name traps (Pride and Prejudice and Zombies, Cairo Illinois, Peace of Augsburg) are fixed
- If the chosen page can't be read (blocked, empty), the agent now tries the next best result, up to three pages. Before, the model narrated the failure in its answer ("I'll try again with a different approach")
- 54 tests

## 0.3.1 - 5 Dec 2026
- Evaluation on llama3.2:3b: 12/14, with 14/14 pages read and no invented links. The 12 was generous: one "correct" answer was about a parody novel. Reading the top hit misled the model on Cairo (Illinois), the Peace of Westphalia (Augsburg) and Pride and Prejudice (Zombies)
- The agent now reads the result whose title best matches the question (`pick_result`), not just the first one; ties keep the search ranking
- Prompt asks the model to check the page is about the same person, place or event
- Evaluation questions can list wrong-topic patterns, so an answer about the wrong thing is no longer counted correct
- 52 tests

## 0.3.0 - 5 Dec 2026
- Ground test on llama3.2:3b: used the answer when it was in the search result (3/3) but never opened a page when it had to (0/3); it wrote "I'll fetch it" and stopped
- Researcher now reads the top search result in code before the model answers; the model works from page text it is given
- Core `opening_calls` is now a step-by-step plan: `fn(user_text, trace) -> (tool, arg) or None`, capped at 4 steps
- Prompt updated to say the search and top page are already provided
- 47 tests

## 0.2.1 - 5 Dec 2026
- Researcher ground test: six questions about invented facts, so answers can only come from search results or a page the model opens (`python -m agents.researcher.groundtest`)
- Evaluation reports `supported` (the right fact was in the retrieved text), because 14/14 correct on easy questions only showed the model remembered them
- Search queries lose leading question words ("What is the capital of Australia?" searches for "capital of Australia")
- Evaluation and ground-test runs log to separate folders, so training logs stay clean
- 45 tests

## 0.2.0 - 4 Dec 2026
- Found in the first real run: llama3.2:3b never called a tool and made up its sources, and the evaluation still scored 10/10
- Core agent loop gained two hooks: `opening_calls` (tools run in code before the model answers) and `finalize` (check the final answer); `last_raw` keeps the model's original answer
- Researcher: a search always runs first; invented links are removed; the `Sources:` line is rebuilt from pages really read, or says only search results were seen
- Evaluation rewritten: reports correct, read a page, and invented links instead of counting any URL as cited; 14 questions
- 39 tests

## 0.1.1 - 4 Dec 2026
- Added `docs/ARCHITECTURE.md`: the eight-agent map, star topology rules, example workflows and build order
- README lists all planned agents

## 0.1.0 - 4 Dec 2026
- Shared `core`: agent loop, tools with `subset()`, memory, feedback, Ollama brain with per-agent role prompts, shared CLI
- Researcher agent: `search` (ddgs with Wikipedia fallback), `fetch`, `wiki`, and a 10-question evaluation
- Researcher safety: only public http(s) addresses, redirects re-checked, read-only tools
- `agents/_template` for new agents
- 29 tests
