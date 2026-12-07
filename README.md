# The Veylon Agency

Small, single-purpose AI agents that run on your own PC with local models from [Ollama](https://ollama.com). Each agent does one job well, shares one core, and can be built and tested on its own. A manager agent will later hand tasks to the right one.

| Agent | Job | Status |
|---|---|---|
| `manager` | Central coordinator and the only agent that talks to you | Planned |
| `coder` | Coding, debugging, testing and technical execution | Ready (v1) |
| `planner` | Strategy, task breakdowns, milestones, priorities | Planned |
| `researcher` | Searches the web, reads pages, answers with sources | Ready |
| `critic` | Challenges assumptions and reviews other agents' work | Planned |
| `security` | Security reviews, permission checks, risk assessment | Planned |
| `observer` | Monitors agent activity, health, failures and progress | Planned |
| `teacher` | Explains concepts and builds learning paths | Planned |

All requests to specialists go through the manager. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Features

- One shared core: agent loop, tool registry, memory, feedback logging and an Ollama brain
- Each agent only gets the tools it needs, and keeps its own memory and logs
- Learns from your corrections: `/fix <better answer>` is used the next time you ask the same thing
- Every conversation, including tool calls and results, is saved so it can become training data later
- The researcher searches and reads the best-matching result in code before the model answers, removes any link the model made up, and rebuilds its `Sources:` line from pages it really read
- The researcher is read-only and cannot reach addresses on your own network
- Runs fully offline except for web search, and needs no API keys

## Requirements

- Python 3.10 or newer (3.12 recommended)
- Ollama, with a model that fits your GPU (about 3B parameters for 4 GB of VRAM)
- No PyTorch needed

## Installation

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install ddgs
ollama pull llama3.2:3b
ollama list
```

`llama3.2:3b` is only an example. Use any model from `ollama list`, and pass its exact name as `--model` below. `ddgs` provides web search and is optional: without it the researcher falls back to searching Wikipedia.

## Usage

Ask the researcher a question:

```powershell
python -m agents.researcher --model llama3.2:3b "Who wrote Pride and Prejudice?"
```

Or start a chat:

```powershell
python -m agents.researcher --model llama3.2:3b
```

| Command | What it does |
|---|---|
| `/good`, `/bad` | Rate the last answer |
| `/fix <answer>` | Teach the correct answer for the last question |
| `/tools` | List this agent's tools |
| `/exit` | Quit |

### Measure how well it works

```powershell
python -m agents.researcher.evaluate --model llama3.2:3b
```

This asks 14 factual questions (three of them have a similar-named trap, such as a parody novel with the same title) and reports how many answers were correct, how many were supported by text the agent actually retrieved, how often it read a page, and how many links the model invented (the guard removes them from the final answer). Easy questions are answered correctly from memory, so "correct" alone says little: "supported" and "read a page" show whether it really researched.

### Check that it uses what it finds

```powershell
python -m agents.researcher.groundtest --model llama3.2:3b
```

Every question is about something invented (a made-up country, institute or mountain), so the answer can't come from the model's memory. It must come from the search result or from the page. In three cases the search result contains the answer, and in three the answer is only on the page the agent read, so the model has to use that page text. The web is simulated, so this needs no internet and runs the same way each time. Use it to compare models.

The evaluation and the ground test log to `data/researcher-eval` and `data/researcher-test`, so your real `data/researcher` logs stay clean.

### Use the coder

```powershell
python -m agents.coder --model llama3.2:3b "Write a script that prints the sum of the numbers from 1 to 100"
```

The coder writes files in `workspace/coder/`. Before it runs anything, it shows you the exact code and asks `Run it? [y/N]`. Anything other than `y` means no, and nothing runs. Scripts run with a 10-second limit, no keyboard input, a stripped-down environment and capped output, and the final answer always says whether the code was actually run.

This protects against accidents, not against a malicious script: a script you approve can still do anything your user account can do. Read the code before you say yes.

To score a model as a coder, run the evaluation. It runs the model's code **without asking you**, so read its warning first (`--help`):

```powershell
python -m agents.coder.evaluate --model llama3.2:3b --auto-approve
```

## How it works

```
question -> search (code) -> read the best-matching result (code) -> brain (Ollama model) -> answer -> source check (code) -> final answer
```

The brain writes tool calls as `<tool>name(argument)</tool>`. The loop runs the tool, gives the result back, and repeats until the model answers or the step limit is reached. Small models often get the format slightly wrong (for example `<tool>run_python sum.py</tool>`, without brackets). Those near-misses are accepted for tools that exist, and a call that still can't be read gets up to two private reminders that are not saved in the conversation.

Small models often skip their tools, answer from memory with made-up sources, or say "I'll fetch that page" and never do it. So the steps that matter run in code: the search and reading a result happen before the model answers (the result whose title best matches the question, because the top hit is sometimes a similar-named page such as Cairo, Illinois), and afterwards every link in the answer is checked against what the agent really saw. Unverified links are removed, and the `Sources:` line says whether pages were read or only search results. If a page can't be read, the next best result is tried (up to three pages). The model can still search again or fetch other pages itself.

The researcher has three read-only tools: `search`, `fetch` and `wiki`. Web pages are untrusted, so it has no tool that writes files or runs code. Every URL, including redirects, must resolve to a public address, which blocks attempts to reach your router or other local services.

## Adding an agent

1. Copy `agents/_template` to `agents/<name>`.
2. In the copy, change `"template"` in `__main__.py` to the new name (it names the agent's data folder).
3. Write its job in `prompt.py`, and give it only the tools it needs in `tools.py`.
4. Run it with `python -m agents.<name> --model NAME`.

## Project structure

```
core/
  agent.py          the agent loop
  ollama_brain.py   the Ollama brain
  tools.py          tool registry (with subset() for limited toolboxes)
  basic_tools.py    calculator, time, memory tools any agent can opt into
  memory.py         long-term memory (JSONL)
  feedback.py       chat log and corrections
  format.py         conversations as training text
  cli.py            command-line wrapper shared by all agents
agents/
  researcher/       web search, page reading, Wikipedia, source checks, evaluation, ground test
  coder/            sandbox folder, approved code running, run-status check, evaluation
  _template/        copy this to start a new agent
docs/               ARCHITECTURE.md: the agent map, rules and build order
tests/              86 unit tests (no network and no model needed)
data/<agent>/       each agent's memory and logs (created on first run)
```

## Tests

```powershell
python -m unittest discover -s tests -t .
```

The tests use a fake Ollama server and a fake web, so they need no model or internet connection.

## Roadmap

- [x] Shared core and agent template
- [x] Researcher agent
- [x] Coder agent (every run needs your approval)
- [ ] Manager agent with delegation, a delegation log and a permission table
- [ ] Observer, security policy checks, planner and teacher
- [ ] Critic and multi-agent workflows
- [ ] Teacher mode: turn saved conversations into training data
- [ ] Local web UI
- [ ] Voice input and output

## Changelog

See [CHANGELOG.md](CHANGELOG.md).
