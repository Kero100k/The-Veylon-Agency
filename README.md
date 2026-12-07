# The Veylon Agency

Small, single-purpose AI agents that run on your own PC with local models from [Ollama](https://ollama.com). Each agent does one job well, shares one core, and can be built and tested on its own. A manager agent will later hand tasks to the right one.

| Agent | Job | Status |
|---|---|---|
| `manager` | Central coordinator and the only agent that talks to you | Planned |
| `coder` | Coding, debugging, testing and technical execution | Planned |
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

This asks 10 factual questions and reports how many answers were correct, cited a URL and used the tools. Run it again after changing the model, prompt or tools to see whether things improved.

## How it works

```
question -> brain (Ollama model) -> <tool>search(...)</tool> -> result -> <tool>fetch(url)</tool> -> result -> answer with sources
```

The brain writes tool calls as `<tool>name(argument)</tool>`. The loop runs the tool, gives the result back, and repeats until the model answers or the step limit is reached.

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
  researcher/       web search, page reading, Wikipedia, evaluation
  _template/        copy this to start a new agent
docs/               ARCHITECTURE.md: the agent map, rules and build order
tests/              29 unit tests (no network and no model needed)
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
- [ ] Coder agent with a sandboxed code-running tool
- [ ] Manager agent with delegation, a delegation log and a permission table
- [ ] Observer, security policy checks, planner and teacher
- [ ] Critic and multi-agent workflows
- [ ] Teacher mode: turn saved conversations into training data
- [ ] Local web UI
- [ ] Voice input and output

## Changelog

See [CHANGELOG.md](CHANGELOG.md).
