"""One command-line wrapper shared by every agent, so an agent's __main__.py is a few lines."""
import argparse
from pathlib import Path

from core.agent import Agent
from core.feedback import Journal
from core.memory import Memory
from core.ollama_brain import DEFAULT_HOST, OllamaBrain, OllamaError

ROOT = Path(__file__).resolve().parent.parent


def build_agent(name, role, build_tools, model, host=DEFAULT_HOST, max_steps=6, check=True, **agent_kwargs) -> Agent:
    """Each agent gets its own memory, logs (data/<name>/) and workspace (workspace/<name>/)."""
    memory = Memory(ROOT / "data" / name / "memory.jsonl")
    journal = Journal(ROOT / "data" / name)
    tools = build_tools(memory, ROOT / "workspace" / name)
    brain = OllamaBrain(model, host, tools.describe(), role=role)
    if check:
        brain.check()
    return Agent(brain, memory, tools, journal, max_steps=max_steps, **agent_kwargs)


def run_agent_cli(name, role, build_tools, description, argv=None, **agent_kwargs):
    p = argparse.ArgumentParser(prog=f"python -m agents.{name}", description=description)
    p.add_argument("question", nargs="*", help="ask once and exit; leave empty for a chat")
    p.add_argument("--model", required=True, help="Ollama model name (see `ollama list`)")
    p.add_argument("--host", default=DEFAULT_HOST)
    a = p.parse_args(argv)
    try:
        agent = build_agent(name, role, build_tools, a.model, a.host, **agent_kwargs)
    except OllamaError as e:
        raise SystemExit(str(e))

    if a.question:
        try:
            print(agent.ask(" ".join(a.question)))
        except OllamaError as e:
            raise SystemExit(str(e))
        return
    print(f"{name} ready. Commands: /good  /bad  /fix <answer>  /tools  /exit")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/exit":
            break
        if text == "/tools":
            print(agent.tools.describe())
        elif text in ("/good", "/bad"):
            print(agent.rate(text[1:]))
        elif text.startswith("/fix "):
            print(agent.rate("bad", correction=text[5:].strip()))
        else:
            try:
                print(f"{name}>", agent.ask(text))
            except OllamaError as e:
                print(f"{name}> (brain error)", e)
