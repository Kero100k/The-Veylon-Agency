"""Run the agent:  python main.py"""
from pathlib import Path

from agent.brain import RuleBrain
from agent.core import Agent
from agent.feedback import Journal
from agent.memory import Memory
from agent.tools import build_default_tools

ROOT = Path(__file__).parent


def build_agent() -> Agent:
    memory = Memory(ROOT / "data" / "memory.jsonl")
    journal = Journal(ROOT / "data")
    tools = build_default_tools(memory, ROOT / "workspace")
    return Agent(RuleBrain(), memory, tools, journal)


def main():
    agent = build_agent()
    print("Agent ready. Commands: /good  /bad  /fix <answer>  /tools  /exit")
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
        elif text == "/good":
            print(agent.rate("good"))
        elif text == "/bad":
            print(agent.rate("bad"))
        elif text.startswith("/fix "):
            print(agent.rate("bad", correction=text[5:].strip()))
        else:
            print("agent>", agent.ask(text))


if __name__ == "__main__":
    main()
