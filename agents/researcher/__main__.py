from agents.researcher.guards import opening_steps, verify_sources
from agents.researcher.prompt import ROLE
from agents.researcher.tools import build_tools
from core.cli import run_agent_cli

if __name__ == "__main__":
    run_agent_cli("researcher", ROLE, build_tools, "Answers questions by searching the web and reading pages, and cites its sources.",
                  opening_calls=opening_steps, finalize=verify_sources)
