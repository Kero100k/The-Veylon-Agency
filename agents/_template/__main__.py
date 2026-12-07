from agents._template.prompt import ROLE
from agents._template.tools import build_tools
from core.cli import run_agent_cli

if __name__ == "__main__":
    run_agent_cli("template", ROLE, build_tools, "A starter agent. Copy this folder to make your own.")
