from core.basic_tools import current_time
from core.tools import Tools


def build_tools(memory=None, workspace=None) -> Tools:
    """Give this agent ONLY the tools its job needs. Add yours below."""
    tools = Tools()
    tools.register("time", current_time, "current date and time")
    return tools
