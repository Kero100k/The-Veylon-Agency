from core.tools import Tools
from agents.researcher.web import Web


def build_tools(memory=None, workspace=None, web=None) -> Tools:
    """Read-only on purpose: the researcher reads untrusted web pages, so it gets no way to
    write files, run code or change anything."""
    web = web or Web()
    tools = Tools()
    tools.register("search", web.search, "web search; returns numbered results with titles, URLs and snippets")
    tools.register("fetch", web.fetch, "read the text of a web page, given its full URL")
    tools.register("wiki", web.wiki, "short Wikipedia summary of a topic")
    return tools
