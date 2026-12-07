"""The tool registry. A tool is a function that takes one string and returns a string.

Each agent builds its own Tools object, so it can only use the tools it was given.
"""


class Tools:
    def __init__(self):
        self._tools = {}

    def register(self, name, func, description):
        self._tools[name] = (func, description)

    def names(self) -> list:
        return list(self._tools)

    def subset(self, names):
        """A new Tools with only the named tools (how you give an agent a limited toolbox)."""
        out = Tools()
        for n in names:
            if n not in self._tools:
                raise KeyError(f"unknown tool '{n}'")
            out._tools[n] = self._tools[n]
        return out

    def run(self, name: str, arg: str) -> str:
        if name not in self._tools:
            return f"error: unknown tool '{name}'"
        try:
            return str(self._tools[name][0](arg))
        except Exception as e:  # a failing tool must never crash the agent
            return f"error: {e}"

    def describe(self) -> str:
        return "\n".join(f"  {n}: {d}" for n, (_, d) in self._tools.items())
