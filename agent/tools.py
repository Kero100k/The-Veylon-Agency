"""Tools the agent can call. Each tool takes one string and returns a string.

To add a tool: write a function, then register it in `build_default_tools`.
"""
import ast
import operator as op
from datetime import datetime
from pathlib import Path

_OPS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow,
    ast.USub: op.neg, ast.UAdd: op.pos,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def calc(expr: str) -> str:
    """Safe arithmetic (no eval of arbitrary code)."""
    value = _eval(ast.parse(expr.strip().replace("^", "**"), mode="eval").body)
    if isinstance(value, float):
        return str(round(value, 10)).rstrip("0").rstrip(".")
    return str(value)


def current_time(_: str = "") -> str:
    return datetime.now().strftime("%A, %d %B %Y, %H:%M")


class Tools:
    def __init__(self):
        self._tools = {}

    def register(self, name, func, description):
        self._tools[name] = (func, description)

    def run(self, name: str, arg: str) -> str:
        if name not in self._tools:
            return f"error: unknown tool '{name}'"
        try:
            return str(self._tools[name][0](arg))
        except Exception as e:  # tools must never crash the agent
            return f"error: {e}"

    def describe(self) -> str:
        return "\n".join(f"  {n}: {d}" for n, (_, d) in self._tools.items())


def build_default_tools(memory, workspace) -> Tools:
    workspace = Path(workspace).resolve()
    tools = Tools()

    def read_file(name: str) -> str:
        path = (workspace / name.strip()).resolve()
        if workspace not in path.parents:
            raise PermissionError("can only read files inside the workspace folder")
        return path.read_text(encoding="utf-8")[:2000]

    def remember(text: str) -> str:
        return "stored" if memory.add(text) else "already known"

    def recall(query: str) -> str:
        found = memory.search(query)
        return "\n".join(found) if found else "nothing found"

    tools.register("calc", calc, "arithmetic, e.g. calc(2*(3+4))")
    tools.register("time", current_time, "current date and time")
    tools.register("remember", remember, "store a fact in long-term memory")
    tools.register("recall", recall, "search long-term memory")
    tools.register("read_file", read_file, "read a text file from the workspace folder")
    return tools
