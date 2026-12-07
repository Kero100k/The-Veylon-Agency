"""Small general-purpose tools any agent can opt into."""
import ast
import operator as op
from datetime import datetime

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
    """Safe arithmetic (never runs arbitrary code)."""
    value = _eval(ast.parse(expr.strip().replace("^", "**"), mode="eval").body)
    if isinstance(value, float):
        return str(round(value, 10)).rstrip("0").rstrip(".")
    return str(value)


def current_time(_: str = "") -> str:
    return datetime.now().strftime("%A, %d %B %Y, %H:%M")


def add_memory_tools(tools, memory):
    """Give an agent `remember` and `recall` backed by its own memory file."""
    def remember(text: str) -> str:
        return "stored" if memory.add(text) else "already known"

    def recall(query: str) -> str:
        found = memory.search(query)
        return "\n".join(found) if found else "nothing found"

    tools.register("remember", remember, "store a fact in long-term memory")
    tools.register("recall", recall, "search long-term memory")
