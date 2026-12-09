import ast
from dataclasses import dataclass
from datetime import datetime, timezone
import operator
from typing import Callable, Dict

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    raise ValueError("Unsupported expression")


def calculator_tool(expression: str) -> str:
    tree = ast.parse(expression.strip(), mode="eval")
    result = _safe_eval(tree.body)
    return str(int(result) if result.is_integer() else result)


def clock_tool(_: str = "") -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    func: Callable[[str], str]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def run(self, name: str, arg: str) -> str:
        if name not in self._tools:
            return f"Error: unknown tool '{name}'"
        try:
            return self._tools[name].func(arg)
        except Exception as exc:
            return f"Error: {exc}"

    def describe(self) -> str:
        lines = [f"- {t.name}: {t.description}" for t in self._tools.values()]
        return "\n".join(lines)


def default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool("calculator", "Evaluate a math expression, e.g. 2 + 2 * 3", calculator_tool))
    registry.register(Tool("clock", "Return the current UTC timestamp", clock_tool))
    return registry
