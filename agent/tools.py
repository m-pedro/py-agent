import ast
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
import operator
from pathlib import Path
import re
from typing import Callable, Dict
from urllib.parse import urlparse
import urllib.request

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


def read_file_tool(
    file_path: str,
    base_dir: Path | None = None,
    max_chars: int = 4000,
) -> str:
    root = (base_dir or Path.cwd()).resolve()
    target = (root / file_path.strip()).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Access denied: path escapes allowed directory.")
    if not target.is_file():
        raise FileNotFoundError(f"File not found: {file_path.strip()}")

    content = target.read_text(encoding="utf-8", errors="replace")
    if len(content) > max_chars:
        return content[:max_chars] + "\n... [truncated]"
    return content


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style"}:
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style"}:
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._parts.append(data)

    def get_text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self._parts)).strip()


def _default_http_fetch(url: str, timeout: int = 10) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "py-agent/0.2"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_url_tool(
    url: str,
    max_chars: int = 4000,
    fetcher: Callable[[str], str] = _default_http_fetch,
) -> str:
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Invalid URL: only http:// and https:// URLs are allowed.")

    raw = fetcher(cleaned)
    parser = _TextExtractor()
    parser.feed(raw)
    text = parser.get_text()
    if len(text) > max_chars:
        return text[:max_chars] + "... [truncated]"
    return text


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


def default_registry(base_dir: Path | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool("calculator", "Evaluate a math expression, e.g. 2 + 2 * 3", calculator_tool))
    registry.register(Tool("clock", "Return the current UTC timestamp", clock_tool))
    registry.register(
        Tool(
            "read_file",
            "Read a local text file relative to the workspace directory",
            lambda p: read_file_tool(p, base_dir=base_dir),
        )
    )
    registry.register(
        Tool("fetch_url", "Fetch and extract text from an http(s) web page", fetch_url_tool)
    )
    return registry
