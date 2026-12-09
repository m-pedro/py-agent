from dataclasses import dataclass
from pathlib import Path
import re
from typing import List, Protocol

from agent.tools import ToolRegistry

_ACTION_RE = re.compile(r"^Action:\s*(\w+)\((.*)\)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Message:
    role: str  # "system", "user", "assistant", or "tool"
    content: str


class LLMBackend(Protocol):
    def generate(self, messages: List[Message]) -> str:
        ...


class MockLLM:
    """Deterministic local backend that supports ReAct tool calls for testing."""

    def generate(self, messages: List[Message]) -> str:
        last = messages[-1]
        if last.role == "tool" and last.content.startswith("Observation: "):
            result = last.content.removeprefix("Observation: ")
            return f"Final Answer: {result}"

        if last.role == "user" and last.content.lower().startswith("calc:"):
            expr = last.content.split(":", 1)[1].strip()
            return f"Thought: I should use the calculator.\nAction: calculator({expr})"

        return f"[MockLLM] Received ({len(messages)} msgs in context): {last.content}"


class Agent:
    def __init__(
        self,
        llm: LLMBackend,
        system_prompt: str = "You are a helpful AI agent.",
        tools: ToolRegistry | None = None,
        max_steps: int = 5,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        full_prompt = system_prompt
        if tools is not None:
            full_prompt += f"\n\nAvailable tools:\n{tools.describe()}"
        self.history: List[Message] = [Message(role="system", content=full_prompt)]

    def step(self, user_input: str) -> str:
        self.history.append(Message(role="user", content=user_input))

        for _ in range(self.max_steps):
            reply = self.llm.generate(self.history)
            self.history.append(Message(role="assistant", content=reply))

            match = _ACTION_RE.search(reply) if self.tools is not None else None
            if not match:
                return reply

            tool_name, tool_arg = match.group(1), match.group(2)
            observation = self.tools.run(tool_name, tool_arg)
            self.history.append(Message(role="tool", content=f"Observation: {observation}"))

        return "Error: reached max reasoning steps without a final answer."

    def save(self, path: Path) -> None:
        from agent.memory import save_history
        save_history(path, self.history)

    def load(self, path: Path) -> bool:
        from agent.memory import load_history
        loaded = load_history(path)
        if not loaded:
            return False
        self.history = loaded
        return True
