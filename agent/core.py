from dataclasses import dataclass
from typing import List, Protocol


@dataclass(frozen=True)
class Message:
    role: str  # "system", "user", or "assistant"
    content: str


class LLMBackend(Protocol):
    def generate(self, messages: List[Message]) -> str:
        ...


class MockLLM:
    """Deterministic local backend for testing the agent loop without API keys."""

    def generate(self, messages: List[Message]) -> str:
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"),
            "",
        )
        return f"[MockLLM] Received ({len(messages)} msgs in context): {last_user}"


class Agent:
    def __init__(self, llm: LLMBackend, system_prompt: str = "You are a helpful AI agent.") -> None:
        self.llm = llm
        self.history: List[Message] = [Message(role="system", content=system_prompt)]

    def step(self, user_input: str) -> str:
        self.history.append(Message(role="user", content=user_input))
        reply = self.llm.generate(self.history)
        self.history.append(Message(role="assistant", content=reply))
        return reply
