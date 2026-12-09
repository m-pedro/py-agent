import json
import os
from typing import Any, Callable, Dict, List
import urllib.request

from agent.core import Message

Transport = Callable[[str, Dict[str, str], Dict[str, Any]], Dict[str, Any]]


def _default_transport(url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


class OpenAICompatibleLLM:
    """Zero-dependency client for any OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1/chat/completions",
        transport: Transport = _default_transport,
    ) -> None:
        if not api_key:
            raise ValueError("LLM_API_KEY is required for OpenAICompatibleLLM.")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self._transport = transport

    @classmethod
    def from_env(cls) -> "OpenAICompatibleLLM":
        api_key = os.environ.get("LLM_API_KEY", "").strip()
        model = os.environ.get("LLM_MODEL", "gpt-4o-mini").strip()
        base_url = os.environ.get(
            "LLM_BASE_URL",
            "https://api.openai.com/v1/chat/completions",
        ).strip()
        return cls(api_key=api_key, model=model, base_url=base_url)

    def generate(self, messages: List[Message]) -> str:
        formatted = [
            {"role": "user" if m.role == "tool" else m.role, "content": m.content}
            for m in messages
        ]
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "messages": formatted}
        response = self._transport(self.base_url, headers, payload)
        return response["choices"][0]["message"]["content"]
