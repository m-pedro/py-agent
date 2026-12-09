import json
from pathlib import Path
from typing import List

from agent.core import Message


def save_history(path: Path, messages: List[Message]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [{"role": m.role, "content": m.content} for m in messages]
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_history(path: Path) -> List[Message]:
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [Message(role=item["role"], content=item["content"]) for item in raw]
