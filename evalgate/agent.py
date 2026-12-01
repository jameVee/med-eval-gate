"""The demo "agent under test": one system prompt plus one model.

In a real project this would be an adapter around your production agent
(HTTP endpoint, LangGraph graph, ...). The gate only needs `answer(question)`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .llm import ChatModel


class Agent:
    def __init__(self, llm: ChatModel, model: str, system_prompt: str):
        self.llm = llm
        self.model = model
        self.system_prompt = system_prompt.strip()

    @classmethod
    def from_file(cls, llm: ChatModel, model: str, prompt_path: Path) -> "Agent":
        return cls(llm, model, Path(prompt_path).read_text(encoding="utf-8"))

    @property
    def prompt_hash(self) -> str:
        return hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest()[:8]

    def answer(self, question: str) -> str:
        return self.llm.chat(
            self.model,
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": question},
            ],
            temperature=0.0,
            max_tokens=600,
        ).strip()
