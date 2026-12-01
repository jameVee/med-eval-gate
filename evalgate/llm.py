"""Minimal chat client for any OpenAI-compatible endpoint, with a disk cache.

The cache key covers model, messages and sampling params, so re-running the
gate with an unchanged prompt costs zero API calls and gives identical answers
(which also removes run-to-run noise from the CI gate).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Protocol


class ChatModel(Protocol):
    def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 700,
        json_mode: bool = False,
    ) -> str: ...


class LLM:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        cache_dir: Path | None = None,
        min_interval: float = 0.0,
        rate_limit_retries: int = 6,
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self.rate_limit_retries = rate_limit_retries
        self._client = None
        self._last_call = 0.0
        self.api_calls = 0
        self.cache_hits = 0

    @property
    def client(self):
        if self._client is None:
            if not self.api_key:
                raise RuntimeError(
                    "No LLM API key. Set GEMINI_API_KEY (free at https://aistudio.google.com/apikey) "
                    "or LLM_API_KEY in your environment or .env file."
                )
            from openai import OpenAI

            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, max_retries=3, timeout=120)
        return self._client

    def _pace(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _create(self, **kwargs):
        """Call the API; on rate limits (429) or overload (5xx) wait in growing steps."""
        from openai import APIConnectionError, InternalServerError, RateLimitError

        for attempt in range(self.rate_limit_retries + 1):
            self._pace()
            try:
                return self.client.chat.completions.create(**kwargs)
            except (RateLimitError, InternalServerError, APIConnectionError) as exc:
                if attempt == self.rate_limit_retries:
                    raise
                delay = 15 * (attempt + 1)
                print(f"[llm] {type(exc).__name__}, retrying in {delay}s", file=sys.stderr)
                time.sleep(delay)

    def chat(self, model, messages, *, temperature=0.0, max_tokens=700, json_mode=False) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "json_mode": json_mode,
        }
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if path and path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["content"]

        kwargs = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._create(**kwargs)
        content = resp.choices[0].message.content or ""
        self.api_calls += 1
        if path and content:
            path.write_text(json.dumps({"request": payload, "content": content}, ensure_ascii=False), encoding="utf-8")
        return content
