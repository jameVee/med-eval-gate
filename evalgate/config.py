"""Runtime settings, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    agent_model: str
    judge_model: str
    embed_model: str
    cache_dir: Path
    gold_path: Path
    thresholds_path: Path
    prompt_path: Path
    min_pass_rate: float
    max_drop: float
    max_criterion_drop: float
    max_sim_drop: float
    min_interval: float

    @classmethod
    def load(cls) -> "Settings":
        load_dotenv()
        return cls(
            # Google Gemini's OpenAI-compatible endpoint (free key: https://aistudio.google.com/apikey).
            llm_base_url=_env("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
            llm_api_key=_env("LLM_API_KEY", os.getenv("GEMINI_API_KEY", "")),
            agent_model=_env("AGENT_MODEL", "gemini-3.1-flash-lite"),
            judge_model=_env("JUDGE_MODEL", "gemini-3.5-flash-lite"),
            embed_model=_env("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
            cache_dir=Path(_env("EVALGATE_CACHE_DIR", "data/llm-cache")),
            gold_path=Path(_env("GOLD_PATH", "data/gold.jsonl")),
            thresholds_path=Path(_env("THRESHOLDS_PATH", "data/thresholds.json")),
            prompt_path=Path(_env("PROMPT_PATH", "agent/system_prompt.md")),
            min_pass_rate=float(_env("GATE_MIN_PASS_RATE", "0.70")),
            max_drop=float(_env("GATE_MAX_DROP", "0.05")),
            max_criterion_drop=float(_env("GATE_MAX_CRITERION_DROP", "0.25")),
            max_sim_drop=float(_env("GATE_MAX_SIM_DROP", "0.03")),
            # Seconds between uncached API calls; keeps us under free-tier requests-per-minute limits.
            min_interval=float(_env("LLM_MIN_INTERVAL", "6.5")),
        )
