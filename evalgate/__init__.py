"""evalgate: a two-tier quality gate for LLM answers.

Tier 1 compares the answer to a reference with local embeddings (free, fast).
Tier 2 asks an LLM judge to score only the cases tier 1 cannot decide.
"""

__version__ = "0.1.0"
