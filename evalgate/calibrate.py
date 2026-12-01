"""Derive the two similarity thresholds from the reference answers themselves.

Raw cosine values depend on the embedding model and the domain (two unrelated
medical texts can easily score 0.6+), so fixed thresholds are meaningless.
We calibrate them empirically:

* S0 (fail floor) - how similar are answers to *different* questions?
  An answer no closer to its reference than a typical unrelated reference is
  treated as off-target. We take a high quantile of those "unrelated" scores.

* S1 (pass ceiling) - how similar is a *known-correct* answer phrased
  differently? We ask an LLM to rewrite each reference concisely in its own
  words (keeping the facts) and take a low quantile of those scores.

Anything in between is ambiguous and is escalated to the LLM judge.
"""

from __future__ import annotations

import numpy as np

from .embed import rowwise_cosine
from .llm import ChatModel

REWRITE_PROMPT = (
    "Rewrite the following medical answer in your own words, about half as long, "
    "keeping every key medical fact. Output only the rewritten answer."
)


def unrelated_similarities(ref_vecs: np.ndarray, groups: list[str] | None = None) -> np.ndarray:
    """Cosine similarities between references of different questions.

    Pairs sharing a group (e.g. the same disease) are skipped: "What is X?" and
    "What causes X?" are related, not unrelated.
    """
    sims = ref_vecs @ ref_vecs.T
    n = len(ref_vecs)
    values = []
    for i in range(n):
        for j in range(i + 1, n):
            if groups is not None and groups[i] == groups[j]:
                continue
            values.append(sims[i, j])
    return np.asarray(values, dtype=np.float32)


def rewrite_references(llm: ChatModel, model: str, references: list[str]) -> list[str]:
    return [
        llm.chat(
            model,
            [{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": ref}],
            temperature=0.0,
            max_tokens=500,
        ).strip()
        for ref in references
    ]


def calibrate(
    ref_vecs: np.ndarray,
    rewrite_vecs: np.ndarray,
    groups: list[str] | None = None,
    floor_quantile: float = 0.95,
    ceiling_quantile: float = 0.25,
    min_gap: float = 0.02,
) -> dict:
    unrelated = unrelated_similarities(ref_vecs, groups)
    equivalent = rowwise_cosine(ref_vecs, rewrite_vecs)
    s0 = float(np.quantile(unrelated, floor_quantile))
    s1 = float(np.quantile(equivalent, ceiling_quantile))
    if s1 < s0 + min_gap:  # keep a non-empty "judge" band
        s1 = min(0.999, s0 + min_gap)
    return {
        "S0": round(s0, 4),
        "S1": round(s1, 4),
        "stats": {
            "unrelated_mean": round(float(unrelated.mean()), 4),
            "unrelated_p95": round(float(np.quantile(unrelated, 0.95)), 4),
            "equivalent_mean": round(float(equivalent.mean()), 4),
            "equivalent_p25": round(float(np.quantile(equivalent, 0.25)), 4),
            "n_unrelated_pairs": int(len(unrelated)),
            "n_references": int(len(ref_vecs)),
            "floor_quantile": floor_quantile,
            "ceiling_quantile": ceiling_quantile,
        },
    }
