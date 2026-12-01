"""The two-tier cascade.

    sim >= S1        -> PASS  (tier 1, no judge call)
    sim <  S0        -> FAIL  (tier 1, no judge call)
    S0 <= sim < S1   -> LLM judge decides (tier 2)

Only the ambiguous middle costs an LLM call, which keeps a CI run cheap
(and inside free-tier rate limits).
"""

from __future__ import annotations

from typing import Callable

from .agent import Agent
from .embed import Embedder, rowwise_cosine
from .judge import Judge, Verdict

FAST_PASS, FAST_FAIL, JUDGED = "fast_pass", "fast_fail", "judged"


def route(similarity: float, s0: float, s1: float) -> str:
    if similarity >= s1:
        return FAST_PASS
    if similarity < s0:
        return FAST_FAIL
    return JUDGED


def run_cases(
    cases: list[dict],
    agent: Agent,
    embedder: Embedder,
    judge: Judge,
    thresholds: dict,
    *,
    judge_all: bool = False,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Answer every case, score tier 1 in one batch, escalate the middle band to tier 2.

    With judge_all=True the judge also scores tier-1 decisions (for analysis and
    for explaining failures); the verdict still follows the cascade.
    """
    s0, s1 = float(thresholds["S0"]), float(thresholds["S1"])

    answers = []
    for i, case in enumerate(cases, 1):
        answers.append(agent.answer(case["question"]))
        log(f"[agent {i}/{len(cases)}] {case['id']}")

    ref_vecs = embedder.embed([c["reference"] for c in cases])
    ans_vecs = embedder.embed(answers)
    sims = rowwise_cosine(ref_vecs, ans_vecs)

    results = []
    for case, answer, sim in zip(cases, answers, sims):
        sim = round(float(sim), 4)
        tier = route(sim, s0, s1)
        verdict: Verdict | None = None
        if tier == JUDGED or judge_all:
            verdict = judge.evaluate(case["question"], case["reference"], answer)
        passed = {FAST_PASS: True, FAST_FAIL: False}.get(tier, verdict.passed if verdict else False)
        results.append(
            {
                "id": case["id"],
                "qtype": case.get("qtype", ""),
                "focus": case.get("focus", ""),
                "source": case.get("source", ""),
                "url": case.get("url", ""),
                "question": case["question"],
                "reference": case["reference"],
                "answer": answer,
                "similarity": sim,
                "tier": tier,
                "judge": verdict.to_dict() if verdict else None,
                "passed": passed,
            }
        )
        log(f"[score] {case['id']} sim={sim:.3f} tier={tier} pass={passed}")
    return results
