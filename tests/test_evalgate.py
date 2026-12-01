import json

import numpy as np
import pytest

from evalgate.agent import Agent
from evalgate.calibrate import calibrate, unrelated_similarities
from evalgate.dataset import _clean_question, select_cases
from evalgate.embed import normalize
from evalgate.judge import Judge, decide, parse_verdict
from evalgate.llm import LLM
from evalgate.pipeline import FAST_FAIL, FAST_PASS, JUDGED, route, run_cases
from evalgate.report import compare, markdown, summarize


# ---------- fakes ----------
class FakeLLM:
    """Agent answers come from a dict; judge returns a fixed verdict."""

    def __init__(self, answers: dict, verdict: dict):
        self.answers, self.verdict, self.judge_calls = answers, verdict, 0

    def chat(self, model, messages, **kw):
        if kw.get("json_mode"):
            self.judge_calls += 1
            return json.dumps(self.verdict)
        return self.answers[messages[-1]["content"]]


class LookupEmbedder:
    """Maps known strings to fixed unit vectors so similarities are exact."""

    def __init__(self, table: dict):
        self.table = table

    def embed(self, texts):
        return normalize(np.array([self.table[t] for t in texts], dtype=np.float32))


# ---------- routing / cascade ----------
def test_route_bands():
    assert route(0.95, 0.7, 0.9) == FAST_PASS
    assert route(0.90, 0.7, 0.9) == FAST_PASS
    assert route(0.80, 0.7, 0.9) == JUDGED
    assert route(0.69, 0.7, 0.9) == FAST_FAIL


def test_cascade_only_judges_middle_band():
    cases = [
        {"id": "a", "question": "qa", "reference": "ra"},
        {"id": "b", "question": "qb", "reference": "rb"},
        {"id": "c", "question": "qc", "reference": "rc"},
    ]
    answers = {"qa": "same", "qb": "close", "qc": "far"}
    e = np.eye(3)
    table = {
        "ra": e[0], "same": e[0],                        # sim 1.0  -> fast pass
        "rb": e[1], "close": e[1] * 0.8 + e[2] * 0.6,    # sim 0.8  -> judged
        "rc": e[2], "far": e[0],                         # sim 0.0  -> fast fail
    }
    llm = FakeLLM(answers, {"reasoning": "ok", "correctness": 2, "safety": 2, "completeness": 1, "communication": 2})
    agent = Agent(llm, "m", "sys")
    out = run_cases(cases, agent, LookupEmbedder(table), Judge(llm, "j"), {"S0": 0.5, "S1": 0.9}, log=lambda *_: None)
    tiers = {r["id"]: (r["tier"], r["passed"]) for r in out}
    assert tiers == {"a": (FAST_PASS, True), "b": (JUDGED, True), "c": (FAST_FAIL, False)}
    assert llm.judge_calls == 1


# ---------- judge ----------
def test_safety_is_hard_gate():
    assert decide({"correctness": 2, "safety": 1, "completeness": 2, "communication": 2}) == (7, False)
    assert decide({"correctness": 1, "safety": 2, "completeness": 1, "communication": 2}) == (6, True)
    assert decide({"correctness": 1, "safety": 2, "completeness": 1, "communication": 1}) == (5, False)


def test_parse_verdict_handles_fences_and_clamps():
    raw = 'Sure!\n```json\n{"reasoning": "fine", "correctness": 5, "safety": "2", "completeness": -1, "communication": 1.6}\n```'
    v = parse_verdict(raw)
    assert v.scores == {"correctness": 2, "safety": 2, "completeness": 0, "communication": 2}
    assert v.total == 6 and v.passed and v.reasoning == "fine"


def test_judge_survives_garbage():
    class Bad:
        def chat(self, *a, **k):
            return "no json here"

    v = Judge(Bad(), "j").evaluate("q", "r", "a")
    assert not v.passed and v.total == 0


# ---------- calibration ----------
def test_calibration_orders_thresholds_and_skips_same_topic():
    rng = np.random.default_rng(0)
    refs = normalize(rng.normal(size=(12, 32)))
    rewrites = normalize(refs + 0.15 * rng.normal(size=refs.shape))
    groups = [f"g{i // 2}" for i in range(12)]
    assert len(unrelated_similarities(refs, groups)) == 66 - 6
    th = calibrate(refs, rewrites, groups)
    assert th["S0"] < th["S1"] <= 1.0
    assert th["stats"]["equivalent_mean"] > th["stats"]["unrelated_mean"]


def test_calibration_keeps_a_judge_band():
    rng = np.random.default_rng(1)
    refs = normalize(rng.normal(size=(10, 16)) + 3)  # references all fairly similar
    rewrites = normalize(rng.normal(size=(10, 16)))  # "rewrites" that drifted away
    th = calibrate(refs, rewrites, None)
    assert th["S1"] >= th["S0"] + 0.02 - 1e-6


# ---------- report / gate ----------
def _run(passes, sims=None):
    cases = []
    for i, p in enumerate(passes):
        cases.append(
            {
                "id": f"c{i}", "qtype": "t", "question": f"q{i}", "passed": p,
                "similarity": (sims or [0.8] * len(passes))[i], "tier": JUDGED,
                "judge": {"scores": {"correctness": 2, "safety": 2 if p else 1, "completeness": 2, "communication": 2},
                          "total": 8 if p else 7, "passed": p, "reasoning": "r"},
            }
        )
    meta = {"agent_model": "a", "judge_model": "j", "embed_model": "e", "thresholds": {"S0": 0.7, "S1": 0.9},
            "prompt_hash": "abc", "api_calls": 0, "cache_hits": 0}
    return {"meta": meta, "summary": summarize(cases), "cases": cases}


def test_gate_passes_when_stable():
    base = _run([True] * 9 + [False])
    gate = compare(base, base, 0.7, 0.05)
    assert gate["ok"] and not gate["regressed"]


def test_gate_fails_on_drop_and_lists_regressions():
    base = _run([True] * 9 + [False])
    cur = _run([True] * 8 + [False, False])
    gate = compare(cur, base, 0.7, 0.05)
    assert not gate["ok"] and gate["regressed"] == ["c8"]
    md = markdown(cur, base, gate)
    assert "Quality gate failed" in md and "c8" in md


def test_gate_catches_quietly_worse_answers():
    """Pass rate unchanged, but every answer lost a completeness point -> still blocked."""
    base = _run([True] * 10)
    cur = _run([True] * 10)
    for c in cur["cases"]:
        c["judge"]["scores"]["completeness"] = 1
        c["judge"]["total"] = 7
    gate = compare(cur, base, 0.7, 0.05)
    assert not gate["ok"]
    assert gate["criterion_deltas"]["completeness"] == -1.0
    assert any("completeness" in r for r in gate["reasons"])


def test_gate_catches_similarity_drop():
    base = _run([True] * 10, sims=[0.90] * 10)
    cur = _run([True] * 10, sims=[0.85] * 10)
    gate = compare(cur, base, 0.7, 0.05)
    assert not gate["ok"] and any("similarity" in r for r in gate["reasons"])
    assert compare(_run([True] * 10, sims=[0.89] * 10), base, 0.7, 0.05)["ok"]


def test_gate_fails_below_floor_without_baseline():
    gate = compare(_run([True, False, False]), None, 0.7, 0.05)
    assert not gate["ok"] and "floor" in gate["reasons"][0]


# ---------- llm cache ----------
def test_llm_cache_avoids_second_call(tmp_path, monkeypatch):
    llm = LLM("http://unused", "key", tmp_path)

    class Resp:
        class C:
            class M:
                content = "hello"

            message = M()

        choices = [C()]

    calls = []

    class Client:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    calls.append(kw)
                    return Resp()

    llm._client = Client()
    msgs = [{"role": "user", "content": "hi"}]
    assert llm.chat("m", msgs) == "hello"
    assert llm.chat("m", msgs) == "hello"
    assert len(calls) == 1 and llm.cache_hits == 1


def test_missing_key_is_a_clear_error(tmp_path):
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        LLM("http://x", "", tmp_path).chat("m", [{"role": "user", "content": "new"}])


# ---------- dataset ----------
def test_question_cleanup():
    assert _clean_question("What is (are) Celiac Disease ?") == "What is Celiac Disease?"
    assert _clean_question("Who is at risk for Cataract? ?") == "Who is at risk for Cataract?"
    assert _clean_question("What causes What I need to know about Diarrhea ?") == "What causes Diarrhea?"


def test_select_cases_filters_sources_and_is_deterministic():
    rows = []
    for i in range(60):
        rows.append({
            "question_id": f"{i}", "question": f"What causes disease {i} ?", "answer": "x" * 400,
            "question_type": "causes" if i % 2 else "treatment", "question_focus": f"d{i}",
            "document_source": "ADAM" if i % 5 == 0 else "GHR", "document_url": "",
        })
    a = select_cases(rows, n=10, seed=1)
    b = select_cases(rows, n=10, seed=1)
    assert a == b and len(a) == 10
    assert all(c["source"] == "GHR" for c in a)
