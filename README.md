# med-eval-gate

**A two-tier quality gate for LLM answers: embedding similarity first, LLM-as-a-Judge for the uncertain middle, enforced in CI.**

Based on research I did during my internship at Genotek, rebuilt from scratch as an open-source tool. It runs on a public medical Q&A dataset, uses no company code or data, and costs $0 to operate.

🔗 **Live demo & results explorer:** https://jamevee.github.io/med-eval-gate/

```
gold question ──► agent under test ──► answer
                                          │
                     Tier 1: cosine(answer, reference), local embeddings
                 ┌────────────────────────┼─────────────────────────┐
             sim < S0                S0 ≤ sim < S1               sim ≥ S1
          FAIL (no LLM)       Tier 2: LLM judge (rubric)       PASS (no LLM)
                              safety hard gate, total ≥ 6/8
                                          │
           gate: pass rate ≥ 70% and ≤ 5 pt drop vs main ──► ✅ / ❌ on the PR
```

## Why two tiers?

- **Exact-match tests don't work** for free-text answers, and **judging every answer with an LLM** is slow, costly and noisy.
- Tier 1 decides the obvious cases with a free local embedding model. Only the ambiguous middle band goes to the LLM judge.
- **The thresholds are calibrated, not guessed.** `S0` is the 95th percentile of similarity between references to *different* questions. `S1` is the 25th percentile of similarity between each reference and an LLM rewrite of it that keeps the facts. See [`evalgate/calibrate.py`](evalgate/calibrate.py).
- **The judge uses a 4-criterion rubric** (correctness, safety, completeness, communication; 0–2 each), returns strict JSON, and writes its reasoning before the scores. Safety is a hard gate. See [`evalgate/judge.py`](evalgate/judge.py).

## The CI gate

[`.github/workflows/eval-gate.yml`](.github/workflows/eval-gate.yml) runs on every PR that touches the agent, the evaluator or the data:

1. It evaluates the PR's agent on the 40-question gold set.
2. It compares the result with [`baseline/results.json`](baseline/results.json) from `main`.
3. It posts a sticky PR comment with metrics, regressed cases and degraded answers.
4. It **fails the check** if any of these happen:
   - the pass rate is below 70%, or dropped more than 5 points;
   - any judge criterion's average dropped more than 0.25 (0–2 scale), compared on questions judged in both runs;
   - mean similarity to the references dropped more than 0.03.

**Why not just the pass rate?** The first version of this gate only checked the pass rate. It let through a PR that turned every answer into a one-liner ([#2](https://github.com/jameVee/med-eval-gate/pull/2)), and the pass rate stayed at 98%. The short answers were still correct and safe, so each one cleared the 6/8 bar. But the judge's *completeness* score fell by half a point and similarity dropped. Watching each rubric dimension catches that kind of quiet regression.

Demo PRs: [#1](https://github.com/jameVee/med-eval-gate/pull/1) is a harmless wording change and passes. [#2](https://github.com/jameVee/med-eval-gate/pull/2) is a degraded prompt and is blocked.

After a merge, [`baseline.yml`](.github/workflows/baseline.yml) re-evaluates `main`, commits the new baseline and republishes the website.

LLM responses are cached by `(model, messages, params)` in [`data/llm-cache/`](data/llm-cache/), and the cache is committed for `main`. Re-running an unchanged prompt makes zero API calls, so the gate is deterministic, and you can reproduce the baseline **without an API key**. A PR only pays for the answers its change actually alters.

## Run it locally

```bash
pip install -e ".[dev,langfuse]"
cp .env.example .env          # add a free GEMINI_API_KEY from aistudio.google.com/apikey
evalgate run --out results.json                 # agent → tier 1 → tier 2
evalgate compare --current results.json --baseline baseline/results.json
pytest -q
```

Other commands: `evalgate build-dataset` (re-sample the gold set; needs the `[data]` extra) and `evalgate calibrate` (recompute `S0`/`S1`).
Any OpenAI-compatible endpoint works. Set `LLM_BASE_URL`, `AGENT_MODEL` and `JUDGE_MODEL`.

To evaluate your own agent, replace [`evalgate/agent.py`](evalgate/agent.py) with an adapter that exposes `answer(question) -> str`.

## Observability

Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` (the free Langfuse Cloud plan is enough), then pass `--langfuse` to export each run as a Langfuse **dataset run**. You get one trace per question, with the agent generation, the similarity score and every judge criterion with its reasoning. Runs from `main` and from PRs can be compared side by side.

## Stack (all free)

| Piece | Choice |
|---|---|
| Agent & judge LLMs | Google Gemini free tier via its OpenAI-compatible API: `gemini-3.1-flash-lite` (agent), `gemini-3.5-flash-lite` (judge) |
| Embeddings | `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU) |
| CI | GitHub Actions (public repo) |
| Tracing | Langfuse Cloud Hobby |
| Website | GitHub Pages, plain HTML/JS ([`site/`](site/)) |

## Data

The 40-question gold set ([`data/gold.jsonl`](data/gold.jsonl)) is sampled from **MedQuAD** (Ben Abacha & Demner-Fushman, 2019, CC BY 4.0). It uses only the public-domain NIH/CDC subsets. See [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md).

*This is a demo of an evaluation method, not medical advice.*

## License

MIT
