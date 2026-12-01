"""Build the gold set from MedQuAD (Ben Abacha & Demner-Fushman, 2019; CC BY 4.0).

We keep only answers from public-domain U.S. government (NIH/CDC) sources and
skip the MedlinePlus/A.D.A.M. subsets, whose answers the MedQuAD authors removed
for copyright reasons. Sampling is stratified by question type, one question per
topic, with a fixed seed so the set is reproducible.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

PARQUET_URL = "https://huggingface.co/api/datasets/lavita/MedQuAD/parquet/default/train/0.parquet"
ALLOWED_SOURCES = {"GHR", "GARD", "NIDDK", "NINDS", "NHLBI", "CancerGov", "CDC", "NIHSeniorHealth"}
QUESTION_TYPES = (
    "information",
    "symptoms",
    "causes",
    "treatment",
    "prevention",
    "exams and tests",
    "outlook",
    "inheritance",
    "susceptibility",
    "frequency",
)


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text


def _clean_question(text: str) -> str:
    """Undo MedQuAD's template artefacts, e.g. 'What is (are) X ??' -> 'What is X?'."""
    q = _clean(text)
    q = q.replace("What is (are)", "What is").replace("What I need to know about ", "")
    q = re.sub(r"[\s?]+$", "", q) + "?"
    return q[0].upper() + q[1:]


def load_medquad(cache_dir: Path) -> list[dict]:
    import pyarrow.parquet as pq
    import requests

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "medquad.parquet"
    if not path.exists():
        resp = requests.get(PARQUET_URL, timeout=120)
        resp.raise_for_status()
        path.write_bytes(resp.content)
    return pq.read_table(path).to_pylist()


def select_cases(rows: list[dict], n: int = 40, seed: int = 7, min_len: int = 300, max_len: int = 1400) -> list[dict]:
    pool: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        answer = _clean(r.get("answer"))
        qtype = (r.get("question_type") or "").strip()
        if (
            r.get("document_source") in ALLOWED_SOURCES
            and qtype in QUESTION_TYPES
            and min_len <= len(answer) <= max_len
            and "Human Phenotype Ontology" not in answer  # GARD symptom tables, not prose
            and r.get("question")
        ):
            pool[qtype].append(r)

    rng = random.Random(seed)
    for qtype in pool:
        pool[qtype].sort(key=lambda r: r["question_id"])
        rng.shuffle(pool[qtype])

    chosen, seen_focus = [], set()
    while len(chosen) < n and any(pool.values()):
        for qtype in QUESTION_TYPES:  # round-robin = stratified by question type
            while pool.get(qtype):
                r = pool[qtype].pop()
                focus = (r.get("question_focus") or "").lower()
                if focus in seen_focus:
                    continue
                seen_focus.add(focus)
                chosen.append(
                    {
                        "id": f"{r['document_source'].lower()}-{r['question_id']}",
                        "question": _clean_question(r["question"]),
                        "reference": _clean(r["answer"]),
                        "qtype": qtype,
                        "focus": r.get("question_focus") or "",
                        "source": r["document_source"],
                        "url": r.get("document_url") or "",
                    }
                )
                break
            if len(chosen) >= n:
                break
    return chosen


def write_jsonl(cases: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
