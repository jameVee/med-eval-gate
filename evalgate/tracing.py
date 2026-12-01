"""Optional Langfuse export: one dataset run per evaluation.

Each case becomes a trace linked to the dataset item, with the agent call as a
generation and the tier-1 / tier-2 results as scores, so runs (e.g. main vs. a
PR) can be compared side by side in Langfuse's dataset view.
Silently does nothing when LANGFUSE_* keys are missing.
"""

from __future__ import annotations

import os


def enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def push_run(results: dict, dataset_name: str, run_name: str, log=print) -> bool:
    if not enabled():
        log("[langfuse] keys not set, skipping export")
        return False
    try:
        from langfuse import Langfuse
    except ImportError:
        log("[langfuse] package not installed (pip install '.[langfuse]'), skipping export")
        return False

    lf = Langfuse()
    meta = results["meta"]
    try:
        lf.create_dataset(name=dataset_name, description="MedQuAD gold set (NIH/CDC sources, CC BY 4.0)")
    except Exception:
        pass  # already exists
    for c in results["cases"]:
        lf.create_dataset_item(
            dataset_name=dataset_name,
            id=c["id"],
            input={"question": c["question"]},
            expected_output=c["reference"],
            metadata={"qtype": c["qtype"], "source": c["source"], "url": c["url"]},
        )

    dataset = lf.get_dataset(dataset_name)
    by_id = {c["id"]: c for c in results["cases"]}
    run_meta = {k: meta[k] for k in ("agent_model", "judge_model", "embed_model", "prompt_hash", "git_sha")}
    run_meta["thresholds"] = meta["thresholds"]
    for item in dataset.items:
        c = by_id.get(item.id)
        if c is None:
            continue
        with item.run(run_name=run_name, run_metadata=run_meta, run_description=meta.get("label", "")) as span:
            span.update(input={"question": c["question"]}, output=c["answer"])
            gen = span.start_generation(
                name="agent",
                model=meta["agent_model"],
                input=[{"role": "user", "content": c["question"]}],
                output=c["answer"],
                metadata={"prompt_hash": meta["prompt_hash"]},
            )
            gen.end()
            span.score_trace(name="similarity", value=c["similarity"], comment=f"tier={c['tier']}")
            span.score_trace(name="passed", value=1.0 if c["passed"] else 0.0, data_type="NUMERIC")
            if c["judge"]:
                j = c["judge"]
                span.score_trace(name="judge_total", value=float(j["total"]), comment=j["reasoning"][:500])
                for name, value in j["scores"].items():
                    span.score_trace(name=f"judge_{name}", value=float(value))
    lf.flush()
    log(f"[langfuse] exported run '{run_name}' to dataset '{dataset_name}'")
    return True
