"""Command line: build-dataset | calibrate | run | compare."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings

DATASET_NAME = "medquad-gold-40"


def _git_sha() -> str:
    sha = os.getenv("GITHUB_SHA")
    if sha:
        return sha[:7]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "local"


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def cmd_build_dataset(args, s: Settings) -> int:
    from .dataset import load_medquad, select_cases, write_jsonl

    rows = load_medquad(Path(".cache/data"))
    cases = select_cases(rows, n=args.n, seed=args.seed)
    write_jsonl(cases, s.gold_path)
    by_type: dict[str, int] = {}
    for c in cases:
        by_type[c["qtype"]] = by_type.get(c["qtype"], 0) + 1
    print(f"wrote {len(cases)} cases to {s.gold_path}: {by_type}")
    return 0


def cmd_calibrate(args, s: Settings) -> int:
    from .calibrate import calibrate, rewrite_references
    from .dataset import read_jsonl
    from .embed import FastEmbedder
    from .llm import LLM

    cases = read_jsonl(s.gold_path)
    refs = [c["reference"] for c in cases]
    llm = LLM(s.llm_base_url, s.llm_api_key, s.cache_dir, s.min_interval)
    rewrites = rewrite_references(llm, s.judge_model, refs)
    emb = FastEmbedder(s.embed_model)
    th = calibrate(emb.embed(refs), emb.embed(rewrites), groups=[c["focus"].lower() for c in cases])
    th["embed_model"] = s.embed_model
    th["rewrite_model"] = s.judge_model
    _write_json(s.thresholds_path, th)
    print(json.dumps(th, indent=2))
    return 0


def cmd_run(args, s: Settings) -> int:
    from . import tracing
    from .agent import Agent
    from .dataset import read_jsonl
    from .embed import FastEmbedder
    from .judge import RUBRIC_VERSION, Judge
    from .llm import LLM
    from .pipeline import run_cases
    from .report import summarize

    cases = read_jsonl(s.gold_path)
    if args.limit:
        cases = cases[: args.limit]
    thresholds = json.loads(s.thresholds_path.read_text(encoding="utf-8"))
    llm = LLM(s.llm_base_url, s.llm_api_key, s.cache_dir, s.min_interval)
    agent = Agent.from_file(llm, s.agent_model, s.prompt_path)
    judge = Judge(llm, s.judge_model)
    embedder = FastEmbedder(s.embed_model)

    results_cases = run_cases(cases, agent, embedder, judge, thresholds, judge_all=args.judge_all)
    meta = {
        "label": args.label or "",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "agent_model": s.agent_model,
        "judge_model": s.judge_model,
        "embed_model": s.embed_model,
        "rubric": RUBRIC_VERSION,
        "prompt_hash": agent.prompt_hash,
        "system_prompt": agent.system_prompt,
        "thresholds": {"S0": thresholds["S0"], "S1": thresholds["S1"]},
        "dataset": {"name": DATASET_NAME, "path": str(s.gold_path).replace("\\", "/"), "size": len(cases)},
        "api_calls": llm.api_calls,
        "cache_hits": llm.cache_hits,
    }
    results = {"meta": meta, "summary": summarize(results_cases), "cases": results_cases}
    _write_json(Path(args.out), results)
    sm = results["summary"]
    print(
        f"\npass rate {sm['pass_rate']:.0%} ({sm['passed']}/{sm['total']}) · mean sim {sm['mean_similarity']:.3f} · "
        f"tiers {sm['tiers']} · {llm.api_calls} API calls, {llm.cache_hits} cached → {args.out}"
    )
    if args.langfuse:
        run_name = args.run_name or f"{meta['git_sha']}-{meta['prompt_hash']}"
        try:
            tracing.push_run(results, DATASET_NAME, run_name)
        except Exception as exc:  # observability must never break the gate
            print(f"[langfuse] export failed: {exc}", file=sys.stderr)
    return 0


def cmd_compare(args, s: Settings) -> int:
    from .report import compare, markdown

    current = json.loads(Path(args.current).read_text(encoding="utf-8"))
    baseline = None
    if args.baseline and Path(args.baseline).exists():
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    min_rate = args.min_pass_rate if args.min_pass_rate is not None else s.min_pass_rate
    max_drop = args.max_drop if args.max_drop is not None else s.max_drop
    gate = compare(current, baseline, min_rate, max_drop, s.max_criterion_drop, s.max_sim_drop)
    md = markdown(current, baseline, gate)
    if args.markdown:
        Path(args.markdown).write_text(md, encoding="utf-8", newline="\n")
    summary_file = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(md)
    print(md)
    return 0 if gate["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="evalgate", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-dataset", help="sample the gold set from MedQuAD")
    b.add_argument("--n", type=int, default=40)
    b.add_argument("--seed", type=int, default=7)

    sub.add_parser("calibrate", help="derive S0/S1 thresholds from the gold set")

    r = sub.add_parser("run", help="evaluate the agent on the gold set")
    r.add_argument("--out", default="results.json")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--judge-all", action="store_true", help="also judge tier-1 decisions (analysis only)")
    r.add_argument("--label", default="")
    r.add_argument("--langfuse", action="store_true", help="export the run to Langfuse if keys are set")
    r.add_argument("--run-name", default="")

    c = sub.add_parser("compare", help="gate: compare a run against the baseline; exit 1 on regression")
    c.add_argument("--current", default="results.json")
    c.add_argument("--baseline", default="baseline/results.json")
    c.add_argument("--markdown", default="")
    c.add_argument("--min-pass-rate", type=float, default=None)
    c.add_argument("--max-drop", type=float, default=None)

    args = p.parse_args(argv)
    settings = Settings.load()
    handler = {
        "build-dataset": cmd_build_dataset,
        "calibrate": cmd_calibrate,
        "run": cmd_run,
        "compare": cmd_compare,
    }[args.cmd]
    return handler(args, settings)


if __name__ == "__main__":
    raise SystemExit(main())
