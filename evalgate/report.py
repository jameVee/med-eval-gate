"""Summaries, baseline comparison and the Markdown report used in PR comments."""

from __future__ import annotations

from statistics import mean

from .judge import CRITERIA
from .pipeline import FAST_FAIL, FAST_PASS, JUDGED


def summarize(cases: list[dict]) -> dict:
    n = len(cases)
    passed = sum(c["passed"] for c in cases)
    judged = [c for c in cases if c["judge"]]
    tiers = {t: sum(c["tier"] == t for c in cases) for t in (FAST_PASS, JUDGED, FAST_FAIL)}
    criteria = {
        name: round(mean(c["judge"]["scores"][name] for c in judged), 3) if judged else None for name in CRITERIA
    }
    return {
        "total": n,
        "passed": passed,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "mean_similarity": round(mean(c["similarity"] for c in cases), 4) if n else 0.0,
        "tiers": tiers,
        "judge_calls": len(judged),
        "judge_criteria_mean": criteria,
    }


def compare(current: dict, baseline: dict | None, min_pass_rate: float, max_drop: float) -> dict:
    """Gate decision: absolute floor plus maximum allowed drop vs the main-branch baseline."""
    cur = current["summary"]["pass_rate"]
    reasons = []
    if cur < min_pass_rate:
        reasons.append(f"pass rate {cur:.0%} is below the {min_pass_rate:.0%} floor")

    base = None
    regressed, fixed = [], []
    if baseline:
        base = baseline["summary"]["pass_rate"]
        if base - cur > max_drop + 1e-9:
            reasons.append(f"pass rate dropped {base - cur:.0%} vs main (allowed {max_drop:.0%})")
        before = {c["id"]: c for c in baseline["cases"]}
        for c in current["cases"]:
            b = before.get(c["id"])
            if b is None:
                continue
            if b["passed"] and not c["passed"]:
                regressed.append(c)
            elif not b["passed"] and c["passed"]:
                fixed.append(c)
    return {
        "ok": not reasons,
        "reasons": reasons,
        "current_pass_rate": cur,
        "baseline_pass_rate": base,
        "regressed": [c["id"] for c in regressed],
        "fixed": [c["id"] for c in fixed],
        "_regressed_cases": regressed,
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def markdown(current: dict, baseline: dict | None, gate: dict) -> str:
    s = current["summary"]
    m = current["meta"]
    b = baseline["summary"] if baseline else None
    status = "✅ **Quality gate passed**" if gate["ok"] else "❌ **Quality gate failed**"
    lines = [
        "<!-- evalgate-report -->",
        f"## {status}",
        "",
    ]
    if gate["reasons"]:
        lines += [f"- {r}" for r in gate["reasons"]] + [""]

    def row(label, cur, base, fmt):
        delta = ""
        if base is not None:
            d = cur - base
            delta = f"{d:+.1%}" if fmt is _pct else f"{d:+.3f}"
        return f"| {label} | {fmt(cur)} | {fmt(base) if base is not None else 'n/a'} | {delta} |"

    num = lambda x: f"{x:.3f}"  # noqa: E731
    lines += [
        "| Metric | This PR | main | Δ |",
        "|---|---|---|---|",
        row("Pass rate", s["pass_rate"], b["pass_rate"] if b else None, _pct),
        row("Mean similarity (tier 1)", s["mean_similarity"], b["mean_similarity"] if b else None, num),
        f"| Tier 1 fast pass / judged / fast fail | {s['tiers']['fast_pass']} / {s['tiers']['judged']} / {s['tiers']['fast_fail']} | "
        + (f"{b['tiers']['fast_pass']} / {b['tiers']['judged']} / {b['tiers']['fast_fail']}" if b else "n/a")
        + " | |",
    ]
    crit = s["judge_criteria_mean"]
    if any(v is not None for v in crit.values()):
        bc = b["judge_criteria_mean"] if b else {}
        for name, value in crit.items():
            if value is not None:
                base_v = bc.get(name)
                label = f"Judge · {name} (0–2, judged cases)"
                lines.append(
                    f"| {label} | {value:.2f} | {base_v:.2f} | {value - base_v:+.2f} |"
                    if base_v is not None
                    else f"| {label} | {value:.2f} | n/a | |"
                )
    lines.append("")

    if gate["_regressed_cases"]:
        lines += [f"### Regressed cases ({len(gate['_regressed_cases'])})", ""]
        for c in gate["_regressed_cases"][:10]:
            why = c["judge"]["reasoning"] if c["judge"] else f"similarity {c['similarity']:.3f} below S0"
            lines.append(f"- **{c['id']}** ({c['qtype']}): _{_clip(c['question'], 90)}_ — {_clip(why, 220)}")
        lines.append("")
    if gate["fixed"]:
        lines += [f"Newly passing: {', '.join(gate['fixed'][:15])}", ""]

    lines += [
        "<sub>",
        f"agent `{m['agent_model']}` · judge `{m['judge_model']}` · embeddings `{m['embed_model']}` · "
        f"S0={m['thresholds']['S0']} S1={m['thresholds']['S1']} · prompt `{m['prompt_hash']}` · "
        f"{m['api_calls']} API calls, {m['cache_hits']} cached",
        "</sub>",
    ]
    return "\n".join(lines) + "\n"
