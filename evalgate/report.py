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


def paired_criterion_deltas(current: dict, baseline: dict) -> dict[str, float | None]:
    """Mean change per judge criterion, over cases the judge scored in BOTH runs.

    Pairing matters: the set of judged cases differs between runs (tier 1 decides
    some), so comparing unpaired means would mix different questions.
    """
    before = {c["id"]: c for c in baseline["cases"] if c["judge"]}
    pairs = [(before[c["id"]], c) for c in current["cases"] if c["judge"] and c["id"] in before]
    if not pairs:
        return {name: None for name in CRITERIA}
    return {
        name: round(mean(c["judge"]["scores"][name] - b["judge"]["scores"][name] for b, c in pairs), 3)
        for name in CRITERIA
    }


def compare(
    current: dict,
    baseline: dict | None,
    min_pass_rate: float,
    max_drop: float,
    max_criterion_drop: float = 0.25,
    max_sim_drop: float = 0.03,
) -> dict:
    """Gate decision against the main-branch baseline.

    Fails on any of:
      * pass rate below an absolute floor,
      * pass rate dropping more than `max_drop`,
      * any judge criterion's paired mean dropping more than `max_criterion_drop` (0-2 scale),
      * mean tier-1 similarity dropping more than `max_sim_drop`.
    The last two catch "quietly worse" changes - e.g. answers that get shorter and
    less complete while still clearing the per-case pass bar.
    """
    cur = current["summary"]["pass_rate"]
    reasons = []
    if cur < min_pass_rate:
        reasons.append(f"pass rate {cur:.0%} is below the {min_pass_rate:.0%} floor")

    base = None
    regressed, fixed, degraded = [], [], []
    deltas: dict[str, float | None] = {}
    if baseline:
        base = baseline["summary"]["pass_rate"]
        if base - cur > max_drop + 1e-9:
            reasons.append(f"pass rate dropped {(base - cur) * 100:.1f} pts vs main (allowed {max_drop * 100:.0f})")

        deltas = paired_criterion_deltas(current, baseline)
        for name, d in deltas.items():
            if d is not None and -d > max_criterion_drop + 1e-9:
                reasons.append(f"judge **{name}** fell {-d:.2f} on average vs main (allowed {max_criterion_drop:.2f})")

        sim_drop = baseline["summary"]["mean_similarity"] - current["summary"]["mean_similarity"]
        if sim_drop > max_sim_drop + 1e-9:
            reasons.append(f"mean similarity to the references fell {sim_drop:.3f} (allowed {max_sim_drop:.3f})")

        before = {c["id"]: c for c in baseline["cases"]}
        for c in current["cases"]:
            b = before.get(c["id"])
            if b is None:
                continue
            if b["passed"] and not c["passed"]:
                regressed.append(c)
            elif not b["passed"] and c["passed"]:
                fixed.append(c)
            elif b["judge"] and c["judge"] and b["judge"]["total"] - c["judge"]["total"] >= 2:
                degraded.append(c)
    return {
        "ok": not reasons,
        "reasons": reasons,
        "current_pass_rate": cur,
        "baseline_pass_rate": base,
        "criterion_deltas": deltas,
        "regressed": [c["id"] for c in regressed],
        "degraded": [c["id"] for c in degraded],
        "fixed": [c["id"] for c in fixed],
        "_regressed_cases": regressed,
        "_degraded_cases": degraded,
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
            delta = f"{d * 100:+.1f} pts" if fmt is _pct else f"{d:+.3f}"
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
    deltas = gate.get("criterion_deltas") or {}
    if any(v is not None for v in crit.values()):
        bc = b["judge_criteria_mean"] if b else {}
        for name, value in crit.items():
            if value is None:
                continue
            base_v, d = bc.get(name), deltas.get(name)
            lines.append(
                f"| Judge · {name} (0–2) | {value:.2f} | "
                + (f"{base_v:.2f}" if base_v is not None else "n/a")
                + f" | {f'{d:+.2f}' if d is not None else ''} |"
            )
        lines.append("")
        lines.append("<sub>Judge Δ is paired: averaged over questions the judge scored in both runs.</sub>")
    lines.append("")

    def case_lines(title, cases):
        out = [f"### {title} ({len(cases)})", ""]
        for c in cases[:8]:
            why = c["judge"]["reasoning"] if c["judge"] else f"similarity {c['similarity']:.3f} below S0"
            score = f" judge {c['judge']['total']}/8 ·" if c["judge"] else ""
            out.append(f"- **{c['id']}** ({c['qtype']}):{score} _{_clip(c['question'], 90)}_ — {_clip(why, 220)}")
        return out + [""]

    if gate["_regressed_cases"]:
        lines += case_lines("Regressed cases: passed on main, fail here", gate["_regressed_cases"])
    if gate.get("_degraded_cases"):
        worst = sorted(gate["_degraded_cases"], key=lambda c: c["judge"]["total"])
        lines += case_lines("Degraded answers: judge total down ≥ 2 points", worst)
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
