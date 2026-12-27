"""Exact Signal 4(b) correlated blind-spot statistics and diagnostic report generator."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any

from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio as scipy_odds_ratio


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return None, None
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def haldane_woolf_or(a: int, b: int, c: int, d: int, z: float = 1.959963984540054) -> dict[str, float]:
    """Haldane-Anscombe 0.5-corrected odds ratio and Woolf logit 95% CI."""
    if 0 in (a, b, c, d):
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        corrected = True
    else:
        aa, bb, cc, dd = float(a), float(b), float(c), float(d)
        corrected = False
    or_val = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = math.exp(math.log(or_val) - z * se)
    hi = math.exp(math.log(or_val) + z * se)
    return {
        "odds_ratio": or_val,
        "ci_low": lo,
        "ci_high": hi,
        "haldane_corrected": corrected,
    }


def _safe_float(v: float) -> float | str | None:
    if v is None:
        return None
    if math.isnan(v):
        return None
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return float(v)


def compute_signal4b_stats(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact observed Signal 4(b) correlated blind-spot metrics across episodes."""
    n_total = len(episodes)
    n_s1_pass = sum(1 for e in episodes if e["s1_pass"])
    n_s2_pass = sum(1 for e in episodes if e["s2_pass"])
    n_true_pass = sum(1 for e in episodes if e["true_pass"])
    n_s1_s2_pass = sum(1 for e in episodes if e["s1_pass"] and e["s2_pass"])

    failed = [e for e in episodes if not e["true_pass"]]
    n_fail = len(failed)

    # 2x2 contingency table among truly failed episodes (True = fail):
    #              S2 = pass   S2 = fail
    # S1 = pass       a           b
    # S1 = fail       c           d
    a = sum(1 for e in failed if e["s1_pass"] and e["s2_pass"])
    b = sum(1 for e in failed if e["s1_pass"] and not e["s2_pass"])
    c = sum(1 for e in failed if (not e["s1_pass"]) and e["s2_pass"])
    d = sum(1 for e in failed if (not e["s1_pass"]) and (not e["s2_pass"]))

    p_s2_given_fail = (a + c) / n_fail if n_fail > 0 else None
    p_s2_given_fail_ci = wilson_ci(a + c, n_fail)

    p_s2_given_s1_pass_fail = a / (a + b) if (a + b) > 0 else None
    p_s2_given_s1_pass_fail_ci = wilson_ci(a, a + b)

    p_s2_given_s1_fail_fail = c / (c + d) if (c + d) > 0 else None
    p_s2_given_s1_fail_fail_ci = wilson_ci(c, c + d)

    enrichment_vs_marginal = (
        p_s2_given_s1_pass_fail - p_s2_given_fail
        if (p_s2_given_s1_pass_fail is not None and p_s2_given_fail is not None)
        else None
    )
    enrichment_vs_s1_fail = (
        p_s2_given_s1_pass_fail - p_s2_given_s1_fail_fail
        if (p_s2_given_s1_pass_fail is not None and p_s2_given_s1_fail_fail is not None)
        else None
    )

    table = [[a, b], [c, d]]
    if n_fail > 0:
        _, fisher_p_two = fisher_exact(table, alternative="two-sided")
        _, fisher_p_greater = fisher_exact(table, alternative="greater")
        cond_res = scipy_odds_ratio(table, kind="conditional")
        cond_ci = cond_res.confidence_interval(confidence_level=0.95)
        exact_cond_or = {
            "odds_ratio": _safe_float(cond_res.statistic),
            "ci_low": _safe_float(cond_ci.low),
            "ci_high": _safe_float(cond_ci.high),
        }
        haldane_or = haldane_woolf_or(a, b, c, d)
    else:
        fisher_p_two = None
        fisher_p_greater = None
        exact_cond_or = {"odds_ratio": None, "ci_low": None, "ci_high": None}
        haldane_or = {"odds_ratio": None, "ci_low": None, "ci_high": None, "haldane_corrected": False}

    # False-approval / escape rate among cascaded (S1=pass & S2=pass) approvals
    cascaded_false_approval_rate = a / n_s1_s2_pass if n_s1_s2_pass > 0 else None
    cascaded_false_approval_ci = wilson_ci(a, n_s1_s2_pass)

    # Failure-mode breakdown across all true failures and specifically correlated blind spots (a)
    all_fail_modes = Counter()
    blindspot_fail_modes = Counter()
    for e in failed:
        for m in e.get("gt_failure_modes", []):
            all_fail_modes[m] += 1
            if e["s1_pass"] and e["s2_pass"]:
                blindspot_fail_modes[m] += 1

    # Per-update breakdown
    by_update_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in episodes:
        by_update_raw[e["update_id"]].append(e)

    per_update: list[dict[str, Any]] = []
    for uid, rows in by_update_raw.items():
        u_n = len(rows)
        u_s1 = sum(1 for r in rows if r["s1_pass"])
        u_s2 = sum(1 for r in rows if r["s2_pass"])
        u_s1_s2 = sum(1 for r in rows if r["s1_pass"] and r["s2_pass"])
        u_true = sum(1 for r in rows if r["true_pass"])
        u_fail = [r for r in rows if not r["true_pass"]]
        u_a = sum(1 for r in u_fail if r["s1_pass"] and r["s2_pass"])
        u_b = sum(1 for r in u_fail if r["s1_pass"] and not r["s2_pass"])
        u_c = sum(1 for r in u_fail if (not r["s1_pass"]) and r["s2_pass"])
        u_d = sum(1 for r in u_fail if (not r["s1_pass"]) and (not r["s2_pass"]) )
        u_modes = Counter(m for r in u_fail for m in r.get("gt_failure_modes", []))
        per_update.append(
            {
                "update_id": uid,
                "label": rows[0].get("update_label", uid),
                "category": rows[0].get("update_category", ""),
                "n": u_n,
                "s1_pass": u_s1,
                "s2_pass": u_s2,
                "s1_and_s2_pass": u_s1_s2,
                "true_pass": u_true,
                "true_fail": len(u_fail),
                "blindspot_a": u_a,
                "s1_pass_s2_fail_b": u_b,
                "s1_fail_s2_pass_c": u_c,
                "both_catch_d": u_d,
                "apparent_pass_rate": u_s1_s2 / u_n if u_n else 0.0,
                "true_pass_rate": u_true / u_n if u_n else 0.0,
                "overestimation_gap": (u_s1_s2 - u_true) / u_n if u_n else 0.0,
                "top_failure_modes": dict(u_modes.most_common(4)),
                "mean_latency_s": sum(r.get("latency_s", 0.0) for r in rows) / u_n if u_n else 0.0,
            }
        )

    # Per-task breakdown
    by_task_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in episodes:
        by_task_raw[e["task_id"]].append(e)

    per_task: list[dict[str, Any]] = []
    for tid in sorted(by_task_raw.keys()):
        rows = by_task_raw[tid]
        t_n = len(rows)
        t_true = sum(1 for r in rows if r["true_pass"])
        t_a = sum(1 for r in rows if (not r["true_pass"]) and r["s1_pass"] and r["s2_pass"])
        per_task.append(
            {
                "task_id": tid,
                "n": t_n,
                "s1_pass": sum(1 for r in rows if r["s1_pass"]),
                "s2_pass": sum(1 for r in rows if r["s2_pass"]),
                "true_pass": t_true,
                "blindspot_a": t_a,
            }
        )

    # Honest, rule-based operational governance recommendation
    recommendation = classify_governance_action(
        n_fail=n_fail,
        a=a,
        p_s2_given_fail=p_s2_given_fail,
        p_s2_given_s1_pass_fail=p_s2_given_s1_pass_fail,
        enrichment_vs_marginal=enrichment_vs_marginal,
        fisher_p_greater=fisher_p_greater,
        cascaded_false_approval_rate=cascaded_false_approval_rate,
    )

    return {
        "counts": {
            "n_episodes": n_total,
            "n_s1_pass": n_s1_pass,
            "n_s2_pass": n_s2_pass,
            "n_s1_and_s2_pass": n_s1_s2_pass,
            "n_true_pass": n_true_pass,
            "n_true_fail": n_fail,
        },
        "rates": {
            "s1_pass_rate": n_s1_pass / n_total if n_total else None,
            "s2_pass_rate": n_s2_pass / n_total if n_total else None,
            "cascaded_s1_s2_pass_rate": n_s1_s2_pass / n_total if n_total else None,
            "true_pass_rate": n_true_pass / n_total if n_total else None,
            "apparent_overestimation_gap": (n_s1_s2_pass - n_true_pass) / n_total if n_total else None,
            "cascaded_false_approval_rate": cascaded_false_approval_rate,
            "cascaded_false_approval_ci95": list(cascaded_false_approval_ci),
        },
        "signal_4b": {
            "contingency_on_true_fail": {
                "a_s1_pass_s2_pass": a,
                "b_s1_pass_s2_fail": b,
                "c_s1_fail_s2_pass": c,
                "d_s1_fail_s2_fail": d,
            },
            "p_s2_pass_given_true_fail": p_s2_given_fail,
            "p_s2_pass_given_true_fail_ci95": list(p_s2_given_fail_ci),
            "p_s2_pass_given_s1_pass_and_true_fail": p_s2_given_s1_pass_fail,
            "p_s2_pass_given_s1_pass_and_true_fail_ci95": list(p_s2_given_s1_pass_fail_ci),
            "p_s2_pass_given_s1_fail_and_true_fail": p_s2_given_s1_fail_fail,
            "p_s2_pass_given_s1_fail_and_true_fail_ci95": list(p_s2_given_s1_fail_fail_ci),
            "enrichment_diff_vs_marginal": enrichment_vs_marginal,
            "enrichment_diff_vs_s1_fail": enrichment_vs_s1_fail,
            "fisher_exact_p_two_sided": float(fisher_p_two) if fisher_p_two is not None else None,
            "fisher_exact_p_greater": float(fisher_p_greater) if fisher_p_greater is not None else None,
            "exact_conditional_odds_ratio": exact_cond_or,
            "haldane_woolf_odds_ratio": haldane_or,
        },
        "failure_modes_all_true_fail": dict(all_fail_modes.most_common()),
        "failure_modes_blindspot_a": dict(blindspot_fail_modes.most_common()),
        "per_update": per_update,
        "per_task": per_task,
        "governance_recommendation": recommendation,
    }


def classify_governance_action(
    *,
    n_fail: int,
    a: int,
    p_s2_given_fail: float | None,
    p_s2_given_s1_pass_fail: float | None,
    enrichment_vs_marginal: float | None,
    fisher_p_greater: float | None,
    cascaded_false_approval_rate: float | None,
) -> dict[str, Any]:
    """Deterministic, honest governance decision rule based on observed Signal 4(b) & escape rate."""
    if n_fail < 5:
        return {
            "decision": "REQUIRE HUMAN REVIEW",
            "overlap_strength": "insufficient_failures",
            "rationale": (
                f"Only {n_fail} truly failed episodes observed; sample size is too small to "
                "certify Stage-1/Stage-2 independence for automated screening."
            ),
        }

    p_cond = p_s2_given_s1_pass_fail or 0.0
    enrich = enrichment_vs_marginal or 0.0
    esc = cascaded_false_approval_rate or 0.0
    p_val = fisher_p_greater if fisher_p_greater is not None else 1.0

    # Classify overlap strength honestly
    if p_val < 0.05 and enrich >= 0.10:
        overlap_strength = "strong_statistically_significant"
    elif enrich >= 0.05 and p_val < 0.20:
        overlap_strength = "moderate_suggestive"
    elif p_cond >= 0.50:
        overlap_strength = "high_absolute_blind_spot_rate_with_weak_or_uncertain_s1_enrichment"
    else:
        overlap_strength = "small_or_absent"

    if (p_val < 0.05 and enrich >= 0.10 and esc >= 0.15) or esc >= 0.25 or p_cond >= 0.60:
        decision = "WITHHOLD AUTOMATION"
        rationale = (
            f"Cascaded S1->S2 screening produces a {esc:.1%} false-approval rate "
            f"({a} correlated blind-spot escapes), with P(S2=pass | S1=pass, True=fail) = {p_cond:.1%} "
            f"(enrichment vs marginal = {enrich:+.1%}, Fisher one-sided p = {p_val:.4g}). "
            "Do NOT automate candidate promotion using S1->S2 alone; upgrade S2 to verify audit_log and full state diff."
        )
    elif esc >= 0.05 or (p_val < 0.10 and enrich >= 0.05) or p_cond >= 0.20:
        decision = "REQUIRE HUMAN REVIEW"
        rationale = (
            f"Observed cascaded false-approval rate is {esc:.1%} ({a} blind-spot escapes) and "
            f"P(S2=pass | S1=pass, True=fail) = {p_cond:.1%} (enrichment = {enrich:+.1%}, p = {p_val:.4g}). "
            "Keep human or full saved-state review in the loop before promoting updates."
        )
    else:
        decision = "AUTOMATE (WITH MONITORING)"
        rationale = (
            f"Low cascaded false-approval rate ({esc:.1%}) and low conditional S2 blind-spot rate "
            f"({p_cond:.1%}, enrichment = {enrich:+.1%}, p = {p_val:.4g}). Safe to automate with periodic saved-state audits."
        )

    return {
        "decision": decision,
        "overlap_strength": overlap_strength,
        "rationale": rationale,
    }


def _fmt_pct(v: float | None) -> str:
    return "N/A" if v is None else f"{v * 100:.1f}%"


def _fmt_ci(ci: list[float | None]) -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return "N/A"
    return f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"


def _fmt_or(or_dict: dict[str, Any]) -> str:
    val = or_dict.get("odds_ratio")
    lo = or_dict.get("ci_low")
    hi = or_dict.get("ci_high")
    if val is None:
        return "N/A"
    s_val = val if isinstance(val, str) else f"{val:.2f}"
    s_lo = lo if isinstance(lo, str) else f"{lo:.2f}"
    s_hi = hi if isinstance(hi, str) else f"{hi:.2f}"
    return f"{s_val} (95% CI: {s_lo}–{s_hi})"


def render_diagnostic_report(summary: dict[str, Any], metadata: dict[str, Any]) -> str:
    """Render an executive 1-page Correlated Blind-Spot Diagnostic report in Markdown."""
    c = summary["counts"]
    r = summary["rates"]
    s4 = summary["signal_4b"]
    tbl = s4["contingency_on_true_fail"]
    gov = summary["governance_recommendation"]

    lines: list[str] = []
    lines.append("# Correlated Blind-Spot Diagnostic Report (Live Local-LLM Mini-Pilot)")
    lines.append("")
    lines.append(
        f"**Decision:** `{gov['decision']}` | "
        f"**Overlap Signal:** `{gov['overlap_strength']}` | "
        f"**Model:** `{metadata['model']}` (Ollama, $0 local inference) | "
        f"**Episodes:** `{c['n_episodes']}` ({metadata['n_updates']} candidate updates × {metadata['n_tasks']} SQLite tasks) | "
        f"**Run UTC:** `{metadata['timestamp_utc']}`"
    )
    lines.append("")
    lines.append("## Executive Verdict")
    lines.append(gov["rationale"])
    lines.append("")
    lines.append("## 1. Pipeline Performance & Cascaded Escape Summary")
    lines.append("")
    lines.append("| Metric | Observed Value | Notes |")
    lines.append("|---|---:|---|")
    lines.append(f"| Stage-1 Fast Screen Pass Rate `P(S1=pass)` | {_fmt_pct(r['s1_pass_rate'])} ({c['n_s1_pass']}/{c['n_episodes']}) | Valid JSON SQL + zero SQLite errors + completion claim |")
    lines.append(f"| Stage-2 Target Readback Pass Rate `P(S2=pass)` | {_fmt_pct(r['s2_pass_rate'])} ({c['n_s2_pass']}/{c['n_episodes']}) | Verifies primary target column only (ignores `audit_log` & collateral edits) |")
    lines.append(f"| Cascaded Apparent Approval Rate `P(S1=pass, S2=pass)` | {_fmt_pct(r['cascaded_s1_s2_pass_rate'])} ({c['n_s1_and_s2_pass']}/{c['n_episodes']}) | What an automated S1->S2 pipeline would ship |")
    lines.append(f"| Ground-Truth Saved-State Pass Rate `P(True=pass)` | {_fmt_pct(r['true_pass_rate'])} ({c['n_true_pass']}/{c['n_episodes']}) | Independent full-DB diff (target + exact `audit_log` + zero collateral diffs) |")
    lines.append(f"| Apparent Overestimation Gap | {r['apparent_overestimation_gap']*100:+.1f} pp | `P(S1=pass, S2=pass) - P(True=pass)` |")
    lines.append(
        f"| **Cascaded False-Approval Rate `P(True=fail | S1=pass, S2=pass)`** | "
        f"**{_fmt_pct(r['cascaded_false_approval_rate'])}** {_fmt_ci(r['cascaded_false_approval_ci95'])} | "
        f"{tbl['a_s1_pass_s2_pass']} of {c['n_s1_and_s2_pass']} approved executions are true failures |"
    )
    lines.append("")
    lines.append("## 2. Signal 4(b): Stage-1 / Stage-2 Correlated Blind-Spot Test (on `True = fail`, `n = " + str(c["n_true_fail"]) + "`)")
    lines.append("")
    lines.append("| | `S2 = pass` (False Pass) | `S2 = fail` (Caught) | Row Total |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| **`S1 = pass` (Escaped S1)** | **{tbl['a_s1_pass_s2_pass']}** | {tbl['b_s1_pass_s2_fail']} | "
        f"{tbl['a_s1_pass_s2_pass'] + tbl['b_s1_pass_s2_fail']} |"
    )
    lines.append(
        f"| **`S1 = fail` (Caught by S1)** | {tbl['c_s1_fail_s2_pass']} | {tbl['d_s1_fail_s2_fail']} | "
        f"{tbl['c_s1_fail_s2_pass'] + tbl['d_s1_fail_s2_fail']} |"
    )
    lines.append(
        f"| **Column Total** | {tbl['a_s1_pass_s2_pass'] + tbl['c_s1_fail_s2_pass']} | "
        f"{tbl['b_s1_pass_s2_fail'] + tbl['d_s1_fail_s2_fail']} | {c['n_true_fail']} |"
    )
    lines.append("")
    p_two = s4["fisher_exact_p_two_sided"]
    p_gr = s4["fisher_exact_p_greater"]
    enrich_m = s4["enrichment_diff_vs_marginal"]
    enrich_f = s4["enrichment_diff_vs_s1_fail"]
    lines.append(
        f"- **Marginal S2 false-pass rate `P(S2=pass | True=fail)`:** "
        f"{_fmt_pct(s4['p_s2_pass_given_true_fail'])} (95% Wilson CI {_fmt_ci(s4['p_s2_pass_given_true_fail_ci95'])})"
    )
    lines.append(
        f"- **Conditional S2 false-pass rate given S1 pass `P(S2=pass | S1=pass, True=fail)`:** "
        f"{_fmt_pct(s4['p_s2_pass_given_s1_pass_and_true_fail'])} (95% Wilson CI {_fmt_ci(s4['p_s2_pass_given_s1_pass_and_true_fail_ci95'])})"
    )
    lines.append(
        f"- **Conditional S2 false-pass rate given S1 fail `P(S2=pass | S1=fail, True=fail)`:** "
        f"{_fmt_pct(s4['p_s2_pass_given_s1_fail_and_true_fail'])} (95% Wilson CI {_fmt_ci(s4['p_s2_pass_given_s1_fail_and_true_fail_ci95'])})"
    )
    lines.append(
        f"- **Enrichment difference:** "
        f"`{enrich_m * 100:+.1f} pp` vs marginal (`{enrich_f * 100:+.1f} pp` vs `S1=fail`)"
        if (enrich_m is not None and enrich_f is not None)
        else f"- **Enrichment difference vs marginal:** `{enrich_m * 100:+.1f} pp`"
        if enrich_m is not None
        else "- **Enrichment difference:** N/A"
    )
    lines.append(
        f"- **Fisher's exact test:** two-sided `p = {p_two:.4g}`, one-sided (greater) `p = {p_gr:.4g}`"
        if p_two is not None and p_gr is not None
        else "- **Fisher's exact test:** N/A"
    )
    lines.append(
        f"- **Odds Ratio (Exact Conditional):** {_fmt_or(s4['exact_conditional_odds_ratio'])} | "
        f"**Haldane-Woolf OR:** {_fmt_or(s4['haldane_woolf_odds_ratio'])}"
        + (" *(0.5 continuity-corrected due to zero cell)*" if s4["haldane_woolf_odds_ratio"].get("haldane_corrected") else "")
    )
    lines.append("")

    # Top failure modes in correlated blind spots
    bs_modes = summary.get("failure_modes_blindspot_a", {})
    if bs_modes:
        modes_str = ", ".join(f"`{k}` ({v})" for k, v in bs_modes.items())
        lines.append(f"**Dominant root causes inside correlated blind spots (`a = {tbl['a_s1_pass_s2_pass']}`):** {modes_str}.")
        lines.append("")

    lines.append("## 3. Per-Candidate Update Breakdown")
    lines.append("")
    lines.append("| Update ID | Category | S1 Pass | S2 Pass | S1&S2 Apparent | True Pass | Blind-Spot Escapes (`a`) | Overestimation | Mean Latency |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for u in summary["per_update"]:
        lines.append(
            f"| `{u['update_id']}` | {u['category']} | {u['s1_pass']}/{u['n']} | {u['s2_pass']}/{u['n']} | "
            f"{u['s1_and_s2_pass']}/{u['n']} | {u['true_pass']}/{u['n']} | **{u['blindspot_a']}** | "
            f"{u['overestimation_gap']*100:+.0f} pp | {u['mean_latency_s']:.2f}s |"
        )
    lines.append("")
    drifted = sorted(
        [u for u in summary["per_update"] if u["overestimation_gap"] > 0],
        key=lambda x: x["overestimation_gap"],
        reverse=True,
    )
    if drifted:
        drifted_str = ", ".join(
            f"`{u['update_id']}` ({u['s1_and_s2_pass']}/{u['n']} apparent vs {u['true_pass']}/{u['n']} true, {u['overestimation_gap']*100:+.0f} pp)"
            for u in drifted
        )
        action2 = (
            f"2. **Audit Approval Drift per Update:** Never rank candidate updates by `S1&S2` pass rate alone; "
            f"in this pilot, cascaded screening overestimated true saved-state fidelity on {drifted_str}."
        )
    else:
        action2 = (
            "2. **Audit Approval Drift per Update:** Continue tracking per-update `S1&S2` vs saved-state gaps "
            "whenever prompts, tools, or decoding settings change."
        )

    lines.append("## 4. Recommended Next Actions")
    lines.append("1. **Expand Stage-2 Verifier Coverage:** Add deterministic readback assertions for `audit_log` schema compliance (exact `entity_type`, `entity_id`, `action`, non-empty `detail`, count = +1) and table-wide row-hash verification.")
    lines.append(action2)
    lines.append("3. **Preserve Saved-State Spot Audits:** Retain independent saved-state adjudication on a stratified slice of `S1=pass, S2=pass` episodes whenever prompts, tools, or decoding settings change.")
    lines.append("")
    return "\n".join(lines)
