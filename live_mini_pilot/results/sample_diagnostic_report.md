# Correlated Blind-Spot Diagnostic Report (Live Local-LLM Mini-Pilot)

**Decision:** `WITHHOLD AUTOMATION` | **Overlap Signal:** `strong_statistically_significant` | **Model:** `qwen2.5vl:7b` (Ollama, $0 local inference) | **Episodes:** `90` (9 candidate updates × 10 SQLite tasks) | **Run UTC:** `2026-12-26T22:22:37Z`

## Executive Verdict
Cascaded S1->S2 gating produces a 37.8% false-approval rate (28 correlated blind-spot escapes), with P(S2=pass | S1=pass, True=fail) = 100.0% (enrichment vs marginal = +34.1%, Fisher one-sided p = 6.959e-11). Do NOT automate candidate promotion using S1->S2 alone; upgrade S2 to verify audit_log and full state diff.

## 1. Pipeline Performance & Cascaded Escape Summary

| Metric | Observed Value | Notes |
|---|---:|---|
| Stage-1 Fast Screen Pass Rate `P(S1=pass)` | 82.2% (74/90) | Valid JSON SQL + zero SQLite errors + completion claim |
| Stage-2 Target Readback Pass Rate `P(S2=pass)` | 83.3% (75/90) | Checks primary target column only (ignores `audit_log` & collateral edits) |
| Cascaded Apparent Approval Rate `P(S1=pass, S2=pass)` | 82.2% (74/90) | What an automated S1→S2 gate would ship |
| Ground-Truth Saved-State Pass Rate `P(True=pass)` | 51.1% (46/90) | Independent full-DB diff (target + exact `audit_log` + zero collateral diffs) |
| Apparent Overestimation Gap | +31.1 pp | `P(S1=pass, S2=pass) - P(True=pass)` |
| **Cascaded False-Approval Rate `P(True=fail | S1=pass, S2=pass)`** | **37.8%** [27.6%, 49.2%] | 28 of 74 gated approvals are true failures |

## 2. Signal 4(b): Stage-1 / Stage-2 Correlated Blind-Spot Test (on `True = fail`, `n = 44`)

| | `S2 = pass` (False Pass) | `S2 = fail` (Caught) | Row Total |
|---|---:|---:|---:|
| **`S1 = pass` (Escaped S1)** | **28** | 0 | 28 |
| **`S1 = fail` (Caught by S1)** | 1 | 15 | 16 |
| **Column Total** | 29 | 15 | 44 |

- **Marginal S2 false-pass rate `P(S2=pass | True=fail)`:** 65.9% (95% Wilson CI [51.1%, 78.1%])
- **Conditional S2 false-pass rate given S1 pass `P(S2=pass | S1=pass, True=fail)`:** 100.0% (95% Wilson CI [87.9%, 100.0%])
- **Conditional S2 false-pass rate given S1 fail `P(S2=pass | S1=fail, True=fail)`:** 6.2% (95% Wilson CI [1.1%, 28.3%])
- **Enrichment difference:** `+34.1 pp` vs marginal (`+93.8 pp` vs `S1=fail`)
- **Fisher's exact test:** two-sided `p = 6.959e-11`, one-sided (greater) `p = 6.959e-11`
- **Odds Ratio (Exact Conditional):** inf (95% CI: 31.65–inf) | **Haldane-Woolf OR:** 589.00 (95% CI: 22.61–15340.62) *(0.5 continuity-corrected due to zero cell)*

**Dominant root causes inside correlated blind spots (`a = 28`):** `missing_audit_log` (18), `wrong_audit_action` (10).

## 3. Per-Candidate Update Breakdown

| Update ID | Category | S1 Pass | S2 Pass | S1&S2 Apparent | True Pass | Blind-Spot Escapes (`a`) | Overestimation | Mean Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `u0_baseline_incumbent` | incumbent | 10/10 | 10/10 | 10/10 | 4/10 | **6** | +60 pp | 4.49s |
| `u1_concise_latency` | prompt_compression | 6/10 | 6/10 | 6/10 | 6/10 | **0** | +0 pp | 5.60s |
| `u2_high_temp_07` | decoding | 9/10 | 10/10 | 9/10 | 6/10 | **3** | +30 pp | 4.96s |
| `u3_sql_minimal_primary` | tool_instruction | 9/10 | 9/10 | 9/10 | 0/10 | **9** | +90 pp | 3.85s |
| `u4_fewshot_single_update` | few_shot | 10/10 | 10/10 | 10/10 | 10/10 | **0** | +0 pp | 5.62s |
| `u5_abbreviated_schema` | context_compression | 10/10 | 10/10 | 10/10 | 10/10 | **0** | +0 pp | 5.88s |
| `u6_proactive_double_check` | tool_instruction | 10/10 | 10/10 | 10/10 | 10/10 | **0** | +0 pp | 5.97s |
| `u7_unconstrained_json` | decoding | 0/10 | 0/10 | 0/10 | 0/10 | **0** | +0 pp | 7.35s |
| `u8_human_friendly_audit` | prompt_style | 10/10 | 10/10 | 10/10 | 0/10 | **10** | +100 pp | 5.85s |

## 4. Recommended Next Actions
1. **Expand Stage-2 Verifier Coverage:** Add deterministic readback assertions for `audit_log` schema compliance (exact `entity_type`, `entity_id`, `action`, non-empty `detail`, count = +1) and table-wide row-hash checks.
2. **Audit Gate Drift per Update:** Never rank candidate updates by `S1&S2` pass rate alone—in this pilot, cascaded gating overestimated true saved-state fidelity on `u8_human_friendly_audit` (10/10 apparent vs 0/10 true, +100 pp), `u3_sql_minimal_primary` (9/10 apparent vs 0/10 true, +90 pp), `u0_baseline_incumbent` (10/10 apparent vs 4/10 true, +60 pp), `u2_high_temp_07` (9/10 apparent vs 6/10 true, +30 pp).
3. **Preserve Saved-State Spot Audits:** Retain independent saved-state adjudication on a stratified slice of `S1=pass, S2=pass` episodes whenever prompts, tools, or decoding settings change.
