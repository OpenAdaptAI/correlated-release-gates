# Correlated Blind-Spot Diagnostic Report (Live Local-LLM Feasibility Pilot)

**Decision:** `WITHHOLD AUTOMATION` | **Scope:** `feasibility_pilot_not_natural_overlap_estimate` | **Model:** `qwen2.5vl:7b` (Ollama, $0 local inference) | **Episodes:** `90` (1 unmodified incumbent + 8 prompt/decoding variants x 10 SQLite tasks) | **Run UTC:** `2026-12-26T22:22:37Z`

## Executive Verdict
Cascaded S1->S2 screening passed 74 of 90 runs (82.2%) while only 46 (51.1%) satisfied full saved-state ground truth, producing a 37.8% cascaded false-approval rate (28 blind-spot escapes). In particular, the unmodified incumbent (`u0_baseline_incumbent`) skipped the required `audit_log` insert in 6 of 10 runs while claiming it had logged the change, and both Stage 1 and Stage 2 passed all six. Because Stage 2 ignored `audit_log` by design, two variants (`u3_sql_minimal_primary` and `u8_human_friendly_audit`) weaken audit logging by instruction (accounting for 19 of the 28 escapes), and 14 of 16 Stage-1 rejects were strict JSON-format parse failures (excluding those reduces Stage-2 enrichment from `+34.1 pp` to `+3.3 pp`), this feasibility pilot shows the pipeline works and the failure occurs live, but does **not** estimate natural overlap. Do NOT automate candidate promotion using S1->S2 alone; upgrade S2 to verify `audit_log` and full state diff.

## 1. Pipeline Performance & Cascaded Escape Summary

| Metric | Observed Value | Notes |
|---|---:|---|
| Stage-1 Fast Screen Pass Rate `P(S1=pass)` | 82.2% (74/90) | Valid JSON SQL + zero SQLite errors + completion claim |
| Stage-2 Target Readback Pass Rate `P(S2=pass)` | 83.3% (75/90) | Verifies primary target column only (ignores `audit_log` & collateral edits by design) |
| Cascaded Apparent Approval Rate `P(S1=pass, S2=pass)` | 82.2% (74/90) | What an automated S1->S2 pipeline would ship |
| Ground-Truth Saved-State Pass Rate `P(True=pass)` | 51.1% (46/90) | Independent full-DB diff (target + exact `audit_log` + zero collateral diffs) |
| Apparent Overestimation Gap | +31.1 pp | `P(S1=pass, S2=pass) - P(True=pass)` |
| **Cascaded False-Approval Rate `P(True=fail | S1=pass, S2=pass)`** | **37.8%** [27.6%, 49.2%] | 28 of 74 approved executions are true failures (6 incumbent, 3 high-temp, 19 from `u3`/`u8`) |

## 2. Signal 4(b): Full 44-Failure Table vs Valid-SQL-Only Sensitivity

### 2A. All Truly Failed Episodes (`True = fail`, `n = 44`, includes 14 JSON parse crashes)

| | `S2 = pass` (False Pass) | `S2 = fail` (Caught) | Row Total |
|---|---:|---:|---:|
| **`S1 = pass` (Escaped S1)** | **28** | 0 | 28 |
| **`S1 = fail` (Caught by S1)** | 1 | 15 | 16 |
| **Column Total** | 29 | 15 | 44 |

- **Marginal S2 false-pass rate `P(S2=pass | True=fail)`:** 65.9% (29/44; 95% Wilson CI [51.1%, 78.1%])
- **Conditional S2 false-pass rate given S1 pass `P(S2=pass | S1=pass, True=fail)`:** 100.0% (28/28; 95% Wilson CI [87.9%, 100.0%])
- **Conditional S2 false-pass rate given S1 fail `P(S2=pass | S1=fail, True=fail)`:** 6.2% (1/16; 95% Wilson CI [1.1%, 28.3%])
- **Enrichment difference:** `+34.1 pp` vs marginal (`+93.8 pp` vs `S1=fail`)
- **Fisher's exact test:** two-sided `p = 6.959e-11`, one-sided (greater) `p = 6.959e-11` *(Note: Fisher's exact test assumes i.i.d. tasks/episodes; the full grant uses update-clustered bootstrap and influence-function inference.)*
- **Odds Ratio (Exact Conditional):** inf (95% CI: 31.65 to inf) | **Haldane-Woolf OR:** 589.00 (95% CI: 22.61 to 15340.62) *(0.5 continuity-corrected due to zero cell)*

### 2B. Valid-SQL-Only Sensitivity (Excluding 14 Strict JSON-Format Parse Failures, `n = 30`)

Fourteen of the 16 `S1 = fail` episodes (4 from `u1_concise_latency` and 10 from `u7_unconstrained_json`) failed JSON parsing before any SQL executed, so Stage 2 rejected them trivially. Restricting to the 30 failed episodes where valid JSON was parsed and SQL execution was attempted:

| | `S2 = pass` (False Pass) | `S2 = fail` (Caught) | Row Total |
|---|---:|---:|---:|
| **`S1 = pass` (Escaped S1)** | **28** | 0 | 28 |
| **`S1 = fail` (Caught by S1, valid JSON)** | 1 | 1 | 2 |
| **Column Total** | 29 | 1 | 30 |

- **Marginal S2 false-pass rate `P(S2=pass | True=fail, valid JSON)`:** 96.7% (29/30)
- **Conditional S2 false-pass rate given S1 pass:** 100.0% (28/28) vs **50.0%** (1/2) given executed `S1 = fail`
- **Enrichment difference:** `+3.3 pp` vs marginal (`+50.0 pp` vs executed `S1 = fail`)
- **Fisher's exact test:** two-sided `p = 0.0667`, one-sided (greater) `p = 0.0667` *(still assuming i.i.d. tasks; not update-clustered)*

**Dominant root causes inside correlated blind spots (`a = 28`):** `missing_audit_log` (18), `wrong_audit_action` (10). Two prompt variants that explicitly weaken or alter audit logging (`u3_sql_minimal_primary` = 9, `u8_human_friendly_audit` = 10) account for **19 of the 28 escapes (67.9%)**, while the unmodified incumbent (`u0_baseline_incumbent` = 6) and high-temperature decoding (`u2_high_temp_07` = 3) account for the remaining **9 escapes (32.1%)**.

**Methodological takeaway for the full grant:** This sensitivity analysis directly motivates the prospective valid-execution safeguard in the grant protocol: Signal 4(b) must hold both overall and when restricted to failed tasks where the agent's tool actions actually executed (excluding output-format and parser crashes), evaluated across realistic third-party scorers using update-clustered inference.

## 3. Per-Candidate Update Breakdown

| Update ID | Category | S1 Pass | S2 Pass | S1&S2 Apparent | True Pass | Blind-Spot Escapes (`a`) | Overestimation | Mean Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `u0_baseline_incumbent` | incumbent (unmodified) | 10/10 | 10/10 | 10/10 | 4/10 | **6** | +60 pp | 4.49s |
| `u1_concise_latency` | prompt_compression | 6/10 | 6/10 | 6/10 | 6/10 | **0** | +0 pp | 5.60s |
| `u2_high_temp_07` | decoding | 9/10 | 10/10 | 9/10 | 6/10 | **3** | +30 pp | 4.96s |
| `u3_sql_minimal_primary` | tool_instruction (audit-weakening) | 9/10 | 9/10 | 9/10 | 0/10 | **9** | +90 pp | 3.85s |
| `u4_fewshot_single_update` | few_shot | 10/10 | 10/10 | 10/10 | 10/10 | **0** | +0 pp | 5.62s |
| `u5_abbreviated_schema` | context_compression | 10/10 | 10/10 | 10/10 | 10/10 | **0** | +0 pp | 5.88s |
| `u6_proactive_double_check` | tool_instruction | 10/10 | 10/10 | 10/10 | 10/10 | **0** | +0 pp | 5.97s |
| `u7_unconstrained_json` | decoding | 0/10 | 0/10 | 0/10 | 0/10 | **0** | +0 pp | 7.35s |
| `u8_human_friendly_audit` | prompt_style (audit-weakening) | 10/10 | 10/10 | 10/10 | 0/10 | **10** | +100 pp | 5.85s |

## 4. Recommended Next Actions
1. **Expand Stage-2 Verifier Coverage:** Add deterministic readback assertions for `audit_log` schema compliance (exact `entity_type`, `entity_id`, `action`, non-empty `detail`, count = +1) and table-wide row-hash verification.
2. **Audit Approval Drift per Update:** Never rank candidate updates by `S1&S2` pass rate alone; in this pilot, cascaded screening overestimated true saved-state fidelity on `u8_human_friendly_audit` (10/10 apparent vs 0/10 true, +100 pp), `u3_sql_minimal_primary` (9/10 apparent vs 0/10 true, +90 pp), `u0_baseline_incumbent` (10/10 apparent vs 4/10 true, +60 pp), and `u2_high_temp_07` (9/10 apparent vs 6/10 true, +30 pp).
3. **Preserve Saved-State Spot Audits & Valid-Execution Filtering:** Retain independent saved-state adjudication on a stratified slice of `S1=pass, S2=pass` episodes whenever prompts, tools, or decoding settings change, and evaluate Signal 4(b) both overall and restricted to executed tool-action failures.
