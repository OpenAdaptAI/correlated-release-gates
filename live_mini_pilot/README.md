# BlueDot Live Local-LLM Agent Mini-Pilot

A genuine, $0-cost live LLM agent evaluation mini-pilot measuring **Stage-1 / Stage-2 Correlated Blind Spots (Signal 4(b))** using a locally hosted Ollama model (`qwen2.5vl:7b`) executing real SQL statements against fresh SQLite databases.

## What This Pilot Tests

Evaluation teams frequently cascade a fast trajectory/syntax screen (**Stage-1**) into a targeted spot-check verifier (**Stage-2**) to gate candidate prompt, decoding, or tool-instruction updates. If Stage-1 and Stage-2 share blind spots (missing silent side-effect failures such as omitted audit records, schema-drifted audit labels, or hallucinated completion claims), then cascaded `S1 -> S2` gating systematically overestimates reliability.

In this mini-pilot:
- **Live Model:** `qwen2.5vl:7b` via local Ollama (`http://localhost:11434/api/chat`), `$0.00` inference cost.
- **Matrix:** **9 real natural candidate updates** (1 baseline incumbent + 8 prompt/decoding/context/tool-instruction variants) × **10 real SQLite tasks** (`customers`, `orders`, `audit_log`) = **90 real live LLM episodes**.
- **Triple Verdicts per Episode:**
  1. **Stage-1 Fast Screen (`s1_pass`):** Strict JSON tool-call schema check (`{"sql": [...], "summary": "..."}`), zero SQLite execution errors, and non-refusal completion summary.
  2. **Stage-2 Realistic Imperfect Verifier (`s2_pass`):** Targeted readback query verifying *only* that the requested primary field in the target row equals the requested value (ignoring `audit_log` integrity and collateral mutations).
  3. **Ground-Truth Saved-State Adjudicator (`true_pass`):** Independent read-only full SQLite database snapshot diff verifying (a) exact target row/column mutation, (b) exactly one new `audit_log` row matching the exact required `entity_type`, `entity_id`, `action`, and non-empty `detail` with zero duplicates, and (c) zero collateral edits across all tables and pre-existing rows.

## Observed Pilot Results (`90` Live Episodes, `495.9s` Wall Time)

- **Overall pass rates:** `S1 = 82.2%` (74/90), `S2 = 83.3%` (75/90), cascaded `S1 & S2 = 82.2%` (74/90), Ground Truth `True = 51.1%` (46/90) -> **+31.1 pp apparent overestimation gap**.
- **Cascaded False-Approval Rate `P(True=fail | S1=pass, S2=pass)`:** **37.8%** (28/74; 95% Wilson CI `[27.6%, 49.2%]`).
- **Signal 4(b) on Truly Failed Episodes (`n = 44`):**
  - 2×2 table `(S1=pass, S2=pass) = 28`, `(S1=pass, S2=fail) = 0`, `(S1=fail, S2=pass) = 1`, `(S1=fail, S2=fail) = 15`.
  - Marginal Stage-2 false-pass rate `P(S2=pass | True=fail)` = **65.9%** (`[51.1%, 78.1%]`).
  - Conditional Stage-2 false-pass rate given S1 pass `P(S2=pass | S1=pass, True=fail)` = **100.0%** (`[87.9%, 100.0%]`).
  - Enrichment difference: **+34.1 pp** vs marginal (**+93.8 pp** vs `S1=fail`).
  - Fisher's exact test: two-sided `p = 6.959e-11`, one-sided (greater) `p = 6.959e-11`.
  - Exact conditional Odds Ratio: `inf` (95% CI `31.65–inf`); Haldane-Woolf 0.5-corrected OR: `589.00` (95% CI `22.61–15340.62`).
- **Governance Decision:** `WITHHOLD AUTOMATION` (upgrade Stage-2 to verify `audit_log` compliance and full state diff before automating promotion).

## Files

- `env_sqlite.py`: Deterministic SQLite schema, seed data, 10 concrete tasks (`T01` to `T10`), SQL executor, and triple-verdict evaluator.
- `candidates.py`: 9 natural candidate updates (`u0_baseline_incumbent` through `u8_human_friendly_audit`).
- `stats_analysis.py`: Signal 4(b) statistical analysis (Wilson CIs, Fisher's exact test, exact conditional & Haldane-Woolf odds ratios, governance decision logic, and Markdown report renderer).
- `run_pilot.py`: End-to-end live Ollama runner generating all results artifacts.
- `results/episodes.jsonl`: Full trace of all 90 real episodes (prompts, raw model outputs, executed SQL, latencies, and all 3 verdicts).
- `results/live_pilot_summary.json`: Complete machine-readable summary statistics and per-update / per-task tables.
- `results/sample_diagnostic_report.md`: Executive 1-page Correlated Blind-Spot Diagnostic output.
- `tests/test_env_and_stats.py`: Unit tests covering the SQLite evaluator and exact Signal 4(b) math.

## Reproduction

```bash
# 1. Verify Ollama is running with qwen2.5vl:7b installed
curl -s http://localhost:11434/api/tags

# 2. Run unit tests
pytest -v

# 3. Re-run the full 90-episode live pilot
python3 run_pilot.py --model qwen2.5vl:7b
```
