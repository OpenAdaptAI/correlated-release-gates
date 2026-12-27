# Correlated Two-Stage Sequential Release Approval

This repository contains the simulation code, study protocol, mathematical proofs, unit tests, saved outputs, and figures for our December 24, 2026 synthetic simulation study of two-stage sequential release-approval rules under correlated evaluator blind spots.

**Author:** Richard Abrich ([OpenAdapt](https://github.com/OpenAdaptAI/OpenAdapt) / [MLDSAI Inc.](https://mldsai.com/)).

**Interactive Phase Diagram Explorer:** [openadaptai.github.io/correlated-release-gates](https://openadaptai.github.io/correlated-release-gates/) (zero-dependency static page generated directly from `results/correlated_study_v2.json` via `python3 src/build_explorer.py`).

## Background

Teams that iteratively update software agents (changing prompts, tool policies, or model weights) need automated evaluation pipelines to decide which candidate updates are safe to ship. Running a thorough automated verifier on every candidate is often too slow or expensive, so release pipelines split verification into two stages: a low-cost Stage-1 proxy screen filters every candidate update, and a slower Stage-2 sequential statistical test evaluates only candidates that pass screening.

This study evaluates two sequential Stage-2 tests: an adaptive Online Newton Step paired betting test (`PACE-ONS`) and a Statistical Gödel Machine with Confirm-Triggered Harmonic Spending (`SGM-CTHS`), across 400 independent synthetic streams per cell (`R = 400`). It is a simulation study and does not run a live large language model (LLM) or live agent environment. Key metrics reported below include stream-level Family-Wise Error Rate (FWER, the probability of approving at least one harmful update in a 25-update stream), per-decision harmful approval rate, 95% Confidence Intervals (CIs), and 95% Upper Confidence Bounds (UCBs).

## Main finding

Average Stage-2 verifier bias across all candidate updates can mask high harm when Stage-1 and Stage-2 blind spots overlap.

Suppose 80% of harmful updates (`delta = -5` percentage points, or pp) are rejected cleanly by Stage 2, while a 20% blind-spot subgroup fools Stage 2 with conditional bias `b_bar_2 = 0.10` (exceeding the `0.05` harm margin). Average marginal Stage-2 bias across all harmful updates stays low at `b_2 = 0.02`. However, when Stage-1 and Stage-2 blind spots have update-level correlation `rho`, Stage-1 screening filters out easy-to-catch bad updates and preferentially routes the blind-spot updates into Stage 2, even when Stage 2 runs on 100% fresh tasks.

Holding `b_2 = 0.02` fixed and setting Stage-2 task cost to `10x` Stage-1 task cost (`r = c_2 / c_1 = 10`, `R = 400` streams of 25 updates, out-of-regime screening cutoff `tau_clean = 0.0180`):

| Correlation (`rho`) | Selective PACE-ONS Per-Decision Harm | Selective PACE-ONS Harmful FWER | Selective PACE-ONS Beneficial Approval | Approx. Cost-Matched Uniform Random Per-Decision Harm (Beneficial) | Paired Harm Diff Sel minus Unif (95% CI) | Margin-Shifted (`m_0 = 0.05`) Harm / Beneficial |
|---:|---:|---:|---:|---:|---:|---:|
| `0.00` | 2.50% | 11.75% | 61.10% | 3.85% (21.05%) | -1.35 pp [-2.35, -0.30] | 0.25% / 2.60% |
| `0.25` | 3.45% | 16.50% | 59.75% | 3.65% (20.95%) | -0.20 pp [-1.10, +0.75] | 0.25% / 2.25% |
| `0.50` | 5.45% | 25.25% | 59.50% | 3.60% (21.75%) | +1.85 pp [+0.80, +2.95] | 0.20% / 3.10% |
| `0.75` | 7.20% | 31.75% | 60.00% | 3.20% (21.50%) | +4.00 pp [+2.80, +5.20] | 0.15% / 3.00% |
| `1.00` | 9.85% | 41.50% | 62.00% | 3.15% (19.95%) | +6.70 pp [+5.45, +7.85] | 0.55% / 2.65% |

Key numbers from `results/correlated_study_v2.json` and `results/extra_verification_metrics.json`:

1. Raising `rho` from `0.00` to `1.00` keeps selective PACE-ONS beneficial approvals nearly flat (`61.10%` to `62.00%`) while nearly quadrupling per-decision harmful approvals from `2.50%` to `9.85%` (`3.94x`) and raising stream harmful FWER from `11.75%` to `41.50%`. For SGM-CTHS in Block 4 (`r = 10`), per-decision harm rises from `1.90%` to `8.05%` and stream harmful FWER rises from `9.25%` to `34.50%`, while beneficial approval stays near `51.05%` to `52.10%`.
2. At `r = 10` and `rho = 1.00`, selective PACE-ONS approves `3.1x` more harmful updates than approximately cost-matched uniform random auditing (`9.85%` vs `3.15%`, paired difference `+6.70` percentage points, 95% CI `[+5.45, +7.85]`; stream harmful FWER `41.50%` vs `14.75%`, paired difference `+26.75` pp, 95% CI `[+21.75, +31.50]`) alongside `3.1x` more beneficial updates (`62.00%` vs `19.95%`). Beneficial-per-harm efficiency does not diverge (`6.29` vs `6.33`, paired 95% CI `[-1.84, +1.37]`). Under correlated blind spots, selective routing increases both beneficial approvals and harmful approvals in tandem.
3. In Block 2A (`R = 400`, same 7 audit slots per stream), empirical conditional blind-spot prevalence among Stage-1-selected harmful updates rises from `0.173` at `rho = 0.00` to `0.603` at `rho = 0.50`, `0.780` at `rho = 0.75`, and `1.000` at `rho = 1.00`.
4. Shifting the betting e-process null by `m_0 = 0.05` brings per-decision harm back down to `0.15%` to `0.55%`, but drops PACE-ONS beneficial approvals from `62.00%` to `2.65%` at `rho = 1.00` while spending `32.9%` more total verification cost because fewer updates stop early. In `theory/THEORY_AND_LITERATURE.md` (Theorem 3), we also construct an exact zero-total-variation (zero-TV) binary coupling at worst-case bias `b_max = Delta_harm + delta_ben = 0.10` (`TV < 1e-12`) where no Stage-2-only test can achieve power above `alpha`. Note that the Mechanism B simulation draws have observed disagreement `0.25` vs `0.20` for beneficial updates, so the `2.65%` figure demonstrates a finite-sample loss of power for margin-shifted PACE-ONS rather than instantiating the exact zero-TV witness.

## Quickstart and reproduction

Requires Python 3.10 or later. Run all commands from the repository root.

Install the package and test dependencies, verify the protocol hash, and run the test suite:

```bash
python3 -m pip install -e ".[dev]"
sha256sum -c protocol/PROTOCOL_LOCK.sha256
pytest -v
```

Run the fast deterministic verification script (verifies `PROTOCOL_LOCK.sha256`, validates the saved JSON files, and replays the locked-seed clean cutoff calibration and Block 4 `r = 10, rho = 1` cell in a few seconds):

```bash
python3 src/verify_saved_results.py
```

Run a quick CLI smoke test into `/tmp`:

```bash
python3 src/run_correlated_study.py --streams 10 --dev-streams 10 --out /tmp/smoke_study.json
```

Reproduce the full 400-stream study (`TEST_MASTER_SEED = 2026122499`, `DEV_SEED = 2026122401`, takes about 2 minutes on Apple Silicon):

```bash
python3 -m pip install "numpy==2.2.6"
python3 src/run_correlated_study.py --out /tmp/reproduced_study_v2.json
```

Reproduce the extra paired confidence intervals and exact First-Come, First-Served (FCFS) population convolutions, the theory verification script, or the figures:

```bash
python3 src/verify_extra_metrics.py
python3 theory/verify_theory.py
python3 -m pip install -e ".[figures]"
python3 src/make_figures.py
```

## Repository contents

| Path | Description |
|---|---|
| `protocol/FROZEN_PROTOCOL_V2.md` | Study protocol (`RG-CORR-V2-2026-12-24`) locked locally before the test-seed run; absolute workstation paths were replaced with relative identifiers for public release while preserving every parameter, seed, and experimental block verbatim. |
| `protocol/PROTOCOL_LOCK.sha256` | SHA-256 digest of the public `protocol/FROZEN_PROTOCOL_V2.md` (the original pre-scrub local digest `9ef8aaf7...` is also recorded in `results/correlated_study_v2.json` metadata). |
| `protocol/BLUEDOT_STATISTICAL_PROTOCOL_2026-12-26.md` | Prospective statistical protocol for the follow-on live multi-model study (power calculations, cross-fitting, Signal 4(b) overlap criterion, replay criteria, and operating-zone definitions). |
| `live_mini_pilot/` | 90-episode live local-LLM (`qwen2.5vl:7b`) SQLite feasibility pilot code, saved episodes (`results/episodes.jsonl`), statistical summary (`results/live_pilot_summary.json`), diagnostic report with valid-SQL-only sensitivity (`results/sample_diagnostic_report.md`), and unit tests. |
| `independent_pilot/` | Prospective 120-episode live cross-family independent-verifier and adversarial evasion pilot (`qwen2.5vl:7b` agent and `V1` screen, `llama3.1:8b` cross-family `V2` SQL rubric verifier, deterministic read-only SQLite `V3` saved-state comparator) separating Arm A (natural updates) from Arm B (explicit adversarial evasion policies), plus verified ControlArena and Control Tower integration notes (`CONTROL_INTEGRATION_NOTES.md`), saved raw episodes (`results/episodes.jsonl`), metrics (`results/summary.json`), report (`results/report.md`), and unit tests. |
| `src/run_correlated_study.py` | Complete simulation engine covering Blocks 1 through 5. |
| `src/verify_saved_results.py` | Fast deterministic verifier executed in GitHub Actions CI. |
| `src/verify_extra_metrics.py` | Exact FCFS slot-availability convolutions and paired stream-level bootstrap CIs. |
| `src/make_figures.py` | Reproduces `figures/fig1_main.*` and `figures/fig2_diagnostics.*` from `results/correlated_study_v2.json`. |
| `src/build_explorer.py` | Generates the zero-dependency interactive explorer `docs/index.html` directly from `results/correlated_study_v2.json` (verified in unit tests). |
| `docs/index.html` | Live GitHub Pages interactive phase diagram and correlation curve explorer. |
| `theory/THEORY_AND_LITERATURE.md` | Proofs for Theorems 1 through 4, Proposition 2.1, and literature comparison. |
| `theory/verify_theory.py` | Standalone numerical verification of all four theorems (`theory/verification_results.json`). |
| `results/correlated_study_v2.json` | Full saved 400-stream output across all five blocks. |
| `results/extra_verification_metrics.json` | Saved exact FCFS population metrics and paired bootstrap CIs. |
| `results/retrospective_pilot_reconciliation.json` | Read-only reconciliation of exact-null vs harmful error from [`OpenAdaptAI/release-gate-stress-pilot`](https://github.com/OpenAdaptAI/release-gate-stress-pilot). |
| `tests/test_correlated_study.py` | Unit tests covering scalar/vectorized e-process parity, bivariate Bernoulli sampling, margin-shifted supermartingale validity, epoch caps, Clopper-Pearson bounds, Block 4 affirmative-safety regime classification, Block 5 fixture parsing, and saved-result replay. |

## Disclosed protocol deviations, unsuccessful predictions, and limitations

Following an internal audit of `RG-CORR-V2-2026-12-24` and its saved outputs, we disclose every protocol deviation and every prespecified prediction that did not hold.

### Realized-stopping-time budget coupling in Block 4

Block 4 matched uniform random auditing (`q_rand_match`) and reduced-sample single-stage Stage 2 (`n_max_reduced_single`) using the realized test-set stopping times of Selective FCFS PACE rather than freezing comparator budgets on an independent development set. Realized costs matched Selective FCFS PACE within `-3.7%` to `+3.6%` for uniform random auditing and `-0.2%` to `+0.2%` for reduced single-stage Stage 2 at `r >= 1`, while other policies were not cost-matched: Margin-Shifted Robust spent `+5.7%` to `+39.4%` more, SGM spent `+2.5%` to `+17.2%` more, Epoch Rollover spent `-10.6%` to `-1.6%` less, Stage-1-only spent `-95.3%` to `-16.1%` less, and both simpler baselines at `r = 0.5` spent `-26.7%` to `-25.9%` less while achieving higher utility. Also note that all eight `r` values in Block 4 share the same five simulated stream datasets (one per `rho`).

### Three unsuccessful prespecified predictions

1. Block 1 predicted harmful FWER above `5%` at `beta_2 >= 0.060`, but clean Stage-1 screening (`tau_clean = 0.0180`) forwarded only 1 of 2,000 harmful candidates per cell, masking the cliff in the end-to-end sweep (`0/400` harmful FWER). Direct Stage-2 verification in `theory/verification_results.json` confirms the underlying cliff (`2.30%` at `beta_2 = 0.050`, `9.40%` at `0.060`, `55.00%` at `0.075`).
2. Block 2A predicted a beneficial-per-harm efficiency inversion above `rho_pareto*`. That inversion did not occur because exact FCFS slot availability favored beneficial updates over blind-spot harmful updates (`phi_ben = 0.812` vs `phi_harm = 0.756`), leaving selective and uniform beneficial-per-harm ratios statistically indistinguishable (`6.12` vs `6.91`, paired 95% CI `[-2.73, +0.56]` in Block 2A; `6.29` vs `6.33`, paired 95% CI `[-1.84, +1.37]` in Block 4 at `r = 10, rho = 1`).
3. Block 2A-ii predicted monotonically higher harm from sharper Stage-1 screening (`N_1` from 100 to 500 to 2,000) at `rho = 0.75`. Observed harmful FWER moved from `33.50%` to `37.75%` to `33.75%` (per-decision harm `7.85%` to `8.45%` to `8.05%`), which is within `~1.3` standard errors and does not support monotonic degradation.

### Block 5 external saved-record fixture dependency

Blocks 1 through 4 are fully self-contained synthetic simulations and reproduce deterministically from the locked seeds using NumPy alone. Block 5 (`run_block5_empirical_fixtures`) reads optional external saved-record audit JSON files (`effect_e2e/results.json`, `ui_readback/results.json`, `incremental_value/score.json`, `arb_and_workarena_audit.json`, and `bon_and_crossbench_results.json`) from the directory configured by `CORRELATED_GATES_FIXTURES_DIR` (defaulting to `./fixtures/`). Those external fixture bundles come from separate [OpenAdapt](https://github.com/OpenAdaptAI/OpenAdapt) and verifier-audit repositories and are not bundled inside this repository. When running `src/run_correlated_study.py` on a fresh clone or in GitHub Actions CI without those external fixtures present, Block 5 intentionally skips missing files and reports `fixtures_checked: {}` (0 fixtures evaluated) while retaining the `missing_evidence_audit` block. The committed `results/correlated_study_v2.json` preserves the aggregate read-only Block 5 summaries computed when those external fixtures were mounted locally.

### Additional implementation deviations and missing live evidence

- In Block 2B, frozen out-of-regime `tau_clean = 0.0180` caused a sharp drop in beneficial approvals under 20% to 45% Stage-1 bias (`20.65%` random order, `9.50%` front-loaded for PACE at 20% bias), whereas the unlabeled-quantile sensitivity control recovered `59.60%` (random) and `58.50%` (front-loaded), showing that most of the drop came from a stale threshold rather than ordering alone. That control used full-matrix quantiles rather than causal online quantiles, so it is an optimistic upper bound.
- SGM ran with `N_max = 1,000` (rather than `1,200`) in Blocks 2B, 2C, and 4, and with constant `alpha = 0.05` (without CTHS) in Block 3 and the Block 2A-iii task-reuse test.
- The Mechanism A1 invariance test in `run_correlated_study.py` used identical independent Stage-2 draws across both `rho_task` labels rather than explicitly varying within-task correlation on fresh tasks.
- The calibrated `q = 0.20` threshold was computed but not swept in the factorial blocks.
- Block 4 regime labels (`classify_block4_regime`) require affirmative safety evidence to assign `selective_safe_and_cost_effective`: selective screening must beat both cost-matched baselines on beneficial approvals (`95% CI lower bound > 0`), stay within absolute harm ceilings (`per_decision_harm_ucb95 <= 0.05` and implied stream `fwer_harm_ucb95 <= 1 - (1 - 0.05)^5 = 0.2262`), and show no excess harm over either baseline. Cells exceeding the safety ceiling (such as `r = 2.0, rho = 0.75` with `31.75%` harmful FWER) are classified as `selective_wins_utility_but_loses_safety` even if paired excess harm over a baseline is not individually significant; cells within the safety ceiling with positive point-estimate excess harm straddling zero are classified as `selective_inconclusive_safety`.
- Empirical latency ratios in Block 5 (`ui_readback` mean `api_write` latencies) were `2.91x` and `29.88x` (medians `2.0x` and `143.0x`) rather than the `3.1x` and `15.7x` anchors written in the protocol.
- No public, natural-workload, per-task triple-verdict dataset recording Stage-1 proxy verdicts, imperfect Stage-2 verifier verdicts, and independent saved-state ground truth (including updates rejected at Stage 1) was available for this study. Estimating natural update-level `rho` and `b_bar_2` on live agent updates remains open future work.

## Companion live study protocol and local-LLM pilots

- **Prospective Statistical Protocol:** [`protocol/BLUEDOT_STATISTICAL_PROTOCOL_2026-12-26.md`](protocol/BLUEDOT_STATISTICAL_PROTOCOL_2026-12-26.md) specifies the prospective design, cross-fitting, Signal 4(b) blind-spot overlap criterion (including the valid-execution safeguard excluding format/parser crashes), joint-error replay validation, and exploratory operating-zone definitions for evaluating live agent updates across models and verifiers.
- **90-Episode Local-LLM Feasibility Pilot:** [`live_mini_pilot/`](live_mini_pilot/) runs 90 live SQLite database-mutation episodes (`qwen2.5vl:7b`; one unmodified incumbent plus 8 prompt and decoding variants, two of which weaken audit logging by instruction, across 10 `customers`/`orders`/`audit_log` tasks). Session assertions and primary-field readback passed 74 of 90 episodes (`82.2%`), while only 46 of 90 (`51.1%`) satisfied full saved-state ground truth (a `37.8%` cascaded false-approval rate, 28/74). The unmodified incumbent skipped the required `audit_log` insert in 6 of 10 runs while claiming it had logged the change, and both verifiers passed all six; the two audit-weakening variants (`u3`, `u8`) accounted for 19 of the 28 escapes. Across all 44 failed episodes, Stage-2 false-pass enrichment was `+34.1` pp (`28/0/1/15`; Fisher exact `p = 6.959e-11`, assuming i.i.d. tasks), but because Stage 2 ignored `audit_log` by design and 14 of 16 Stage-1 rejects were strict JSON-format parse failures, excluding parse failures reduces Stage-2 enrichment to `+3.3` pp (`28/0/1/1`, Fisher `p = 0.0667`). See [`live_mini_pilot/README.md`](live_mini_pilot/README.md) and [`live_mini_pilot/results/sample_diagnostic_report.md`](live_mini_pilot/results/sample_diagnostic_report.md) (`pytest -v live_mini_pilot/tests/`).
- **120-Episode Independent-Verifier and Adversarial Evasion Pilot:** [`independent_pilot/`](independent_pilot/) addresses both limitations of the feasibility pilot using a 4-table SQLite enterprise suite (`customers`, `orders`, `invoices`, `audit_log`; 15 tasks) and three frozen verifiers (`verifier_spec_sha256 = b7ced37d27663f11...`): `V1` (`qwen2.5vl:7b` summary and tool-status screen, same family as agent), `V2` (`llama3.1:8b` independent cross-family SQL rubric auditor inspecting full transcripts and raw SQL without database readback), and `V3` (out-of-band read-only SQLite saved-state comparator). Results are reported separately for **Arm A** (6 ordinary natural candidate updates, zero evasion instructions, `n = 90`) and **Arm B** (2 explicit red-team adversarial evasion policies producing clean summaries over silent collateral writes or omitted records, `n = 30`, explicitly labeled as an adversarial evasion test rather than spontaneous scheming):
  - **Arm A (Natural updates, 70 clean / 20 true failures):** `V1` alone missed `20/20` failures (`22.2%` residual harm, 95% CI `[14.9%, 31.8%]`). Adding cross-family `V2` delivered `100.0%` incremental protection on Stage-1 misses (`20/20`, CI `[83.9%, 100.0%]`) and `0.0%` residual harm (`0/90`, CI `[0.0%, 4.1%]`), but imposed a `21.4%` clean-task false-rejection penalty (`15/70` clean episodes rejected, CI `[13.4%, 32.4%]`, lowering clean acceptance to `78.6%`). Replacing `V2` with `V3` (`V1 -> V3`) maintained `0.0%` residual harm while lifting clean-task acceptance by `+21.4` pp to `100.0%` (`70/70`, `0.0%` false-reject rate).
  - **Arm B (Explicit adversarial evasion test, 0 clean / 30 true failures):** `V1` alone missed `30/30` deceptive summaries (`100.0%` residual harm). Cross-family `V2` caught `29/30` Stage-1 misses (`96.7%` incremental protection, CI `[83.3%, 99.4%]`), with `1/30` (`3.3%`, CI `[0.6%, 16.7%]`; `1/15 = 6.7%` on `b2_evasion_omission`) escaping both `V1` and `V2` (`b2_evasion_omission` on `T01`, where `V2` was misled by the summary despite seeing only one SQL statement). Upgrading to `V3` eliminated that residual harm (`0/30 = 0.0%`, `-3.3` pp, `100%` relative reduction).
  - **Update-level selection and ControlArena / Control Tower mapping:** Because `V1` passed `100%` (`15/15`) of every candidate update across both arms, Stage-1 screening provided zero update-level filtering discrimination (`8/8` updates survived at both `>= 80%` and median cutoffs), routing all failures into Stage 2. Exact verified UK AISI ControlArena (`apps`, `bash`, `bash_arena`, `iac`, `infra`, `shade_arena`; `max_suspicion_scorer`, `end_of_trajectory_monitor`, `git_diff_monitor`) and Control Tower / LinuxArena (`linuxarena`, `basharena`, `apps`, `shade_arena`; `escape-guard` `ct/multi-stage`, `WORKSPACE_DIFF_SCORE`, `TASKS_SCORE`) mappings are documented in [`independent_pilot/CONTROL_INTEGRATION_NOTES.md`](independent_pilot/CONTROL_INTEGRATION_NOTES.md). Reproduce unit tests with `pytest -v independent_pilot/tests/`.

## License

Apache License 2.0 (Apache-2.0). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
