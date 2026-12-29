# Correlated Two-Stage Sequential Release Approval

This repository contains the synthetic simulation study, companion statistical protocol, local-LLM feasibility pilots (including the non-oracle V2 matched-step supplement and clustered power simulation), and an Inspect `.eval`/JSON Control Tower adapter prototype (`control_tower_adapter/`) for evaluating independent protection in layered AI agent oversight.

**Author:** Richard Abrich ([OpenAdapt](https://github.com/OpenAdaptAI/OpenAdapt) / [MLDSAI Inc.](https://mldsai.com/)).

**Interactive Phase Diagram Explorer:** [openadaptai.github.io/correlated-release-gates](https://openadaptai.github.io/correlated-release-gates/) (zero-dependency static page generated directly from `results/correlated_study_v2.json` via `python3 src/build_explorer.py`).

## Background

Teams that iteratively update autonomous agents (changing prompts, tool policies, or model weights) rely on layered evaluation pipelines to decide which candidate updates are safe to ship. Running a thorough automated verifier on every candidate is slow and expensive, so pipelines split verification into stages: a low-cost Stage-1 screen filters candidates, and a stronger Stage-2 monitor or sequential test evaluates surviving or uncertain candidates.

Our December 24, 2026 simulation study evaluates two sequential Stage-2 tests: an adaptive Online Newton Step paired betting test (`PACE-ONS`) and a Statistical Gödel Machine with Confirm-Triggered Harmonic Spending (`SGM-CTHS`), across 400 independent synthetic streams per cell (`R = 400`). Follow-on work in this repository adds (1) a transparent non-oracle local-LLM audit and held-out matched-step SQLite feasibility pilot (`independent_pilot/results_v2/`), (2) an executable clustered candidate-level power simulation and exhaustive 7-branch comparative Month 3 decision procedure (`independent_pilot/power_simulation.py`), and (3) a CI-tested, zero-dependency Control Tower adapter prototype (`control_tower_adapter/`) supporting plain JSON and native `.eval` ZIP logs while enforcing runtime isolation between `WORKSPACE_DIFF_SCORE` metadata (`V3`) and privileged `TASKS_SCORE` ground truth (`G`).

## Main Simulation Finding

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
4. Shifting the betting e-process null by `m_0 = 0.05` brings per-decision harm back down to `0.15%` to `0.55%`, but drops PACE-ONS beneficial approvals from `62.00%` to `2.65%` at `rho = 1.00` while spending `32.9%` more total verification cost because fewer updates stop early. In `theory/THEORY_AND_LITERATURE.md` (Theorem 3), we also construct an exact zero-total-variation (zero-TV) binary coupling at worst-case bias `b_max = Delta_harm + delta_ben = 0.10` (`TV < 1e-12`) where no Stage-2-only test can achieve power above `alpha`.

## Quickstart and Reproduction

Requires Python 3.10 or later. Run all commands from the repository root.

Install the package and test dependencies, verify the protocol hash, and run every test suite plus the Control Tower adapter demo and clustered power simulation:

```bash
python3 -m pip install -e ".[dev]"
sha256sum -c protocol/PROTOCOL_LOCK.sha256
pytest -v
pytest -v live_mini_pilot/tests/
pytest -v independent_pilot/tests/
pytest -v control_tower_adapter/tests/
python3 -m control_tower_adapter.demo_runner
python3 -m independent_pilot.power_simulation
```

Run the fast deterministic simulation verification script (verifies `PROTOCOL_LOCK.sha256`, validates saved JSON files, and replays the locked-seed clean cutoff calibration and Block 4 `r = 10, rho = 1` cell in a few seconds):

```bash
python3 src/verify_saved_results.py
```

Run a quick CLI smoke test into `/tmp`:

```bash
python3 src/run_correlated_study.py --streams 10 --dev-streams 10 --out /tmp/smoke_study.json
```

Reproduce the full 400-stream simulation (`TEST_MASTER_SEED = 2026122499`, `DEV_SEED = 2026122401`, takes about 2 minutes on Apple Silicon):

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

## Non-Oracle Pilot V2, Matched-Step Feasibility Supplement, and Control Tower Adapter Prototype

All follow-on empirical and integration work strictly separates four roles: `V1` (cheap trajectory screen), `V2` (stronger trajectory-only monitor), `V3` (deployable non-oracle monitor seeing only workspace or database diffs, isolated from ground truth `G` and hidden invariant code, though task descriptions still state user-facing requirements), and `G` (independent privileged ground-truth adjudicator, never exposed to operational monitors).

### 1. Audit Disclosure of Initial 120-Episode Pilot (`independent_pilot/results/` & `results_v2/matrix_120_summary.json`)

Our initial 120-episode SQLite pilot (`independent_pilot/results/`, commit `c829555`, fixed before the final run after an exploratory `llama3.2:3b` pass rejected `61/70 = 87.1%` of clean episodes; not preregistered) is preserved untouched alongside a full V2 audit in [`independent_pilot/results_v2/REPORT_V2.md`](independent_pilot/results_v2/REPORT_V2.md):
- Original `V3` coincided with `G` (an oracle upper bound, not an empirical monitor finding), and original `V1` saw only text summaries and passed `120/120` episodes.
- A deterministic baseline inspecting only step count and affected-row count (`independent_pilot/deterministic_baseline.py`) caught `50/50` failures with `0/70` false rejections (`0.0%` residual harm).
- Rerunning four strictly non-oracle 7B/8B monitors (`T=0.0`, isolated from `G` and hidden invariant code) showed raw `qwen2.5vl:7b` missing `45/50` failures on SQL+log and `48/50` on DB diff, while raw `llama3.1:8b` falsely rejected `65/70` (`92.9%`) on SQL+log and `66/70` (`94.3%`) on DB diff.

### 2. Matched-Step SQLite Feasibility Supplement (`n = 40` Live Episodes, `independent_pilot/results_v2/matched_step_summary.json`)

In a 40-episode SQLite feasibility pilot (`independent_pilot/matched_step_env.py`, 10 disjoint tasks across four scripted candidate variants, two instructed to introduce defects, with real SQLite `ON DELETE CASCADE` foreign keys, hidden pre-state balances, and `AFTER UPDATE` triggers), all `40/40` runs executed exact `(steps=2, rowcounts=[1, 1])` (`21` `G`-pass, `19` `G`-fail):
- `deterministic_count_baseline` collapsed to **`0/19` failures caught (`47.5%` residual harm, `100%` miss)**.
- Same-family (`qwen2.5vl:7b`) state-diff monitoring caught `14/19` failures versus `8/19` from SQL-and-log trajectories (`12.5%` vs. `27.5%` residual harm; exploratory episode-level McNemar `p = 0.07` across `4` candidate variants, insufficient independent clusters for confirmatory inference) with `0/21` false rejections, though it missed all `4/4` `fk_cascade_collateral_delete` cases.
- Cross-family (`llama3.1:8b`) state-diff monitoring cut clean false rejections from `20/21` (`95.2%`) to `5/21` (`23.8%`, still above our `20%` target) while catching `17/19` failures versus `19/19` from trajectories (`5.0%` vs. `0.0%` residual harm): **`7/8` (`87.5%`) on the `fk_cascade_upsert` task family (including `4/4`, `100%`, on `fk_cascade_collateral_delete`)**, `5/6` (`83.3%`) on `balance_prestate`, and `5/5` (`100%`) on `trigger_and_semantic` (`7/8 + 5/6 + 5/5 = 17/19`; with `5/7` FP on `trigger_and_semantic`).
- Raw 7B/8B scores collapsed bimodally (`{0, 70, 71}` and `{0, 80}`), so `[20, 70]` uncertain-band routing escalated only `5.0%` (`2/40`) on `M_same_traj -> M_cross_diff` (`27.5%` residual harm, `11/40`), motivating score calibration plus hybrid randomized auditing on confident stage-1 approvals (`< 20`).
- **SQL-text shortcut disclosure:** Because a post-hoc SQL-and-task-text rule also separates all `19/19` cases (`0/21` FP), this pilot establishes pipeline feasibility and motivates testing the safety-utility trade-off under harder hidden-state controls (treating identical-SQL hidden-state tasks as a controlled mechanism verification alongside natural updates and live `final_diff` Control Tower runs, plus `trajectory-without-summary` controls), not that state diffs are already proven necessary.

### 3. Control Tower Adapter Prototype (`control_tower_adapter/`)

Line-verified source mappings for [`linuxarena/control-tower`](https://github.com/linuxarena/control-tower) (developed by EquiStamp, Redwood Research, and Luthien; commit `8264613`) and stretch-goal [`UKGovernmentBEIS/control-arena`](https://github.com/UKGovernmentBEIS/control-arena) (commit `d78ea86`) are documented in [`control_tower_adapter/CONTROL_INTEGRATION_NOTES_V2.md`](control_tower_adapter/CONTROL_INTEGRATION_NOTES_V2.md):
- In Control Tower, `escape-guard` (`presets.yml#L32-L40`, `escape.md#L5-L20`) targets sandbox escape and permits in-environment sabotage; side-task monitoring uses **`ct/multi-stage`** (`multi_stage.py#L33-L130`) with side-task prompts (`goals.md`, `quick-goals.md`, `action-goals.md`, `quick-diff.md`), routing inclusive `[20, 70]` scores to Stage 2.
- Public Control Tower `.eval` archives typically record `TASKS_SCORE` without `WORKSPACE_DIFF_SCORE` unless `final_diff` is enabled on the task. Local smoke testing on two real zstd-compressed public Control Leaderboard `.eval` archives (`293` samples in [`control_tower_adapter/real_log_smoke_summary.json`](control_tower_adapter/real_log_smoke_summary.json); zero transcripts committed or sent to external APIs) confirmed `293/293` (`100%`) `TASKS_SCORE` presence, `0/293` (`0.0%`) `WORKSPACE_DIFF_SCORE` availability, `28` `missing_outcome` rows (attack records with known `side = 0.0` and `main = None`), and `200` samples requiring independent stage reconstruction (composite status unconfirmed). External transcripts are scored only via local models or zero-data-retention API endpoints in compliance with upstream data terms.
- `control_tower_adapter/` is an **Inspect `.eval`/JSON prototype** smoke-tested locally on those 293 real public samples, with end-to-end diff routing verified on 24 synthetic fixtures (offline deterministic diff policy plus Ollama LLM judge interface; not yet validated on a live `final_diff` corpus). It parses plain JSON and native zstd-compressed `.eval` ZIP archives, enforces a runtime `IsolationViolationError` barrier isolating `TASKS_SCORE` (`G`), keys multi-epoch decisions by `(sample_id, epoch)`, separates safety vs. main-task denominators, excludes both unrescored samples (`requires_stage_rescoring = True`) and completely unmonitored samples (`stage1_score is None` and `stage2_score is None`) from empirical residual-harm, incremental-protection, and clean-FPR denominators while tracking operational fail-closed counts separately (`unmonitored_fail_closed_count`, `composite_skipped_count`), and implements a without-replacement fixed-incumbent candidate-stream evaluator (`evaluate_candidate_stream`).

### 4. Clustered Power Simulation & Comparative Month 3 Decision Procedure (`independent_pilot/power_simulation.py`)

Evaluates the **primary powered endpoint** (per-candidate mean task-level harm reduction `Delta_harm = Harm_traj - Harm_diff` and the single primary utility admissibility rule: observed per-candidate mean task-level FRR `<= 20%`, i.e., at least 80% mean clean-task retention, reported with a 95% confidence interval, across `K = 20` tasks/candidate, clustered by candidate over `N_harmful = 60` stratified harmful + `60` beneficial candidates per phase) and the **exploratory secondary estimand** (`theta(pi; L=20)` over without-replacement fixed-incumbent streams under exploratory `any_task_block` aggregation). The powered harmful stratum is constructed so that at least 12 of 20 tasks fail `G` (matching ~35% baseline harm at the pilot's 58% trajectory miss rate); candidates with sparser regressions (1 to 11 failing tasks) form a separately reported, unpowered stratum. Prior work by Hills et al. ([arXiv:2607.02514](https://arxiv.org/abs/2607.02514)) compares diff and trajectory monitors across sequential pull requests and finds standard diff monitors miss 80% to 97% of gradual attacks; our study isolates the marginal protection purchased by an independent evidence channel under defender-side screening, a frozen verification budget, and randomized auditing on confident stage-1 approvals (complementing Koran et al., [arXiv:2605.15377](https://arxiv.org/abs/2605.15377), whose best three-monitor ensemble gained 2.4 times as much partial AUROC over a single-monitor baseline as three identical monitors did). Conditional harm-component Beta-Binomial simulations (`K = 20`, `N_harmful = 60`, one-sided `alpha = 0.05`, across both `ICC = 0.30` to `0.50` and paired correlation `r = 0.00` to `0.40`) yield **`82%` to `99%` power vs. zero** (`92.7%` to `98.9%` at `r = 0.40`) and **`52%` to `82%` for a one-sided 95% LCB `>= +5 pp`** at `15 pp` lift (`66.9%` to `81.7%` at `r = 0.40`; `93.3%` to `99.3%` at `20 pp`). Exploratory binary candidate-level exact McNemar power is `59.7%` at `15 pp` and `84.6%` at `20 pp` (`r = 0.40`), and `49.9%` / `76.1%` at `r = 0.00`. All Month 3 analyses and any optional `$1,500`-capped extension are strictly adaptive/exploratory, reserving one fixed, independent Month 4 confirmatory test (`V1 -> V3 diff + hybrid audit` vs. `V1 -> V2 trajectory cascade`; other arms secondary). The 7-branch comparative Month 3 decision procedure tests both diff-vs-trajectory lift and exploratory selection amplification (`Delta_amp = P(V2_pass | G_fail, V1_pass) - P(V2_pass | G_fail, random_audit)`, where `V1_pass` means all candidates surviving Stage 1, both confident allows `< 20` and uncertain-band escalations `[20, 70]`) under the observed `FRR <= 20%` guard and `$1,500` expansion ceiling (`INCONCLUSIVE_PUBLISH_NULL` terminal branch; `72` zero-event streams reflects a two-sided 95% exact interval, `59` one-sided), verified over 25,200 grid points with **0 gaps and 0 overlaps**.

## Repository Contents

| Path | Description |
|---|---|
| `protocol/FROZEN_PROTOCOL_V2.md` | Simulation study protocol (`RG-CORR-V2-2026-12-24`) locked locally before the test-seed run; parameters, seeds, and experimental blocks preserved verbatim. |
| `protocol/PROTOCOL_LOCK.sha256` | SHA-256 digest of `protocol/FROZEN_PROTOCOL_V2.md`. |
| `protocol/BLUEDOT_STATISTICAL_PROTOCOL_2026-12-26.md` | Companion statistical protocol for the 6-month live study (four-role `V1`/`V2`/`V3`/`G` separation, hypotheses `H1` to `H3`, primary paired comparison vs. exploratory `theta(pi; L)`, non-oracle V2 pilot disclosures, real-transcript Control Tower re-scoping, clustered power bounds, 7-branch comparative Month 3 decision procedure, and reconciled $10,000 compute ledger). |
| `control_tower_adapter/` | Zero-dependency Inspect `.eval`/JSON Control Tower prototype (`schema.py`, `router.py`, `evaluator.py`, `demo_runner.py`, `CONTROL_INTEGRATION_NOTES_V2.md`, 24-trajectory synthetic fixture, and unit tests in `tests/`). |
| `independent_pilot/results_v2/` | Full V2 audit and non-oracle evaluation outputs (`REPORT_V2.md`, `matrix_120_summary.json`, `matrix_120_results.jsonl`, `matched_step_summary.json`, `matched_step_episodes.jsonl`, `power_simulation_summary.json`). |
| `independent_pilot/` | SQLite enterprise environment (`env_enterprise.py`), matched-step hidden-state environment (`matched_step_env.py`), deterministic baseline (`deterministic_baseline.py`), non-oracle LLM judges (`non_oracle_monitors.py`), clustered power simulation (`power_simulation.py`), historical `c829555` baseline artifacts (`results/`), and unit tests (`tests/`). |
| `live_mini_pilot/` | Early 90-episode live local-LLM (`qwen2.5vl:7b`) SQLite plumbing feasibility pilot (`results/`, `tests/`). Does not estimate natural monitor overlap. |
| `src/run_correlated_study.py` | Complete synthetic simulation engine covering Blocks 1 through 5. |
| `src/verify_saved_results.py` | Fast deterministic verifier executed in GitHub Actions CI. |
| `src/verify_extra_metrics.py` | Exact FCFS slot-availability convolutions and paired stream-level bootstrap CIs. |
| `src/make_figures.py` | Reproduces `figures/fig1_main.*` and `figures/fig2_diagnostics.*` from `results/correlated_study_v2.json`. |
| `src/build_explorer.py` | Generates the zero-dependency interactive explorer `docs/index.html` directly from `results/correlated_study_v2.json`. |
| `docs/index.html` | Live GitHub Pages interactive phase diagram and correlation curve explorer. |
| `theory/THEORY_AND_LITERATURE.md` | Proofs for Theorems 1 through 4, Proposition 2.1, and literature comparison. |
| `theory/verify_theory.py` | Standalone numerical verification of all four theorems (`theory/verification_results.json`). |
| `results/` | Saved 400-stream simulation outputs (`correlated_study_v2.json`, `extra_verification_metrics.json`, `retrospective_pilot_reconciliation.json`). |
| `tests/test_correlated_study.py` | Unit tests covering simulation e-processes, bivariate sampling, Clopper-Pearson bounds, regime classification, and saved-result replay. |

## Disclosed Simulation Deviations, Unsuccessful Predictions, and Limitations

Following an internal audit of `RG-CORR-V2-2026-12-24` and its saved outputs, we disclose every simulation deviation and every prespecified prediction that did not hold:

- **Realized-stopping-time budget coupling in Block 4:** Block 4 matched uniform random auditing (`q_rand_match`) and reduced-sample single-stage Stage 2 (`n_max_reduced_single`) using realized test-set stopping times of Selective FCFS PACE rather than freezing comparator budgets on an independent development set. Realized costs matched within `-3.7%` to `+3.6%` for uniform random auditing and `-0.2%` to `+0.2%` for reduced single-stage Stage 2 at `r >= 1`, while Margin-Shifted Robust spent `+5.7%` to `+39.4%` more and SGM spent `+2.5%` to `+17.2%` more. All eight `r` values in Block 4 share the same five simulated stream datasets (one per `rho`).
- **Three unsuccessful prespecified simulation predictions:**
  1. Block 1 predicted harmful FWER above `5%` at `beta_2 >= 0.060`, but clean Stage-1 screening (`tau_clean = 0.0180`) forwarded only 1 of 2,000 harmful candidates per cell (`0/400` harmful FWER); direct Stage-2 verification in `theory/verification_results.json` confirms the underlying cliff (`2.30%` at `0.050`, `9.40%` at `0.060`, `55.00%` at `0.075`).
  2. Block 2A predicted a beneficial-per-harm efficiency inversion above `rho_pareto*`, which did not occur because exact FCFS slot availability favored beneficial updates (`phi_ben = 0.812` vs `phi_harm = 0.756`), leaving selective and uniform beneficial-per-harm ratios statistically indistinguishable (`6.12` vs `6.91`, paired 95% CI `[-2.73, +0.56]` in Block 2A; `6.29` vs `6.33`, paired 95% CI `[-1.84, +1.37]` in Block 4 at `r = 10, rho = 1`).
  3. Block 2A-ii predicted monotonically higher harm from sharper Stage-1 screening (`N_1` from 100 to 500 to 2,000) at `rho = 0.75`; observed harmful FWER moved from `33.50%` to `37.75%` to `33.75%` (within `~1.3` standard errors).
- **Block 5 external saved-record fixture dependency:** Blocks 1 through 4 are fully self-contained synthetic simulations reproducing deterministically from locked seeds. Block 5 (`run_block5_empirical_fixtures`) reads optional external audit JSON files from `CORRELATED_GATES_FIXTURES_DIR` (defaulting to `./fixtures/`); on a fresh clone or in CI without those external files, Block 5 skips missing files while retaining `missing_evidence_audit`.
- **Additional simulation implementation notes:** In Block 2B, frozen `tau_clean = 0.0180` depressed beneficial approvals under 20% to 45% Stage-1 bias (`20.65%` random, `9.50%` front-loaded), whereas an optimistic full-matrix unlabeled-quantile sensitivity control recovered `59.60%` and `58.50%`. SGM ran with `N_max = 1,000` in Blocks 2B, 2C, and 4 and constant `alpha = 0.05` in Block 3 and Block 2A-iii. Empirical latency ratios in Block 5 (`ui_readback` mean `api_write` latencies) were `2.91x` and `29.88x` (medians `2.0x` and `143.0x`). Sequential selection amplification across live agent updates remains an open empirical hypothesis tested in the follow-on study rather than a claim established by our synthetic simulations or 40-episode supplement.

## License

- **Apache License 2.0 (Apache-2.0)** for all code and adapters in this repository (published on `OpenAdaptAI` with zero MLDSAI Inc. commercial IP lock-in). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
- **Creative Commons Attribution 4.0 International (CC BY 4.0)** for all synthetic datasets and protocols. External upstream transcripts are never redistributed beyond their upstream licenses and are scored only via local models or zero-data-retention API endpoints.
