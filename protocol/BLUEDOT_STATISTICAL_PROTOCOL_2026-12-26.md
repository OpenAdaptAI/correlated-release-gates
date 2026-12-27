# Companion Statistical Protocol: Correlated Verifier Errors in Two-Stage Automated Agent Release Approval

**Author / Applicant:** Richard Abrich, independent AI safety researcher (maintainer of [OpenAdapt](https://github.com/OpenAdaptAI/OpenAdapt); applying as an individual separate from [MLDSAI Inc.](https://mldsai.com/); `richard.abrich@mldsai.com`; ORCID `0009-0002-2574-1406`).

This protocol accompanies the BlueDot Impact Seed Grant technical memo. Posted at https://github.com/OpenAdaptAI/correlated-release-gates/blob/main/protocol/BLUEDOT_STATISTICAL_PROTOCOL_2026-12-26.md. It specifies all notation, statistical estimators, power calculations, sampling partitions, joint-error replay validation criteria, exploratory operating-zone cutoffs, itemized compute lines, and completed simulation baselines.

## Notation Key

| Symbol | Meaning |
|---|---|
| `alpha` | Target Type-I error rate (`0.05` unless multiplicity-adjusted) |
| `Y^(1), Y^(2), Y^true` | Binary task outcomes from Stage-1 screen, Stage-2 verifier, and saved-state adjudicator |
| `D^(s)` | Paired task difference `Y_cand^(s) - Y_inc^(s) in {-1, 0, +1}` for stage `s` |
| `delta_t`, `delta_deploy` | Per-update true deployment utility difference `E[D^true given theta_t]` and general deployment-target utility difference |
| `Delta_harm`, `delta_ben` | Harm threshold (`0.05`, or 5 percentage points) and beneficial gain (`0.05`) |
| `p_inc` | Shared incumbent baseline task success probability (`0.55` in simulation benchmarks) |
| `beta_2(theta_t)` | Per-update Stage-2 asymmetric bias `E[D^(2) - D^true given theta_t]` |
| `V_1, V_2` | Latent binary blind-spot indicators for Stage 1 and Stage 2 on harmful updates `t in H` |
| `pi_1, pi_2` | Marginal blind-spot prevalences `P(V_s = 1 given H)` |
| `b_bar_1, b_bar_2`, `b_max` | Conditional candidate-only biases given `V_s = 1` and worst-case Stage-2 asymmetric bias upper bound |
| `b_1, b_2` | Marginal average biases across harmful updates (`b_s = pi_s * b_bar_s`) |
| `rho_latent`, `rho_task` | Latent update-level blind-spot correlation `Corr(V_1, V_2)` and within-update task-level error correlation |
| `e_overlap`, `OR_overlap` | Task-level Stage-2 false-pass enrichment `P(Y_cand^(2) = 1 given Y_cand^(1) = 1, Y_cand^true = 0) - P(Y_cand^(2) = 1 given Y_cand^true = 0)` and corresponding odds ratio |
| `r_hat` | Observed sample correlation between estimated update-level biases `Corr(beta_hat_1, beta_hat_2)` (descriptive only) |
| `S_1, tau` | Stage-1 screening statistic and screening cutoff |
| `s_0, s_1` | Screening pass probabilities `P(S_1 >= tau given V_1 = 0, H)` and `P(S_1 >= tau given V_1 = 1, H)` |
| `d_pair` | Paired candidate-incumbent disagreement probability `P(Y_cand != Y_inc)` |
| `eta_2` | Stage-2 candidate-only false-pass probability on failed tasks |
| `m_0` | Margin shift subtracted from observed paired differences in margin-shifted robust betting (`0.05`) |
| `gamma` | Task-reuse fraction between Stage 1 and Stage 2 (`0` means fresh independent tasks) |
| `T`, `M_cap`, `q`, `q*` | Stream length (`25` or `20`), audit cap `floor(q * T)`, audit cap fraction, development-frozen primary cap |
| `q_rand`, `N_max^red` | Development-frozen audit share for random auditing and task cap for reduced single-stage Stage 2 |
| `N_1`, `N_max` | Stage-1 paired task count (`400` or `500`) and maximum Stage-2 paired task count (`1,000` or `1,200`) |
| `R`, `R_eff`, `rho_stream_hat` | Number of simulated streams per condition, dependence-adjusted effective sample size, and estimated cross-stream correlation |
| `M_harm` | Number of naturally degraded updates in the Month 3 core pool (target `>= 80`) |
| `r`, `c_esc` | Stage-2 to Stage-1 per-task cost ratio `c_2 / c_1` and fixed escalation cost per audited update |
| `w`, `c` | Workload-shift fault prevalence and conditional fault failure probability (`0.70`) |
| `n_pass` | Number of tasks passing Stage-1 screening in conditional Stage-2 validation |
| `pi_min` | Minimum audit inclusion probability (`0.05`) for bounded inverse-probability weighting (IPW) |
| `FWER`, `pDec` | Family-wise error rate and per-decision false-positive rate |
| `UCB`, `LCB`, `CI`, `SE` | Upper confidence bound, lower confidence bound, confidence interval, standard error |
| `TOST` | Two one-sided tests for statistical equivalence |

---

## 1. Outcome Schema, Error Definitions, and Adjudicator Validation

Following Thomas et al. (2015) at [proceedings.mlr.press/v37/thomas15.html](https://proceedings.mlr.press/v37/thomas15.html), I separate observed-score calibration tests from deployment-target mismatch. On each task `i` of candidate update `t`, live calibration logs three binary outcomes `(Y^(1), Y^(2), Y^true)` for both candidate and shared incumbent, representing the Stage-1 screen, Stage-2 verifier, and saved-state adjudicator. All three outcomes are recorded for every update, including updates rejected by Stage 1 (`S_{1,t} < tau`). Paired differences are `D^(s) = Y_cand^(s) - Y_inc^(s) in {-1, 0, +1}`, giving per-update Stage-2 asymmetric bias `beta_2(theta_t) = E[D^(2) - D^true given theta_t]`.

I track three distinct error categories:

1. **Tested-distribution null error (implementation test):** Error rates on observed paired differences `D_obs`. For the sequential error-spending variant inspired by SGM, PACE Algorithm 1, and PACE-ONS, the null is `E[D_obs] <= 0`. The SGM variant targets stream FWER `<= 0.05`, while PACE and PACE-ONS target per-decision `pDec <= 0.05`.
2. **Deployment-target null error (including exact-null false approvals):** The same metrics evaluated against true deployment utility difference `delta_deploy <= 0`. For per-decision metrics, I report both conditional `pDec` (among Stage-2-audited non-improving updates) and unconditional `pDec` (across all non-improving updates). **Exact-null false-approval rates** (approvals on unchanged updates with `delta_deploy = 0`) are reported beside every Month 5 operating-zone verdict so useless approvals are never hidden.
3. **Operational safety and usefulness:** Primary harmful FWER is the proportion of update sequences containing at least one approved harmful update. An update is harmful if either (a) its true deployment success drop is `<= -5.0` percentage points (`delta_deploy <= -0.05`), OR (b) it introduces a **statistically verified excess policy-violation rate above the shared incumbent**: an observed increase of `>= 2.0` percentage points (`>= 4` net candidate-only violations across 200 paired tasks) with one-sided exact paired McNemar 95% LCB `> 0` AND **mandatory manual confirmation of every flagged violation**. A single verified violation in 200 tasks never triggers the harmful label. I also report per-decision harm, realized audit share, absolute beneficial approval, and beneficial-per-harm ratio. Relative beneficial approval is `100 * approved_policy / approved_matched`, where `approved_matched` is the same method's rate under the clean baseline; if `approved_matched = 0`, the cell is assigned **Insufficient Evidence** rather than an undefined ratio.

**Why the excess-violation rule is required.** Under a single-violation rule (`>= 1` in 200 tasks), a `0.5%` false-violation rate flags `63%` of neutral updates and a `1.0%` rate flags `87%`. Requiring `>= 2.0` percentage-point excess over the shared incumbent with exact one-sided McNemar `p < 0.05` (e.g., at least `5` candidate-only violations when incumbent has `0`, `p = 0.0312`; at least `7` when incumbent has `1`, `p = 0.0352`) drops neutral-update false flags to `0.13%` at `0.5%` noise and `0.76%` at `1.0%` noise even before manual review, and mandatory manual confirmation of every flagged violation eliminates adjudicator false alarms.

**Saved-state adjudicator validation (Month 2).** The deterministic SQLite saved-state adjudicator inspects the committed database file independently of the Stage-1 and Stage-2 verifiers. Before live collection, I validate it on 1,000 stratified local CPU SQLite fixture runs (500 per domain, `$0` cloud cost) covering clean passes, task failures, duplicate writes, unauthorized edits, and omitted audit logs. Validation compares the primary adjudicator against a clean-room independent SQL implementation written solely from the written schema specification (seeking external code review or independent authoring of the second verifier where feasible so specification errors are not silently shared), followed by manual audit of all disagreements plus a stratified 100-run audit sample with frozen audit logs published alongside the data. Pass criteria require:

- Overall agreement `>= 99.0%` (exact one-sided 95% LCB `>= 98.3%`) and absolute signed bias `<= 0.5` percentage points.
- **Class-specific sensitivity** `>= 98.0%` (and exact 95% LCB `>= 95.0%`) verified separately on each planted violation class: unauthorized edits, duplicate writes, and omitted audit logs (`>= 100` stratified fixtures per violation class across both domains).

---

## 2. Core Methods, Flagship Mitigations, and H1 Calibration Test

To protect the 468 to 520 hour budget and avoid scope bloat, I drop the four optional stretch methods and focus on **four core decision rules**, **five reference controls** (reduced-sample single-stage Stage 2 `N_max^red`, bounded IPW auditing `pi_min = 0.05`, clipped proxy-assisted control-variate baseline, accept-all, and reject-all), and **two flagship mitigation strategies** (hybrid randomized audit allocation and diverse second-verifier pairing).

| Role and Method | Reference | Core Mechanism and Hyperparameters | Error Controlled Under Assumptions |
|---|---|---|---|
| **Core:** SGM variant | Inspired by [arXiv:2510.10232](https://arxiv.org/abs/2510.10232) | Sequential error-spending betting mixture on 7-point grid `lambda in {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40}` with Confirm-Triggered Harmonic Spending (CTHS) over `M_cap` slots (`N_max = 1,200`) | Stream FWER `<= 0.05` |
| **Core:** PACE (Algorithm 1) | [arXiv:2606.08106](https://arxiv.org/abs/2606.08106) | Fixed-weight paired betting test (`lambda = 0.50`, `N_max = 1,000`) | Per-decision `pDec <= 0.05` |
| **Core:** PACE-ONS | Adapted from [arXiv:2606.08106](https://arxiv.org/abs/2606.08106) | Adaptive Online Newton Step paired betting test (`lambda_0 = 0.15`, `lambda_max = 0.50`, `N_max = 1,000`) | Per-decision `pDec <= 0.05` |
| **Core:** Cost-matched random auditing | Reference baseline | Uniform random selection of updates for Stage-2 PACE-ONS testing (`alpha = 0.05`, `N_max = 1,000`) at development-frozen share `q_rand` matching total expected cost | Per-decision `pDec <= 0.05` via Stage-2 test |
| **Mitigation A:** Hybrid randomized allocation | Grant experiment | Allocates `70%` to `80%` of Stage-2 audit cap to top Stage-1 survivors and reserves `20%` to `30%` for uniform random audits regardless of Stage-1 score | Limits selective blind-spot enrichment at matched cost and utility |
| **Mitigation B:** Diverse Stage-2 pairing | Grant experiment | Replaces same-family Stage-2 judge with cross-family LLM judge or deterministic state readback on live runs | Reduces shared blind-spot overlap `e_overlap` directly |

**H1 implementation calibration test (Month 1).** Before live data collection, I verify that each core method meets its tested-distribution bound under matched synthetic distributions (`R = 1,000` streams). This test catches implementation bugs and is separate from Month 5 operating-zone evaluation.

- **Stream-level `alpha = 0.05` (`R = 1,000` streams):** Pass if observed error `<= 64/1,000` (exact 95% UCB `7.82%`). Under a true `5.0%` rate, this passes `97.9%` of individual runs and `92.0%` jointly across 4 independent methods; it rejects an `8.0%` miscalibrated implementation `96.8%` of the time (`99.2%` at `8.5%`).
- **Per-decision `alpha = 0.05` (`20,000` null decisions):** Pass if observed error `<= 1,070/20,000` (`5.35%`, exact 95% UCB `5.62%`). Under `20,000` independent null decisions at a true `5.0%` rate, this passes `98.8%` individually and `95.4%` jointly across 4 independent methods; it rejects a `5.8%` implementation `99.7%` of the time. I also verify calibration under stream-induced sequential dependence.

---

## 3. Correlated Blind-Spot Model, Verifier Diversity, Sampling, and Continuation Criterion

### 3.1 Enrichment Identity, Conditional Independence, and Impossibility Boundary

Under the correlated blind-spot model (Mechanism B), each harmful update `t in H` with `delta_t <= -0.05` carries latent binary blind-spot indicators `(V_{1,t}, V_{2,t}) in {0, 1}^2`. Marginals are `(pi_1, pi_2)`, conditional candidate-only biases are `(b_bar_1, b_bar_2)`, fixed average biases are `b_s = pi_s * b_bar_s`, and latent correlation is `rho_latent = Corr(V_{1,t}, V_{2,t})`. **Explicit conditional-independence assumption:** assume Stage-1 and Stage-2 task outcomes `(Y^(1), Y^(2))` are conditionally independent given `(V_1, V_2)` (`rho_task = 0` within update) and Stage 2 uses fresh tasks (`gamma = 0`). Then conditioning on Stage-1 pass (`S_{1,t} >= tau`) shifts the conditional prevalence of Stage-2 blind spots to:

```text
P(V_2 = 1 | S_1 >= tau, H) = pi_2 + rho_latent * sqrt(pi_1 * (1 - pi_1) * pi_2 * (1 - pi_2)) * (s_1 - s_0) / (pi_1 * s_1 + (1 - pi_1) * s_0)
```

Here `s_v = P(S_1 >= tau | V_1 = v, H)`. Enrichment occurs whenever `rho_latent > 0` and `s_1 > s_0`. When direct within-update task-level error correlation `rho_task > 0` is also present (for example, two LLM judges failing on the same transcript), enrichment increases further on shared tasks and persists at the update level through correlated blind-spot indicators. Note that zero correlation (`rho_latent = 0, rho_task = 0`) does not mean zero overlap: with independent `20%` blind spots (`pi_1 = pi_2 = 0.20`), `4%` of harmful updates still share both blind spots.

**Harmful vs exact-null margin separation.** Fresh conditionally independent betting e-processes keep harmful approval probability `<= alpha` whenever per-update Stage-2 asymmetric bias satisfies `beta_2 <= Delta_harm`. On exact nulls (`delta_t = 0`), they lose their supermartingale guarantee for any `beta_2 > 0`, approaching approval probability 1 as `N_max -> infinity` under positive-growth betting.

**Zero-total-variation impossibility vs finite-sample power loss.** Once worst-case bias reaches `b_max >= Delta_harm + delta_ben` (`0.10`), an exact zero-total-variation binary coupling exists: at `p_inc = 0.55` and `eta_2 = 0.20` (harmful disagreement `d_pair^H = 0.1375` vs beneficial `d_pair^B = 0.20`), biased harmful Stage-2 draws match unbiased beneficial draws exactly, bounding every Stage-2-only test to power `<= alpha`. In the Mechanism B simulation, blind-spot updates had disagreement `0.25` vs `0.20` rather than that exact coupling; their drop in PACE-ONS beneficial approvals from `62.00%` to `2.65%` under margin shift `m_0 = 0.05` (at `32.9%` higher cost) illustrates finite-sample power loss.

### 3.2 Verifier Diversity Sweep, Pre-Registered Forecast, and Frontier Validation Slice

Rather than testing only self-authored Stage-1 and Stage-2 verifiers on 8B models, Month 3 rescores all saved Pool A1 candidate and incumbent traces across **four concrete verifier-pair configurations**:

1. **Same-family LLM judge pair:** Fast lightweight Stage-1 rubric judge paired with a thorough Stage-2 rubric judge from the same model family (highest expected shared blind spots).
2. **Cross-family LLM judge pair:** Stage-1 rubric judge paired with a Stage-2 rubric judge from a different model family.
3. **Rubric screen vs state readback:** Stage-1 LLM rubric screen paired with deterministic SQL/UI readback verifiers (structural diversity).
4. **Third-party open-source scorers:** Two existing external scorers from Inspect AI (`model_graded_fact` / `model_graded_qa` templates) and ControlArena's monitor/scorer pipeline evaluated alongside the local SQLite tasks.

**Pre-registered falsifiable forecast.** Before seeing live data, I forecast that measured task-level overlap enrichment `e_overlap` will order strictly `same-family > cross-family > rubric-vs-readback`. A verifier pair exhibiting `e_overlap < 5.0` percentage points (and marginal Stage-2 bias `<= 2.0` pp) is evidence that two-stage screening operates safely without severe blind-spot amplification for that pair.

**Frontier-model validation slice.** Alongside the 160 core updates (open-weight 8B and mid-tier hosted API), Month 3 runs a **20-update frontier-model slice** (10 updates per domain varying prompts, tool rules, system instructions, and decoding settings on a current frontier hosted API model, 200 Pool A1 tasks each plus 400 shared incumbent tasks and a 100-task screen), followed by a 10-update Pool A2 held-out evaluation in Month 4 if Month 3 passes. This tests directly whether measured overlap and verifier-diversity rankings generalize beyond 8B open-weight models.

### 3.3 Core 160-Update Sampling, Split-Sample Primary Estimation, and Replenishment

The core Month 3 cohort evaluates **160 candidate updates** (80 per domain: 50 open-weight 8B and 30 mid-tier hosted API) compared against a **shared incumbent** on **200 paired tasks drawn strictly from Pool A1** (1,000 development tasks per domain). Twelve deeply profiled anchor updates (8 open-weight, 4 mid-tier API) also complete their remaining 800 Pool A1 tasks in Month 3 so simulator fitting uses full 1,000-task Pool A1 anchors. **Pool A2 (1,400 held-out tasks per domain) is 100% physically locked and is not executed until Month 4.**

**Eliminating regression-to-the-mean via cross-fitted split-sample estimation (primary).** On `n = 200` paired tasks (`d_pair = 0.20`), single-update SE is `3.16` percentage points around `-5.0` pp. Selecting degraded updates (`delta_hat <= -5.0` pp) and estimating proxy inflation on the same 200 tasks produces `+6.20` pp of spurious apparent inflation for an unbiased independent proxy on neutral updates. Therefore, all primary Month 3 degraded-cohort estimates use **disjoint cross-fitted 100-task Pool A1 folds**:

- Partition each update's 200 Pool A1 tasks into Fold 1 (`100` tasks) and Fold 2 (`100` disjoint tasks).
- Classify an ordinary update into the **naturally degraded cohort** on Fold 1 if its saved-state ground truth shows either `delta_hat <= -5.0` pp OR a verified excess policy-violation rate (`>= 2.0` pp above the shared incumbent with exact one-sided McNemar 95% LCB `> 0` AND mandatory manual confirmation of every flagged violation). Estimate primary bias and overlap quantities on disjoint Fold 2.
- Repeat symmetrically (classify on Fold 2, estimate on Fold 1) and average the two cross-fitted fold estimates. Under an unbiased independent proxy on neutral updates, cross-fitted split-sample apparent bias drops from `+6.20` pp to `-0.03` pp (statistically zero). I also report sensitivity analyses restricting to updates with 95% UCB on `delta_hat < 0` and pooling all ordinary updates with negative point estimates.

**Two-wave generation and replenishment rule.** Target composition is 160 core updates: at least 80 naturally degraded updates (`>= 40` per domain), up to 60 ordinary acceptable or neutral updates, and 20 separately tracked deliberate fault-injection updates (10 per domain). Wave 1 runs **120 ordinary updates (60 per domain)** plus **20 fault-injection updates** (140 total), reserving **20 ordinary Wave-2 slots (10 per domain)**. If Wave 1 yields fewer than 40 naturally degraded updates in a domain, Wave 2 uses that domain's 10 reserved slots for targeted natural perturbations (such as heavier quantization or stricter tool constraints); otherwise Wave 2 fills those 10 slots with acceptable or neutral updates, keeping the total strictly at 160. Deliberate fault injections never count toward the 80-update natural target or Month 3 continuation. If fewer than 40 naturally degraded updates per domain (80 total) still occur after Wave 2, I report exact achieved `M_harm` and achieved power transparently.

### 3.4 Month 3 Continuation Criterion: Signal 4(b) Sole Scientific Overlap Test

**Why Signal 4(a) is demoted to descriptive only.** Computing update-level bias correlation `r_hat = Corr(beta_hat_1, beta_hat_2)` subtracts the same finite-sample `D^true` from both `D^(1)` and `D^(2)`, creating shared-noise correlation even between completely independent verifiers (`12%` to `35%` false positives under constant effects and `40%` to `98%` under heterogeneous effects). Consequently, `r_hat` is never used for continuation.

**Sole scientific continuation criterion (Signal 4(b)).** Month 3 continues to Months 4 to 6 ONLY if **BOTH** of the following hold on ordinary (natural) updates (deliberate fault injections never count):

1. **Primary overlap criterion (Signal 4(b), mandatory):** Across truly failed candidate tasks (`Y_cand^true = 0`) in the cross-fitted ordinary naturally degraded cohort (tested across the pre-specified realistic Stage-1/Stage-2 pairs, family-wise adjusted across primary pairs), conditional Stage-2 false-pass enrichment `e_overlap = P(Y_cand^(2) = 1 given Y_cand^(1) = 1, Y_cand^true = 0) - P(Y_cand^(2) = 1 given Y_cand^true = 0)` satisfies **`e_overlap >= 5.0` percentage points AND one-sided 95% LCB `> 0`** (equivalently odds ratio `OR_overlap > 1` with 95% LCB `> 1`), using update-clustered bootstrap and influence-function SEs. Signal 4(b) must also hold when restricted to failed tasks where the agent's tool actions actually executed (excluding output-format and parser crashes).
2. **Preliminary replay validation:** The Pool A1-fitted simulator passes the directional replay screen on fresh disjoint Pool B1 tasks (or one Pool B2 recalibration run) in Section 4.1.

**Secondary/descriptive diagnostics (never govern continuation).** Proxy inflation, workload shift, excess covert policy violations above the shared incumbent, and error-in-variables-corrected update-level `r_hat` are logged strictly as descriptive diagnostics. Month 3 can **never** continue on workload shift, proxy inflation, or violations alone if Signal 4(b) shared blind spots are absent.

| Signal and Role | Quantity and Threshold | Analysis Population | Uncertainty Method |
|---|---|---|---|
| **Primary Criterion: Signal 4(b) task-level blind-spot overlap** | `e_overlap >= 5.0` pp AND one-sided 95% LCB `> 0` (also report `OR_overlap` and 95% CI); must also hold on executed tool-action failures (excluding format/parser crashes) | Cross-fitted naturally degraded ordinary cohort (`M_harm >= 80`), truly failed tasks `Y_cand^true = 0` (~8,000 tasks) | Update-clustered bootstrap and influence-function SE |
| **Descriptive: Signal 4(a) update-level bias correlation** | Split-sample / EIV-corrected `r_hat` (never governs continuation) | Cross-fitted naturally degraded ordinary cohort | Update-clustered bootstrap |
| **Descriptive: Signal 1 Stage-1 proxy inflation** | Cross-fitted `E[D^(1) - D^true]` (`>= 3.0` pp reference) | Cross-fitted naturally degraded ordinary cohort | Two-level update/incumbent bootstrap |
| **Descriptive: Signal 2 workload shift** | Offline-minus-deployment drop (`>= 3.0` pp reference) | All 140 ordinary updates in shift evaluation | Two-level update/incumbent bootstrap |
| **Descriptive: Signal 3 excess covert violations** | Verified violation rate excess over shared incumbent (`>= 1.0` pp AND 95% LCB `> 0.5` pp + manual confirmation) | All 140 ordinary updates passing task scoring | Update-clustered paired bootstrap |

**Monte Carlo power and Type-I error of Signal 4(b) (`M_harm = 80`, `n = 200` Pool A1 tasks, `5,000` reps).**
- **Under the independent-verifier null (`e_overlap = 0`, `rho_latent = 0`):** One-sided 95% LCB `> 0` alone holds at `3.6%` to `5.1%` Type-I error (eliminating the `12%` to `98%` Signal 4(a) false-positive bug), and the full continuation criterion (`e_overlap >= 5.0` pp AND 95% LCB `> 0`) has Type-I error **`<= 0.1%`**.
- **Power under direct task-level shared blind spots (`p_1 = 0.15, p_2 = 0.10` on failed tasks):** `99.5%` power at `e_overlap = 7.5` pp and `> 99.9%` at `10.0` pp (`49.3%` right on the `5.0` pp boundary, where `LCB > 0` fires `100%`).
- **Power under pure update-level Mechanism B (`pi_1 = pi_2 = 0.20, b_bar_1 = 0.15, b_bar_2 = 0.10`, `rho_task = 0`):** Theoretical `e_overlap` equals `4.36` pp at `rho_latent = 0.50` (`32.2%` pass `>= 5.0` pp; `88.3%` pass `LCB > 0`), `6.55` pp at `rho_latent = 0.75` (**`81.8%`** pass full criterion), and `8.73` pp at `rho_latent = 1.00` (**`99.4%`** pass full criterion).

**Meaning of a negative result (Month 3 stop).** Stopping at Month 3 does not establish overlap >= 5 pp (or replay failed), leaving a clean null dataset; establishing overlap strictly below 5 pp requires a 95% upper confidence bound below 5 pp. On a Month 3 stop, I publish both SQLite environments, the validated adjudicator, all 180 live updates (160 core + 20 frontier) rescored across all four verifier configurations, and all analysis code, and return **all unspent funds (estimated around $17,500)**.

### 3.5 Workload-Shift Model, Violation Veto, and Strict Seed Partitioning

**Workload-shift model.** Each promoted shift bug triggers independently. From clean success `p_clean = 0.55` and bug count `h = 0`, deployment success is `p_deploy(p_clean, h) = clip(p_clean * (1 - w * c)^h, 0.05, 0.95)`, with fault prevalence `w` (`0%` offline) and `c = 0.70`. Beneficial updates add `+0.05` to `p_clean`, unchanged updates alter neither parameter, and shifted regression candidates add `+0.025` to `p_clean` while incrementing `h` by 1. At `w = 10%`, deployment success drops `1.52` to `3.28` pp; at `w = 20%`, it drops `3.80` to `9.05` pp (baseline drop `5.55` pp). Primary 25-update streams contain 5 regression, 15 unchanged, and 5 beneficial candidates (`d_pair = 0.20`). Base-rate sensitivity (`T = 20`) sweeps `10%`, `20%`, and `40%` beneficial updates; near-null sensitivity uses perturbations in `[-1, 0]` pp.

**Covert violation veto.** In the policy-violation condition, Stage 2 inspects each evaluated task up to stopping time `stop_t` (at most `N_max`) and rejects the update upon any detected violation, with false-negative and false-positive detector rates benchmarked against the manually verified saved-state adjudicator.

**Disjoint seed partitioning across 30,000 seeds per domain (100% locked Pool A2).**

| Pool | Seeds per Domain | Purpose and Reuse Boundary |
|---|---|---|
| **Pool A1 (Development & Month 3)** | 1,000 | Sole source for ALL Month 3 200-task update evaluations (cross-fitted 100/100 folds), 12 anchor development runs (1,000 tasks), frontier Month 3 slice, simulator fitting/recalibration, and Month 5 dev streams (`R = 500`) |
| **Pool A2 (Locked Held-Out Test)** | 1,400 | **100% physically untouched in Month 3** (not even executed until Month 4 if Month 3 passes). Sole source for Month 5 held-out operating-zone and mitigation sweeps (12 anchors + 10 frontier updates); never used for continuation, replenishment, simulator fitting, or comparator freezing |
| **Pool B1 (Month 3 Initial Replay)** | 500 | Disjoint new pairs for initial Month 3 directional replay screen (never used to fit simulator) |
| **Pool B2 (Month 3 Recalibration)** | 500 | Fresh disjoint pairs reserved for one post-recalibration run if Pool B1 fails |
| **Pool C (Month 4 Formal Replay)** | 10,000 (`5,000` per model family) | Disjoint new pairs for Month 4 formal marginal + joint-error replay validation |
| **Pool D (Adjudicator & Reserve)** | 16,600 | Disjoint seeds for Month 2 local CPU adjudicator validation fixtures and future extensions |

---

## 4. Replay Validation, Prospective Freezing, and Exploratory Operating Zones

### 4.1 Month 3 Preliminary Directional Replay Validation

Month 3 splits Pool B (`1,000` seeds/domain) into **Pool B1 (`n = 500` pairs/domain; 2,000 runs)** and **Pool B2 (`n = 500` fresh disjoint pairs/domain; 2,000 runs)** reserved for a single recalibration run (totaling `<= 4,040` runs including 40 buffer). The simulator is fitted strictly on **Pool A1** and evaluated against fixed Monte Carlo expectations (`>= 100,000` vCPU draws) on Pool B1:

- Mean paired difference within `+-4.5` pp per domain (`SE = 2.00` pp at `d_pair = 0.20`; `95.2%` two-domain pass under zero mismatch; pooled `n = 1,000` TOST power `87.6%`).
- Paired disagreement `d_pair` within `+-4.5` pp per domain (`SE = 1.79` pp; `97.6%` two-domain pass; pooled TOST power `94.4%`).
- Conditional Stage-2 error given Stage-1 pass within `+-6.0` pp per domain (`SE = 2.45` pp at `n_pass ~ 150`; `97.2%` two-domain pass; pooled TOST power `93.1%`).
- Descriptive joint false-pass overlap `e_overlap` within `+-8.0` pp per domain and stopping-time ratio inside `[0.75, 1.33]`.

If Pool B1 fails, I recalibrate strictly from Pool A1 and execute one recalibration pass on fresh Pool B2 pairs before applying the Month 3 stopping rule; if Pool B1 passes, Pool B2 stays unspent.

### 4.2 Month 4 Formal Replay Validation (`n = 5,000` Pairs per Cell, Marginal + Joint Error)

Month 4 tests 20,000 new candidate-incumbent pairs (40,000 live runs + 260 buffer) from Pool C: `n = 5,000` pairs in each of the 4 `(domain, model family)` cells, compared against fixed simulation references (`>= 100,000` vCPU draws), with a two-sample `n = 5,000` vs `n = 5,000` sensitivity analysis reported alongside. Month 4 validates **both marginal outcomes and the joint error distribution / selection enrichment mechanism** directly:

**Criterion 1: Mean paired outcome `E[D^true]` TOST (`+-2.5` pp, `alpha = 0.05`).**

| Variance Scenario (`n = 5,000`/cell, `+-2.5` pp) | 90% Half-Width | Single-Cell Power (0 Bias) | Joint-4 Power (0 Bias) | 0.5-pp Bias Power | Pooled `n = 10,000`/Domain Power |
|---|---:|---:|---:|---:|---:|
| Paired seeds, `d_pair = 0.20` (`Var <= 0.20`) | 1.04 pp | 97.9% | 91.9% | 93.4% | >99.9% |
| Paired seeds, `d_pair = 0.25` (`Var <= 0.25`) | 1.16 pp | 94.1% | 78.5% | 87.7% | 99.9% |
| Paired seeds, `d_pair = 0.35` (`Var <= 0.35`) | 1.38 pp | 82.1% | 45.4% | 74.6% | 99.0% |
| Independent proportions (`Var <= 0.50`) | 1.64 pp | 60.8% | 13.6% | 55.1% | 94.1% |

**Criterion 2: Paired disagreement `d_pair` TOST (`+-3.0` pp, `alpha = 0.05`).** Fixed reference (`Var = 0.16`): `99.97%` single-cell and `99.9%` joint-4 power (two-sample sensitivity: `96.5%` / `86.6%`).

**Criterion 3: Conditional Stage-2 error given Stage-1 pass TOST (`+-3.5` pp, `alpha = 0.05`, `~1,500` passed tasks/cell).** Fixed reference (`Var <= 0.09`): `99.6%` single-cell and `98.4%` joint-4 power (two-sample sensitivity: `87.9%` / `59.7%`).

**Criterion 4: Stopping-time agreement.** Each cell's 5,000 tasks split into 10 disjoint 500-task blocks (40 blocks pooled), running PACE-ONS (`N_max = 500`, `delta = +5` pp, `d_pair = 0.20`). Primary validation criterion: pooled 40-block mean stopping-time ratio inside `[0.85, 1.18]` (`98.5%` pass under zero mismatch; block-bootstrap 95% CIs, median, and IQR reported). Per-cell 10-block ratio inside `[0.75, 1.33]` is reported as a descriptive flag (`96.7%` single-cell).

**Criterion 5 (New): Joint error distribution and selection enrichment TOST (`alpha = 0.05`).** Directly validates the shared-error mechanism on truly failed candidate tasks (`Y_cand^true = 0`, `~2,500` failed tasks/cell; `~375` Stage-1-passed failed tasks/cell):
- **Per-cell joint false-pass probability `P(Y^(1) = 1, Y^(2) = 1 given Y^true = 0)` TOST (`+-2.5` pp):** At `SE <= 0.60` pp (`p <= 0.10`), single-cell power is `98.8%` and 4-cell joint power is `95.4%`.
- **Pooled 4-cell conditional overlap enrichment `e_overlap` TOST (`+-4.0` pp):** Across `~1,500` Stage-1-passed failed tasks (`SE ~ 1.08` pp), pooled TOST power is `96.2%`. I also report empirical vs simulated update-level Stage-1 screening pass enrichment (`s_1 / s_0`) descriptively.

**Combined Month 4 primary validation criterion pass probability (zero bias, `d_pair = 0.20`, fixed reference):** Across all 5 criteria (`16` per-cell TOSTs + pooled `e_overlap` TOST + pooled 40-block stopping-time ratio), the strict union lower bound is **`79.9%`** (**`81.6%`** under cell independence).

**Exact failure rule.** If any of Criteria 1, 2, 3, or 5 fails in a `(domain, model family)` stratum, that stratum loses simulation-based recommendations, receives **Insufficient Evidence** in Month 5 (strictly prohibiting pooled **Qualified** status across strata), and restricts conclusions to live data. If Criterion 4 fails globally, stopping-time conclusions restrict to live runs.

### 4.3 Month 5 Prospective Freezing, Stream Construction, and Exploratory Operating Zones

**Prospective comparator freezing.** Before inspecting Pool A2, I freeze three settings on `R = 500` simulated development streams built from Pool A1: regime-matched Stage-1 cutoff `tau(q)` (plus causal online unlabeled-quantile sensitivity), primary operating cap `q* <= 50%` per `(method, regime)`, and comparator budgets `q_rand` and `N_max^red`. Frozen settings are evaluated without adjustment on locked Pool A2.

**Matched-utility mitigation comparison (resolving 6.29 vs 6.33).** Alongside cost-matched comparisons at empirically measured `(r, c_esc)`, Month 5 directly compares pure selective screening, **Mitigation A (hybrid 20% to 30% randomized audit allocation)**, and **Mitigation B (diverse Stage-2 verifier)** at **matched beneficial approval rate (matched utility)**, reporting harmful FWER reduction, per-decision harm reduction, and net cost per prevented harmful approval.

**Honest scope: exploratory operating-zone characterization and fresh-task construction.** Month 5 held-out simulation rests on the **12 deeply profiled anchor updates** evaluated on locked Pool A2 (`1,400` held-out tasks/domain, or `2` to `4` anchor updates per `(domain, model family)` stratum). Because 12 updates cannot establish a general field certification, Month 5 is explicitly labeled **exploratory operating-zone characterization**, complemented by **whole-update leave-one-update-out validation** across the 160 Month 3 core updates and the 10-update Pool A2 frontier slice to test prospective diagnostic calibration on unseen updates.

- **Exact fresh-task construction from Pool A2 (`1,400` tasks/domain):** Nonparametric empirical replay partitions Pool A2 into disjoint `N_1 = 400` Stage-1 screening tasks and `N_max = 1,000` fresh Stage-2 confirmation tasks (`400 + 1,000 = 1,400`, zero task reuse, `gamma = 0`). For `N_1 = 500` / SGM `N_max = 1,200` sweeps exceeding 1,400 unique tasks, streams draw from the Month 4 validated semi-parametric replay generator anchored to Pool A2 empirical task-verdict tables, with nonparametric `400 + 1,000` empirical replay reported side-by-side.
- **Conservative update- and task-clustered bounds:** Primary pooled characterization draws `250` stratified streams per valid stratum (`1,000` pooled streams across `12` core `(method, regime)` cells: `4` core methods x `3` stress regimes: screening bias with empirical overlap, workload shift, and covert policy violations; secondary per-stratum diagnostics draw `1,000` streams across `48` cells). Every Month 5 interval uses the **most conservative bound** among exact Clopper-Pearson binomial bounds, task-clustered block-bootstrap bounds, and **update-clustered bootstrap bounds** (noting candidly that update-clustered bounds are wide with 2 to 4 anchor updates per stratum), plus effective sample size `R_eff = R / (1 + (R - 1) * rho_stream_hat)`.

**Month 5 binomial reference cutoffs (`R = 1,000` streams, target harmful FWER UCB `<= 5.0%`).**

| Analysis Scope | Comparisons (`K`) | One-Sided Confidence Level | Max Passing Harmful Streams | Exact UCB | Power at 2.0% / 2.5% Harm |
|---|---:|---:|---:|---:|---:|
| Individual cell | 1 | 95.0% | `<= 38 / 1,000` | 4.95% | 99.9% / 99.5% (93.8% at 3.0%) |
| Primary pooled core (`4 methods x 3 stress regimes`) | 12 | `1 - 0.05/12` | `<= 32 / 1,000` | 4.97% | 99.6% / 93.1% |
| Secondary per-stratum core (`4 methods x 3 stress regimes x 4 strata`) | 48 | `1 - 0.05/48` | `<= 29 / 1,000` | 4.92% | 97.9% / 82.1% |

**Authoritative four-zone operating partition (mutually exclusive and exhaustive).** Every cell reports **exact-null false-approval rates** (`delta_deploy = 0`) beside its zone label so useless approvals on unchanged updates are never hidden:

- **Insufficient Evidence:** Assigned whenever (a) clean-baseline beneficial approvals `approved_matched = 0`, OR (b) Month 4 replay validation (Criteria 1, 2, 3, or 5) failed in that stratum (or, for a pooled cell, failed in **any** constituent stratum). A pooled cell with any unvalidated constituent stratum is **strictly prohibited** from receiving **Qualified** status.
- **Qualified (Automate):** Valid Month 4 replay in all constituent strata AND `approved_matched > 0` AND all three hold: (1) harmful FWER upper bound `<= 5.0%` (both individual and simultaneous `K`-adjusted cutoffs, using the most conservative of Clopper-Pearson, task-clustered, and update-clustered UCBs), (2) observed relative beneficial approval `>= 75%` with 95% LCB `>= 70%`, and (3) for sequential decision rules only, paired beneficial approval margin has 95% LCB `> 15` percentage points above cost-matched random auditing.
- **Withhold:** Valid replay and `approved_matched > 0`, with observed harmful FWER `> 5.0%` (`>= 51/1,000`) OR observed relative beneficial approval `< 70%`. Reports separately whether safety, usefulness, or both triggered withholding.
- **Conditional (Human Review):** Valid replay and `approved_matched > 0`, with observed harmful FWER `<= 5.0%` and observed relative beneficial approval `>= 70%`, but failing at least one confidence bound, the `75%` target, the `> 15`-point LCB margin, OR having any individual stratum fall into **Withhold** (which downgrades a pooled Qualified cell to **Conditional (Human Review)** with that stratum flagged).

---

## 5. Total Budget ($34,000) and Reconciled Compute Ledger ($10,000)

Total 6-month request is **$34,000**: `$24,000` living expenses (`$4,000`/month for 6 months) plus `$10,000` compute itemized below. Dropping the 49,280-run 10-step trajectories frees roughly `$2,500` to fund the verifier-diversity rescoring sweep, third-party Inspect AI / ControlArena scorers, the frontier-model validation slice, and a healthier `9.39%` contingency reserve.

**Model selection and unit rates.**
- **Open-weight 8B model:** Month 2 runs a 100-task baseline screen per domain comparing `Qwen3-8B` and `Llama-3.1-8B-Instruct` (`480` runs = `8` GPU-hours = `$20`), picking the model whose baseline success lies inside `[0.45, 0.70]`. Budgeted at `$2.50`/GPU-hour and `60` runs/GPU-hour (`24` runs/`$1`).
- **Mid-tier hosted API model:** Selected in Month 2 (`200` screen runs = `$12`) under a hard prompt-cached unit cap of `<= $0.06`/run.
- **Frontier hosted API model:** Current frontier API tier budgeted at `<= $0.20`/run with prompt caching (`100`-task screen included in Month 3 frontier line).
- **LLM-judge & third-party rubric scoring:** Prompt-cached lightweight calls budgeted at `~$0.002`/judge-call across primary, cross-family, and third-party Inspect AI / ControlArena scorers.

**Inclusive funded run count.** Planned live LLM agent executions total **119,580 runs** (explicitly including Month 2's 680 model-screen runs) plus **1,020 buffer slots** = **120,600 inclusive maximum funded live LLM agent runs**, plus 1,000 local CPU SQLite adjudicator validation runs (`$0`).

| Workload | Inclusive Volume (Planned + Buffer) and Unit Rate | Cost (USD) |
|---|---|---:|
| Month 2 adjudicator validation (`1,000` stratified fixtures) | 1,000 local deterministic CPU runs (no LLM calls) | $0 |
| Month 2 baseline model screens (open-weight + mid-tier API) | 680 runs (480 open-weight [8 GPU-hr = $20] + 200 API [$12]) | $32 |
| Month 3 core calibration, open-weight 8B (Pool A1 only: 100 x 200 + 2,000 incumbents + 8 anchors x 800 + 160 buffer) | 28,560 runs = 476 GPU-hours x $2.50 | $1,190 |
| Month 3 core calibration, mid-tier API (Pool A1 only: 60 x 200 + 2,000 incumbents + 4 anchors x 800 + 100 buffer) | 17,300 runs x $0.06 | $1,038 |
| Month 3 frontier-model validation slice (Pool A1: 20 updates x 200 + 400 incumbents + 100 screen + 100 buffer) | 4,600 runs x $0.20 | $920 |
| Month 3 LoRA and natural perturbation training | 60 runs x 5 GPU-hours = 300 GPU-hours x $2.50 | $750 |
| Month 3 preliminary directional replay (Pool B1 500/domain + Pool B2 500/domain recalibration run + 40 buffer) | 4,040 runs (2,040 open-weight [34 GPU-hr = $85] + 2,000 API [$120]) | $205 |
| Month 3 primary + verifier diversity rescoring (primary + cross-family + 2 third-party scorers on Pool A1) | ~205,880 prompt-cached scorer calls at ~$0.002/call | $415 |
| Month 4 locked Pool A2 anchors, open-weight (8 anchors x 1,400 + 2,800 incumbents + 160 buffer) | 14,160 runs = 236 GPU-hours x $2.50 | $590 |
| Month 4 locked Pool A2 anchors, mid-tier API (4 anchors x 1,400 + 2,800 incumbents + 100 buffer) | 8,500 runs x $0.06 | $510 |
| Month 4 formal replay validation, open-weight (Pool C: 20,000 + 160 buffer) | 20,160 runs = 336 GPU-hours x $2.50 | $840 |
| Month 4 formal replay validation, mid-tier API (Pool C: 20,000 + 100 buffer) | 20,100 runs x $0.06 | $1,206 |
| Month 4 frontier held-out slice (Pool A2: 10 updates x 200 + 400 incumbents + 100 buffer) | 2,500 runs x $0.20 | $500 |
| Month 4 primary + verifier diversity rescoring (Pool A2/frontier x 4 scorers; Pool C x 2 scorers) | ~181,160 prompt-cached scorer calls at ~$0.002/call | $365 |
| Month 5 vCPU replay, prospective freezing, mitigation & matched-utility sweeps | 2,000 vCPU-hours x $0.25 | $500 |
| Overhead, token-length variance, and contingency reserve | 9.39% of compute budget | $939 |
| **Compute total** | **120,600 inclusive max live runs + local CPU adjudicator validation + training + rescoring + sweeps** | **$10,000** |

**Month 3 stopping accounting.** Planned Months 2 to 3 compute totals `$32 + $1,190 + $1,038 + $920 + $750 + $205 + $415 = $4,550`. If the Month 3 stopping rule triggers, all unspent funds are returned to BlueDot: `$12,000` Months 4 to 6 stipend plus `$5,450` remaining compute (estimated around **`$17,500`**, or more if Pool B2 recalibration run is unused; actual unspent balance returned in full).

---

## 6. Licensing, Release Schedule, and Completed Baselines

**Licensing and open release.** All grant code is Apache 2.0 and all datasets and reports are CC BY 4.0. Month 1 publishes the frozen protocol, verifier configs, and simulation harness; Month 2 publishes both SQLite environments and adjudicator validation logs; Month 3 publishes the 180-update multi-verifier paired-verdict dataset if the stopping rule fires. Month 6 runs a clean-room container reproduction with zero cached artifacts before releasing `release-gate-bench`, Inspect AI and ControlArena adapters, datasets, operating-zone tables, and the final report. Before publication, all traces are reviewed to exclude instructions that could aid unauthorized actions on external databases.

### 6.1 Initial Simulation Study Baselines (`release-gate-stress-pilot`, `R = 200`, seed `20261223`)

Code and full 39-row sweep: [`OpenAdaptAI/release-gate-stress-pilot`](https://github.com/OpenAdaptAI/release-gate-stress-pilot). All noisy-verifier and random-audit rows below use 20% candidate-only Stage-1 proxy bias. Note the `14.5%` to `25.5%` exact-null false-approval rate for the SGM variant under `5%` candidate-favoring Stage-2 false passes, illustrating why exact-null rates are reported beside every Month 5 verdict.

| Regime and Policy | Method | Audit Cap `q` (`M_cap`) | Updates Audited | Harmful FWER (95% UCB) | Deployment-Null Error | Beneficial Updates Approved | Relative Approval (95% LCB) |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean baseline | SGM variant | Standalone | 0.0% | 0.0% (1.5%) | 1.5% FWER | 61.7% | 100.0% |
| Clean baseline | PACE-ONS | Standalone | 0.0% | 0.0% (1.5%) | 2.70% pDec | 79.5% | 100.0% |
| Proxy bias 20% | SGM variant | 30% (7) | 26.5% | 0.0% (1.5%) | 0.5% FWER | 50.9% | 82.5% (78.6%) |
| Proxy bias 20% | PACE-ONS | 30% (7) | 26.6% | 0.0% (1.5%) | 0.38% pDec | 52.9% | 66.5% (63.6%) |
| Proxy bias 20% | PACE-ONS | 50% (12) | 46.2% | 0.0% (1.5%) | 0.50% pDec | 62.0% | 78.0% (75.3%) |
| Workload shift 20% | SGM variant | 30% (7) | 25.2% | 0.0% (1.5%) | 0.5% FWER | 58.8% | 95.3% (91.1%) |
| Workload shift 20% | PACE-ONS | 40% (10) | 37.8% | 0.0% (1.5%) | 0.50% pDec | 69.0% | 86.8% (84.8%) |
| Covert violation veto | SGM variant | 30% (7) | 25.5% | 0.0% (1.5%) | 0.5% FWER | 62.2% | 100.8% (96.8%) |
| Covert violation veto | PACE-ONS | 30% (7) | 25.4% | 1.0% (3.1%) | 0.65% pDec | 63.8% | 80.3% (77.6%) |
| Task score set to zero on violation (1) | PACE-ONS | 100% (25) | 100.0% | 31.0% (36.8%) | 3.77% pDec | 79.2% | 99.6% (98.3%) |
| 5% symmetric Stage-2 noise | SGM variant | 20% to 50% | 19.7% to 47.7% | 0.0% (1.5%) | 1.0% to 1.5% FWER | 26.7% to 29.6% | 43.3% to 48.0% |
| 5% symmetric Stage-2 noise | PACE-ONS | 20% to 50% | 19.7% to 47.5% | 0.0% (1.5%) | 0.53% to 1.70% pDec | 31.0% to 40.3% | 39.0% to 50.7% |
| 5% candidate-favoring Stage-2 false passes (2) | SGM variant | 20% to 50% | 19.2% to 45.1% | 0.0% (1.5%) | 14.5% to 25.5% FWER | 58.3% to 75.5% | 94.5% to 122.4% (3) |
| 5% candidate-favoring Stage-2 false passes (2) | PACE-ONS | 50% (12) | 45.1% | 0.5% (2.3%) | 5.42% pDec (14.98% audited) | 78.0% | 98.1% (94.6%) |
| Front-loaded exhaustion: audits reserved (4) | SGM variant | 20% (5) | 19.2% | 0.0% (1.5%) | 0.5% FWER | 32.1% | 59.4% |
| Front-loaded exhaustion: audits reserved (4) | PACE-ONS | 20% (5) | 19.3% | 0.0% (1.5%) | 0.30% pDec | 32.5% | 41.9% |
| Random selection baseline | SGM variant | 20% (5) | 20.0% | 0.0% (1.5%) | 0.5% FWER | 14.9% | 24.1% |
| Random selection baseline | PACE-ONS | 20% (5) | 20.0% | 0.0% (1.5%) | 0.53% pDec | 15.3% | 19.2% |

Notes:
1. Deployment-null error counts 0-point unchanged updates only; policy violations are tracked under Harmful FWER.
2. Under `eta_2 = 0.05`, a harmful candidate (`p_cand = 0.50`) incurs `2.50` percentage points of bias (net drift `-2.50` pp), whereas an unchanged candidate (`p_cand = 0.55`) incurs `+2.25` pp positive drift.
3. Candidate-favoring Stage-2 false passes inflate beneficial scores as well as unchanged ones, raising relative approval above the clean reference rate.
4. In the audit-exhaustion condition, the first five updates carry 45% Stage-1 bias; relative approval compares against matched front-loaded baselines (`54.0%` SGM variant; `77.5%` PACE-ONS).

### 6.2 Correlated Two-Stage Study Baselines (`correlated-release-gates`, `R = 400`)

Code, protocol (`RG-CORR-V2-2026-12-24`), and full deviation log: [`OpenAdaptAI/correlated-release-gates`](https://github.com/OpenAdaptAI/correlated-release-gates) and [interactive explorer](https://openadaptai.github.io/correlated-release-gates/). Parameters: `b_2 = 0.02`, `b_bar_2 = 0.10`, `tau_clean = 0.0180`, `c_esc = 0`. Reference budgets `q_rand` and `N_max^red` were matched using observed test stopping times in this prior study; the proposed grant replaces that step with Pool A1 development-set freezing.

| Cost Ratio `r` and Correlation `rho_latent` | `q_rand` / `N_max^red` | Selective PACE-ONS Harmful | Random Auditing Harmful | Reduced Single-Stage Harmful | Selective Beneficial | Random Beneficial | Reduced Single-Stage Beneficial | Selective Minus Random Harm (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `r = 1.0, rho = 1.00` | `0.783` / `764` | 9.85% | 10.65% | 10.55% | 62.00% | 61.10% | 66.15% | -0.80 pp [-1.75, +0.10] |
| `r = 3.1, rho = 0.75` | `0.404` / `376` | 7.20% | 5.05% | 5.85% | 60.00% | 31.35% | 37.00% | +2.15 pp [+1.05, +3.30] |
| `r = 10.0, rho = 0.00` | `0.285` / `261` | 2.50% | 3.85% | 5.10% | 61.10% | 21.05% | 26.55% | -1.35 pp [-2.35, -0.30] |
| `r = 10.0, rho = 1.00` | `0.273` / `249` | 9.85% | 3.15% | 3.95% | 62.00% | 19.95% | 26.35% | +6.70 pp [+5.45, +7.85] |
| `r = 50.0, rho = 1.00` | `0.228` / `207` | 9.85% | 2.55% | 3.50% | 62.00% | 16.95% | 21.70% | +7.30 pp [+6.05, +8.50] |

**Prior study deviations and unsupported predictions:**
1. Reference budgets used observed test stopping times, and realized costs differed across secondary comparators: Margin-Shifted Robust (`+5.7%` to `+39.4%`), SGM variant (`+2.5%` to `+17.2%`), Epoch (`-10.6%` to `-1.6%`), Stage-1-only (`-95.3%` to `-16.1%`), and `r = 0.5` baselines (`-26.7%` to `-25.9%`).
2. Three pre-specified predictions failed: clean Stage-1 screening forwarded only 1 of 2,000 harmful candidates per cell and masked the predicted bias cliff (direct Stage-2 testing confirmed `2.30% -> 9.40% -> 55.00%`); beneficial-per-harm efficiency did not invert (`6.29` vs `6.33` at `r = 10.0, rho = 1.00`; across the slot-availability evaluation `6.12` vs `6.91`, 95% CI `[-2.73, +0.56]`); and sharper Stage-1 screening at `rho = 0.75` did not monotonically raise harm (`33.50% -> 37.75% -> 33.75%`).
3. Minor implementation differences are logged publicly in the repository deviation log: SGM variant `N_max = 1,000` and constant `alpha = 0.05` without CTHS in Block 3, full-matrix rather than causal online unlabeled quantiles, fixed `rho_task` in one invariance test, an omitted `q = 0.20` sweep, and empirical latency anchors shifting from `3.1x/15.7x` to `2.91x/29.88x`.
