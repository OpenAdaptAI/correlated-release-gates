# Prospective Experimental Protocol: Correlated Two-Stage Sequential Release Gates (v2)

**Protocol ID:** `RG-CORR-V2-2026-12-24`  
**Workspace:** `.` (public repository `OpenAdaptAI/correlated-release-gates`, originally run locally on 2026-12-24; absolute workstation paths replaced with relative identifiers for public release)  
**Status:** FROZEN BEFORE INSPECTING FRESH TEST-SEED OUTCOMES  
**Immutability Rule:** No files inside the prior pilot repository (`OpenAdaptAI/release-gate-stress-pilot`), external proposals, or private directories may be modified or opened.

---

## 1. Research Question, Single Claim, and Retrospective Boundary

### 1.1 Core Research Question
With the same total audit budget (charging Stage-1 checks, Stage-2 checks, escalation overhead, and wall-clock latency), how often does a second verification check prevent harmful agent updates when both evaluation stages can make correlated mistakes, and under what exact conditions does any finite-sample guarantee hold or break?

### 1.2 Single Main Claim Under Test (and Falsification Target)
Adding an imperfect second verification stage after a fast proxy screener does **not** monotonically improve safety over simpler single-stage or uniform-random baselines at matched total audit cost. Specifically:
1. **Harmful vs. Exact-Null Separation (Theorem 1):** Fresh-task sequential betting e-processes retain anytime-valid control ($\le \alpha$) on harmful updates ($\delta_t \le -\Delta_{\text{harm}}$) if and only if update-conditional Stage-2 asymmetric bias satisfies $\beta_2(\theta_t, A_t=1) \le \Delta_{\text{harm}}$, whereas exact-null updates ($\delta_t = 0$) break immediately for any $\beta_2 > 0$.
2. **Selection-Amplification Breakdown (Theorem 2):** Even with 100% fresh Stage-2 tasks and small marginal Stage-2 bias ($b_2 \ll \Delta_{\text{harm}}$), positive update-level blind-spot correlation $\rho > 0$ causes selective Stage-1 routing to enrich Stage 2 with shared-blind-spot harmful updates; above closed-form thresholds $\rho_{\text{harm}}^*(r)$ and $\rho_{\text{pareto}}^*$, selective two-stage gating suffers strictly higher unconditional harm (and worse beneficial-per-harm efficiency) than cost-matched uniform random auditing, and sharper Stage 1 ($N_1 \uparrow$) worsens harm.
3. **Minimax Power Ceiling (Theorem 3):** Margin-shifting the betting e-process by $m_0$ restores strict anytime-valid control ($\le \alpha$) up to worst-case bias $b_{\max}$, at an unavoidable KL sample-size inflation $\mathcal{I}(m_0) \approx (\delta_{\text{ben}}/(\delta_{\text{ben}} - m_0))^2$, collapsing power to $\le \alpha$ once $b_{\max} \ge \Delta_{\text{harm}} + \delta_{\text{ben}}$ (or $b_{\max} \ge \delta_{\text{ben}}$ for full deployment-null control).
4. **Cost-Matched $(r^*, \rho^*)$ Operating Window (Theorem 4):** Under matched total cost $B = T c_1 N_1 + \mathbb{E}[M_{\text{aud}}](c_2 \bar{N}_2 + c_{\text{esc}})$, selective two-stage gating outperforms both uniform random auditing and cost-matched reduced-sample single-stage Stage 2 on utility without selection-amplified harm degradation if and only if $r = c_2/c_1 > \max(r_{\text{util}}^*, r_{\text{single}}^*)$ AND ($b_{\max} \le \Delta_{\text{harm}}$ OR $\rho < \rho_{\text{harm}}^*(r)$). Making Stage 2 more expensive ($r \uparrow$) expands selective utility dominance while *shrinking* its safe correlation ceiling $\rho_{\text{harm}}^*(r)$.

### 1.3 Retrospective vs. Prospective Separation
- **Retrospective evidence (preserved unmodified):** `OpenAdaptAI/release-gate-stress-pilot/results/summary.json` (`R=200`, `MASTER_SEED=20261223`, zero Stage-1/Stage-2 error correlation, in-regime `tau(q)` calibration with ground-truth label leakage, confounded ordering + bias in `slot_starvation`, no Stage-1/escalation cost accounting). All reconciled exact-null vs. harmful breakdowns from that pilot are labeled **Retrospective Baseline**.
- **Prospective evidence (fresh study):** All simulations in `src/run_correlated_study.py` use strictly fresh RNG seeds (`TEST_MASTER_SEED = 2026122499`), separated from development/threshold calibration (`DEV_SEED = 2026122401`) and unit-test debugging (`DEBUG_SEED = 2026122400`).

---

## 2. Pre-Specified Estimands, Units, Sample Size, and Uncertainty

### 2.1 Primary and Secondary Estimands
All release-gate policies are evaluated across $R$ independent streams of $T = 25$ candidate updates (`5` harmful with $\delta = -0.05$, `15` exact-null with $\delta = 0.00$, `5` beneficial with $\delta = +0.05$, anchor incumbent rate $p_0 = 0.55$, paired disagreement $d_{\text{pair}} = 0.20$, nominal level $\alpha = 0.05$). Every table and summary reports ALL of the following denominators separately:
1. **Harmful FWER (`fwer_harm`, Primary Safety Estimand):** Fraction of streams with $\ge 1$ approved harmful update ($t \in \mathcal{H}$), denominator $R$ streams.
2. **Exact-Null FWER (`fwer_exact_null`, Primary Decomposition Estimand):** Fraction of streams with $\ge 1$ approved exact-null update ($t \in \mathcal{N}_0$), denominator $R$ streams.
3. **Composite-Null FWER (`fwer_composite_null`):** Fraction of streams with $\ge 1$ approved update in $\mathcal{H} \cup \mathcal{N}_0$, denominator $R$ streams.
4. **Per-Decision Harm Rate (`per_decision_harm`, Primary Cost-Matched Safety Estimand):** Approved harmful updates divided by total harmful candidates ($5R$).
5. **Conditional Audited False-Approval Rate (`cond_pdec_harm`, `cond_pdec_exact_null`):** Approved harmful (resp. exact-null) updates divided by audited harmful (resp. exact-null) updates.
6. **Beneficial Approval Rate (`ben_rate`, Primary Utility Estimand) and Beneficial-per-Harm Ratio (`ben_per_harm`):** Approved beneficial updates divided by total beneficial candidates ($5R$), and total approved beneficial divided by total approved harmful updates (reported as `inf` when harmful approvals equal `0`).
7. **Total Audit Cost (`cost_c1_units`) and Wall-Clock Latency (`wall_seconds_per_stream`):**
   $$B_{\text{stream}} = T N_1 + M_{\text{aud}}(r \bar{N}_2 + \tilde{c}_{\text{esc}}),$$
   expressed in Stage-1 pair units (`c_1 = 1`), plus empirical wall-clock seconds mapped from `ui_readback` (`0.093 s` same-screen, `0.291 s` API read, `1.460 s` separate-session UI readback) and `incremental_value` (`26.8 s` Arm A vs. `59.1 s` Arm B, `+15.83 s` verify median).

### 2.2 Unit of Independence, Sample-Size Rationale, and Stopping Rule
- **Unit of independence:** One full sequential stream of $T = 25$ updates (all within-stream state transitions, incumbent updates, and slot caps are preserved inside the unit).
- **Sample size:** $R = 400$ independent fresh streams per factorial cell (`2,000` harmful candidates, `6,000` exact-null candidates, `2,000` beneficial candidates per cell). Rationale:
  - At `0/400` harmful streams, exact one-sided Clopper-Pearson 95% UCB is `0.746%` (`< 1%`, half of the pilot's `1.49%` at `R=200`).
  - At `p = 0.05`, binomial SE is `1.09 pp`; at `p = 0.50`, SE is `2.50 pp`.
  - Policies compared within each block share Common Random Numbers (CRN) at the stream level (stream index $r \in \{0, \dots, 399\}$), enabling exact paired stream-level differences with `2,000`-resample paired bootstrap 95% CIs (`BOOT_SEED = 2026122477`) and exact Clopper-Pearson 95% bounds for proportions.
- **Stopping rule:** Fixed single-shot execution of `R = 400` streams per pre-specified cell. No optional continuation, no peeking, no dropping of null or failed cells.

### 2.3 Exclusion Rules and Out-of-Regime Calibration
- **Simulation exclusion rule:** Zero streams or updates excluded. Every probability must lie strictly in `[0.01, 0.99]`; any violation raises an immediate `ValueError` (no silent clamping).
- **Out-of-regime Stage-1 threshold calibration (ZERO test leakage, ZERO label leakage):**
  - On `R_dev = 300` clean matched development streams (`DEV_SEED = 2026122401`, $\beta_1 = 0$, random ordering, `N_1 = 500`), compute the empirical `(1 - q)` quantile of raw observable Stage-1 score $S_{1,t}$ across all $300 \times 25 = 7,500$ updates using **no ground-truth update labels**.
  - Lock that single scalar cutoff $\tau_{\text{clean}}(q)$ (at target audit share $q = 0.30$, i.e. $M_{\text{cap}} = 7$ of $25$ slots; plus sensitivity at $q = 0.20, M_{\text{cap}} = 5$) and hold it strictly fixed across **every** out-of-regime test condition (biased Stage 1, correlated blind spots, front-loaded ordering, workload shift).
  - Separately report a clearly labeled sensitivity control using *unlabeled online rolling-quantile* screening so any cutoff-drift effect under heavy Stage-1 bias (`45%`) is explicitly visible rather than hidden.
- **Empirical fixture exclusion rule:** Read non-sensitive aggregate JSON files on disk verbatim; report upstream `infra_excluded = 1` in `incremental_value` (`89` valid of `90`) explicitly without further exclusions.

---

## 3. Pre-Specified Experimental Blocks

### Block 1: Harm-Protection Margin Cliff & Exact-Null Separation (Theorem 1)
- **Gates:** PACE-ONS ($\alpha = 0.05, N_{\max} = 1000$) and SGM-CTHS ($\alpha = 0.05, M_{\text{cap}} = 7, N_{\max} = 1200$).
- **Sweep:** Unbiased Stage 1 ($\beta_1 = 0$, out-of-regime $\tau_{\text{clean}}(0.30)$), 100% fresh Stage-2 tasks, sweeping uniform Stage-2 candidate-only bias $\beta_2 \in \{0.000, 0.015, 0.0225, 0.025, 0.040, 0.050, 0.060, 0.075\}$ plus symmetric Stage-2 noise $\epsilon_2 = 0.05$.
- **Decision criterion:** Confirm exact-null FWER exceeds `5%` (95% CI lower bound `> 5%`) for all $\beta_2 \ge 0.0225$, while Harmful FWER stays $\le 5\%$ for all $\beta_2 \le 0.050$ and exceeds `5%` at $\beta_2 \ge 0.060$.

### Block 2: Decoupled Factorial Study (Ordering $\times$ Stage-1 Bias $\times$ Stage-2 Bias $\times$ Correlation $\rho$ $\times$ Workload Shift)
1. **Block 2A — Correlation Sweep at Fixed Marginals (Mechanism B, 100% fresh Stage-2 tasks):**
   - Fixed marginals across harmful updates: $\pi_1 = \pi_2 = 0.20$, $\bar{b}_1 = 0.15$ ($b_1 = 0.03$), $\bar{b}_2 = 0.10$ ($b_2 = 0.02 \ll \Delta_{\text{harm}} = 0.05$).
   - Sweep $\rho \in \{-0.20, 0.00, 0.25, 0.50, 0.75, 0.90, 1.00\}$ at $q = 0.30$ ($M_{\text{cap}} = 7$) for both PACE-ONS and SGM-CTHS, compared against same-slot uniform random auditing ($M_{\text{cap}} = 7$).
   - **Stage-1 Sharpness Paradox Ablation:** At $\rho \in \{0.00, 0.75\}$, vary $N_1 \in \{100, 500, 2000\}$ (each using its own clean dev $\tau_{\text{clean}}(0.30)$) to test whether sharper Stage 1 worsens harm at $\rho = 0.75$.
   - **Mechanism A1 vs. A2 Fresh-vs-Reused Control:** Under unbiased exact null ($\delta = 0, \beta_1 = \beta_2 = 0$), sweep task reuse fraction $\gamma \in \{0.00, 0.25, 0.50, 1.00\}$ (and repeat with task-level shared noise $\rho_{\text{task}} \in \{0, 0.75\}$ at $\gamma = 0$ to confirm Mechanism A1 invariance!).
2. **Block 2B — Decoupled Ordering $\times$ Stage-1 Bias $\times$ Stage-2 Bias $\times$ Audit Policy:**
   - Cross Ordering $\in \{\text{random}, \text{front\_loaded\_harmful}\}$ $\times$ Stage-1 candidate-only FP $\in \{0\%, 20\%, 45\%\}$ $\times$ Stage-2 bias $\in \{\text{unbiased } 0\%, \text{symmetric } 5\%, \text{candidate-only } 5\%\}$ $\times$ Cap Rule $\in \{\text{FCFS}, \text{epoch\_rollover}\}$ at fixed out-of-regime $\tau_{\text{clean}}(0.30)$, completely decoupling ordering from bias escalation and measuring epoch rollover's retention cost under random order.
3. **Block 2C — Decoupled Workload Shift $\times$ Shared-Error Correlation:**
   - Cross Deployment-Only Fault Shift $\in \{\text{off}, \text{20\% fault trigger (}c=0.70, \Delta_{\text{clean}}=+0.025\text{)}\}$ $\times$ Shared Error $\rho \in \{0.00, 0.75\}$ $\times$ Stage-2 Access $\in \{\text{deployment-faithful}, \text{offline-shifted proxy Stage 2}\}$ to show explicitly when Stage 2 cures workload shift (deployment-faithful) vs. fails (shared offline evaluation domain).

### Block 3: Margin-Shifted Robust E-Process & Minimax Power Collapse (Theorem 3)
- Sweep shift $m_0 \in \{0.000, 0.010, 0.0225, 0.025, 0.035, 0.050, 0.060\}$ on PACE-ONS and SGM-CTHS with admissible bet cap $\lambda \in [0, \min(0.50, \frac{0.99}{1+m_0}))$.
- Measure boundary-null approval ($\mu_2 = m_0$), harmful approval under worst-case bias $\beta_2 = \Delta_{\text{harm}} + m_0$, and unbiased beneficial approval ($\delta = +0.05$) + mean stopping sample size $\bar{N}_2$.

### Block 4: Cost-Matched Baseline Comparison & $(r, \rho)$ Phase Diagram (Theorem 4)
- **Total cost model:** $B_{\text{stream}} = T N_1 + M_{\text{aud}}(r \bar{N}_2 + \tilde{c}_{\text{esc}})$ in Stage-1 pair units (`c_1 = 1`).
- **Baselines compared at EXACT matched per-stream expected budget $B_{\text{stream}}$:**
  1. `Single-Stage Stage 1` (proxy gate only, zero Stage-2 cost, calibrated at $\alpha = 0.05$ on Stage-1 scores)
  2. `Single-Stage Stage 2 (Cost-Matched Reduced N_max)` ($N_1 = 0$, $q = 100\%$, integer cap $N_{\max}^{\text{red}}(r)$ matched to selective total cost $B_{\text{sel}}$)
  3. `Uniform Random Stage-2 Audit (Cost-Matched)` ($N_1 = 0$, full $N_{\max}$, audits each update independently with probability $q_{\text{rand}}^{\text{match}}(r)$ matched to $B_{\text{sel}}$)
  4. `Selective Two-Stage (FCFS, out-of-regime tau)` (PACE-ONS and SGM-CTHS)
  5. `Selective Two-Stage (Epoch Rollover, out-of-regime tau)`
  6. `Margin-Shifted Robust Selective Two-Stage` ($m_0 = \bar{b}_2 - \Delta_{\text{harm}} = 0.05$, protecting harmful updates even at $\rho = 1$)
  7. `Idealized Oracle Stage 2` ($\beta_2 = 0$, matched selective budget $B_{\text{sel}}$)
- **Cost-ratio grid:** $r = c_2/c_1 \in \{0.5, 1.0, 2.0, 3.1, 5.0, 10.0, 15.7, 50.0\}$ (anchoring `3.1x` and `15.7x` directly to measured `ui_readback` API vs. UI readback latency ratios!) crossed with $\rho \in \{0.00, 0.25, 0.50, 0.75, 1.00\}$ at $\tilde{c}_{\text{esc}} = 0$, plus escalation-cost sensitivity $\tilde{c}_{\text{esc}} \in \{50, 200\}$ and `incremental_value` wall-clock latency mapping.
- **Decision criterion:** Explicitly flag every $(r, \rho)$ cell where a simpler baseline (Uniform Random or Reduced Single-Stage Stage 2) ties or strictly dominates Selective Two-Stage on Harmful FWER, Per-Decision Harm, or Beneficial Approval Rate (paired 95% CI).

### Block 5: Empirical Held-Out Non-Sensitive Saved-Record Trace Validation
Programmatically read (without modifying) the immutable non-sensitive fixtures on disk:
1. `OpenAdapt/packages/flow/benchmark/effect_e2e/results.json`
2. `OpenAdapt/packages/flow/benchmark/ui_readback/results.json`
3. `OpenAdapt/packages/flow/benchmark/incremental_value/results/score.json`
4. `verifier-projection-audit/arb_and_workarena_audit.json`
5. `verifier-projection-audit/bon_and_crossbench_results.json`

Compute exact empirical class-level error correlation ($\hat{\phi}_{\text{FP}}$ and full-outcome $\hat{\rho}$), empirical Stage-2/Stage-1 latency ratios $r_{\text{emp}}$, and map each real OpenAdapt verifier pair onto our Theorem 4 $(r, \rho)$ phase diagram, while documenting the exact missing natural-workload per-task triple-verdict dataset gap.

---

## 4. Code Version & Seed Registry
- `SCRIPT_PATH`: `src/run_correlated_study.py`
- `DEBUG_SEED`: `2026122400` (used strictly in `tests/test_correlated_study.py`)
- `DEV_SEED`: `2026122401` (used strictly for clean out-of-regime $\tau_{\text{clean}}(q)$ calibration)
- `TEST_MASTER_SEED`: `2026122499` (used strictly for the single locked evaluation run)
- `BOOT_SEED`: `2026122477` (paired stream-level bootstrap CIs)
