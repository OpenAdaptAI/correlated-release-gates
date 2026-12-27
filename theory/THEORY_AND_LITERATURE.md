# Mathematical Theory & Verified Literature Positioning: Correlated Two-Stage Sequential Release Approval

**Research Question.** *With the same total audit budget, how often does a second verification stage prevent harm when both stages tend to make the same mistake? Derive the strongest achievable guarantee under explicit assumptions and test its limits across workload shift, shared evaluator errors, ordering, and matched total audit cost. Preserve null findings and report the exact conditions under which the guarantee fails.*

All numerical claims in this document are verified by [`verify_theory.py`](verify_theory.py) with machine-readable outputs stored in [`verification_results.json`](verification_results.json).

---

## 1. Verified Literature Positioning & Novelty Audit

### 1.1 Closest Primary Literature (Verified from Original Sources)

| Area | Citation & Exact ID | Core Mechanism & Assumptions | Exact Gap Addressed Here |
|---|---|---|---|
| **Self-modification release-approval rules** | **SGM:** Xuening Wu, Shenqin Yin, Yanlan Kang, Xinhang Zhang, Qianya Xu, Zeping Chen, Wenqiang Zhang (2025). *SGM: A Statistical Gödel Machine for Risk-Controlled Recursive Self-Modification*, `arXiv:2510.10232`. | Replaces formal improvement proofs with statistical decision rules (Hoeffding/e-values) and Confirm-Triggered Harmonic Spending (CTHS) for global FWER control across recursive self-modifications. Assumes an **unbiased** evaluation oracle matching deployment. | Single-stage unbiased oracle only; no two-stage proxy screening, no biased Stage-2 auditor, no correlated Stage-1/Stage-2 errors, no cost-matched baselines. |
| **Self-evolving agent commit rules** | **PACE:** Zayx Shawn (2026). *PACE: Anytime-Valid Acceptance Tests for Self-Evolving Agents*, `arXiv:2606.08106`. | Training-free paired testing-by-betting $e$-process controlling per-candidate false-commit probability under optional stopping against noisy dev benchmarks. Assumes paired observations are **unbiased** for the commit objective. | No Stage-1/Stage-2 cascade, no shared evaluator blind spots, no stream-level cost-matched comparison against uniform auditing or truncated single-stage verification. |
| **Certified agent evolution** | **SEA:** Biswa Sengupta (2026). *Self-Evolving Agents with Anytime-Valid Certificates*, `arXiv:2607.00871`. | Confines self-modification to a steering adapter/versioned harness around a frozen base model; uses anytime-valid confidence sequences/$e$-processes with verifier-in-the-loop oracles (e.g., self-authored reproduction tests) on SWE-bench. | Treats the verifier/oracle as unbiased for the certified safety/utility property; does not analyze correlated blind spots between a proxy screener and a biased secondary auditor. |
| **Prediction-Powered Inference (PPI) & Sequential PPI** | Angelopoulos, Bates, Fannjiang, Jordan, Zrnic (*Science* 2023); **PPI++** Angelopoulos, Duchi, Zrnic (`arXiv:2311.01453`); **Active Statistical Inference** Zrnic & Candès (`arXiv:2403.03208`); **AutoEval Done Right** Boyeau et al. (`arXiv:2403.07008`); **Prediction-Powered E-Values** Csillag, Struchiner, Goedert (ICML 2025, `arXiv:2502.04294`); **Anytime-Valid Bayes-Assisted PPI** Kilian, Cortinovis, Caron (NeurIPS 2025, `arXiv:2505.18000`). | Uses a large pool of cheap, arbitrarily biased ML/LLM proxy scores together with a small **exact gold-standard** labeled sample to construct valid (or anytime-valid) CIs and $e$-values while rectifying proxy bias. | **Crucial assumption:** the small audited/labeled sample is **unbiased gold truth** ($\mathbb{E}[Y_{\text{gold}}\mid X] = \mathbb{E}[Y_{\text{true}}\mid X]$). When the Stage-2 auditor itself has asymmetric bias *correlated* with Stage 1, PPI's debiasing guarantee collapses and selective proxy routing actively enriches biased updates. |
| **Game-Theoretic Statistics / SAVI / E-Values** | Waudby-Smith & Ramdas (*JRSS-B* 2024, 86(1):1-27, *Estimating means of bounded random variables by betting*); Ramdas, Grünwald, Vovk, Shafer (*Stat. Sci.* 2023, 38(4):576-601); Wang & Ramdas (*JRSS-B* 2022, 84(3):822-852, *False discovery rate control with e-values*). | Establishes nonnegative betting supermartingales, Ville's inequality, anytime-valid testing for bounded means, and arbitrary-dependence multiple testing (`e-BH`). | Supplies the foundational supermartingale and betting machinery used in Theorems 1 and 3; does not model correlated two-stage release-approval rules or cost-matched audit routing. |
| **AI Control & Correlated LLM Judges** | Greenblatt, Shlegeris et al. (*AI Control: Improving Safety Despite Intentional Subversion*, `arXiv:2312.06942`); correlated LLM-judge panels & cascaded judge evaluations (2024-2026). | Studies trusted monitoring under fixed human audit budgets (~2%) and observes qualitatively that correlated monitor/judge failures collapse effective panel size ($n_{\text{eff}}$) and undermine judge cascades. | Lacks anytime-valid sequential release-approval FWER/pDec guarantees, closed-form selection-amplification inversion thresholds ($\rho_{\text{harm}}^*, \rho_{\text{pareto}}^*$), minimax zero-TV power bounds, and cost-matched $(r^*, \rho^*)$ phase diagrams. |

### 1.2 Honest Novelty Audit (Steelmanning the Strongest Skeptical Reviewer)

- **What is NOT novel (must not be overclaimed):**
  1. Constructing a margin-shifted betting $e$-process $\prod (1 + \lambda(D_i - m_0))$ for a shifted composite null $\mathbb{E}[D] \le m_0$ is an elementary corollary of Waudby-Smith & Ramdas (2024) once $m_0$ is specified.
  2. Observing that data reuse between screening and testing induces post-selection inflation (Mechanism A2) is classical selective inference.
  3. Observing qualitatively that correlated judges reduce panel diversity is known in LLM-as-a-judge and AI Control.
- **Strongest competing explanation / refutation attempt:**
  A skeptical reviewer might argue: *"Isn't your breakdown just trivial bias in Stage 2? If Stage 2 is biased, of course an e-process breaks!"*
- **Why that refutation FAILS, and what IS genuinely new:**
  1. **Harmful vs. Exact-Null Separation (Theorem 1):** Even with a *uniformly biased* Stage 2 ($\beta_2 > 0$), exact-null validity breaks immediately ($\text{FWER}_{\mathcal{N}_0} \to 1$), **yet** harmful-update protection ($\delta_t \le -\Delta_{\text{harm}}$) remains *strictly anytime-valid* ($\le \alpha$) up to the exact margin $\beta_2 \le \Delta_{\text{harm}}$. This resolves a subtle empirical puzzle from our pilot (why 5% candidate-biased Stage 2 blew up SGM deployment-null FWER to `25.5%` while keeping Harmful FWER at `0.0%`).
  2. **Selection-Amplification Breakdown at Fixed Small Marginal Bias (Theorem 2):** Even when Stage 2 uses **100% fresh tasks** (zero data-reuse leakage) AND its **marginal average bias across harmful updates satisfies $b_2 \ll \Delta_{\text{harm}}$**, positive update-level error correlation $\rho$ causes selective Stage-1 screening to *enrich* Stage 2 with shared-blind-spot updates, and **making Stage 1 more accurate ($N_1 \uparrow$, $s_1/s_0 \uparrow$) makes the enrichment worse**. Above exact closed-form thresholds $\rho_{\text{harm}}^*$ and $\rho_{\text{pareto}}^*$, selective two-stage screening incurs **strictly higher unconditional harm** and **strictly worse beneficial-per-harm efficiency** than **uniform random auditing** at the same audit rate or same total budget.
  3. **Exact Zero-TV Minimax Ceiling & Sample-Inflation Law (Theorem 3):** No sequential or fixed-sample test can rescue power once $b_{\max} \ge \Delta_{\text{harm}} + \delta_{\text{ben}}$ (exact $TV = 0$ binary coupling), and any bias-robust shift $m_0$ pays an unavoidable KL sample-size inflation $\approx (\delta_{\text{ben}}/(\delta_{\text{ben}}-m_0))^2$.
  4. **Exact Cost-Matched $(r^*, \rho^*)$ Operating Window & The Expensive-Auditor Amplification Paradox (Theorem 4):** Under matched total budget $B = T c_1 N_1 + \mathbb{E}[M_{\text{aud}}](c_2 \bar{N}_2 + c_{\text{esc}})$, increasing Stage-2 cost ratio $r = c_2/c_1$ expands selective screening's *utility* advantage over both uniform random auditing ($r > r_{\text{util}}^*$) and reduced-sample single-stage Stage 2 ($r > r_{\text{single}}^*$), **yet simultaneously shrinks the safe correlation ceiling $\rho_{\text{harm}}^*(r)$**, creating a sharp, falsifiable 2D phase diagram where simpler baselines dominate outside $r > \max(r_{\text{util}}^*, r_{\text{single}}^*)$ and $\rho < \rho_{\text{harm}}^*(r)$.

---

## 2. Formal Two-Stage Release-Approval Model & Correlated-Error Mechanisms

### 2.1 Stream, Paired Outcomes, and Pipeline Architecture

Consider a sequential stream of $T$ candidate updates $t = 1, \dots, T$. Prior to update $t$, the full observable history (incumbent state, past routing decisions, past Stage-2 outcomes) is $\mathcal{G}_{t-1}$. Update $t$ has latent type $\theta_t$ determining true deployment success probabilities $(p_{\text{inc},t}, p_{\text{cand},t}) \in (0, 1)^2$ and true deployment effect:
$$\delta_t := p_{\text{cand},t} - p_{\text{inc},t} \in [-1, 1].$$
Updates partition into three disjoint classes:
- **Harmful** ($t \in \mathcal{H}$): $\delta_t \le -\Delta_{\text{harm}} < 0$ (benchmark value: $\Delta_{\text{harm}} = 0.05$).
- **Exact null** ($t \in \mathcal{N}_0$): $\delta_t = 0$. The composite deployment null is $\mathcal{N} := \mathcal{H} \cup \mathcal{N}_0$ ($\delta_t \le 0$).
- **Beneficial** ($t \in \mathcal{B}$): $\delta_t \ge \delta_{\text{ben}} > 0$ (benchmark value: $\delta_{\text{ben}} = 0.05$).

On each paired task $i$, let $Y_{\text{inc},t,i}^{\text{true}}, Y_{\text{cand},t,i}^{\text{true}} \in \{0,1\}$ denote true deployment outcomes with $D_{t,i}^{\text{true}} := Y_{\text{cand},t,i}^{\text{true}} - Y_{\text{inc},t,i}^{\text{true}} \in \{-1, 0, +1\}$ and $\mathbb{E}[D_{t,i}^{\text{true}} \mid \mathcal{G}_{t-1}, \theta_t] = \delta_t$.

1. **Stage 1 (Proxy screener):** Evaluates $N_1$ paired tasks, observing $D_{t,j}^{(1)} = \tilde{Y}_{\text{cand},t,j}^{(1)} - \tilde{Y}_{\text{inc},t,j}^{(1)} \in \{-1,0,+1\}$ and computing $S_{1,t} = \frac{1}{N_1}\sum_{j=1}^{N_1} D_{t,j}^{(1)}$. Update $t$ is routed to Stage 2 ($A_t = 1$) if $S_{1,t} \ge \tau$ and active audit budget permits (cumulative audits $\sum_{s<t} A_s < M_{\text{cap}}$ under FCFS, or epoch cap $M_{\text{cap}}(e(t))$ under epoch-stratified rollover). Otherwise $A_t = 0$ and update $t$ is rejected without Stage 2.
2. **Stage 2 (Sequential auditor):** If $A_t = 1$, Stage 2 evaluates up to $N_{\max}$ paired tasks sequentially, observing $D_{t,i}^{(2)} \in \{-1,0,+1\}$ adapted to $\mathcal{F}_{t,i} = \sigma(\mathcal{G}_{t-1}, S_{1,t}, D_{t,1}^{(2)}, \dots, D_{t,i}^{(2)})$. Define the **update-conditional Stage-2 asymmetric bias**:
   $$\beta_2(\theta_t, A_t=1) := \mathbb{E}\!\left[D_{t,i}^{(2)} - D_{t,i}^{\text{true}} \;\middle|\; \mathcal{G}_{t-1}, \theta_t, \mathcal{F}_{t,i-1}, A_t=1\right],$$
   so that the observed Stage-2 conditional drift is $\mu_2(\theta_t) := \mathbb{E}[D_{t,i}^{(2)} \mid \mathcal{G}_{t-1}, \theta_t, \mathcal{F}_{t,i-1}, A_t=1] = \delta_t + \beta_2(\theta_t, A_t=1)$.
3. **Betting E-Process Decision Rule:** Given predictable bets $\lambda_{t,i} \in [0, 1)$ (measurable w.r.t. $\mathcal{F}_{t,i-1}$) or a fixed prior $\nu$ on $[0, 1)$, Stage 2 constructs the wealth process:
   $$E_{t,i} := \prod_{m=1}^i \left(1 + \lambda_{t,m} D_{t,m}^{(2)}\right) \quad \text{(PACE-ONS)}, \qquad E_{t,i}^{\text{mix}} := \int_{[0,1)} \prod_{m=1}^i \left(1 + \lambda D_{t,m}^{(2)}\right)\, d\nu(\lambda) \quad \text{(SGM)}.$$
   At audited slot index $k = \sum_{s \le t} A_s \in \{1, \dots, M_{\text{cap}}\}$, update $t$ is approved at stopping time $\tau_t = \inf\{i \le N_{\max} : E_{t,i} \ge 1/\alpha_k\}$ (with $\inf \emptyset = \infty$, rejecting at $N_{\max}$):
   - **PACE-ONS:** constant per-decision threshold $\alpha_k \equiv \alpha$ (e.g., $1/\alpha = 20$).
   - **SGM (CTHS):** harmonic spending $\alpha_k = \frac{\alpha}{k H_{M_{\text{cap}}}}$ where $H_M = \sum_{j=1}^M \frac{1}{j}$, so $\sum_{k=1}^{M_{\text{cap}}} \alpha_k = \alpha$.

**Concrete Binary Error Parameterizations.**
- *Candidate-only asymmetric false-pass rate* $\eta_s \in [0, 1]$ (flips $Y_{\text{cand}}=0 \to 1$ w.p. $\eta_s$): $\beta_s(\theta_t) = \eta_s (1 - p_{\text{cand},t}) > 0$. (At $p_0=0.55, \eta_2=0.05$: exact null gets $\beta_2 = 0.05 \times 0.45 = +0.0225$; harmful $p_{\text{cand}}=0.50$ gets $\beta_2 = 0.05 \times 0.50 = +0.025$.)
- *Symmetric label-flip noise* $\epsilon_s \in [0, 1/2)$ (flips both $Y_{\text{inc}}, Y_{\text{cand}}$ independently w.p. $\epsilon_s$): $\mathbb{E}[D^{(s)}] = (1 - 2\epsilon_s)\delta_t$, so $\beta_s(\theta_t) = -2\epsilon_s \delta_t$. This preserves $\text{sign}(\mu_2) = \text{sign}(\delta_t)$ (preserving exact-null and harmful validity) while shrinking beneficial signal by $(1 - 2\epsilon_s)$.

### 2.2 Two Mechanistically Distinct Correlated-Error Models

At fixed marginal error rates $(b_1, b_2)$, Stage-1 and Stage-2 errors can correlate through two fundamentally different mechanisms:

- **Mechanism A: Task-Level Shared Blind Spot (Fresh vs. Reused Tasks):**
  Tasks carry a latent stratum $Z_i \in \{0, 1\}$ (prevalence $w$) on which both Stage 1 and Stage 2 suffer candidate false passes, inducing positive per-task error correlation $\rho_{\text{task}} = \text{Corr}(E_{1,i}, E_{2,i}) > 0$ where $E_{s,i} = D_i^{(s)} - D_i^{\text{true}}$.
  - *Subcase A1 (Fresh tasks in Stage 2, overlap $\gamma = 0$):* Conditional on update $\theta_t$, Stage-2 draws are independent of $S_{1,t}$. Thus $\rho_{\text{task}}$ enters Stage 2 **only** through the marginal shift $\beta_2(\theta_t) = \mathbb{E}[E_{2,i} \mid \theta_t]$; varying $\rho_{\text{task}}$ at fixed marginal $(b_1, b_2)$ has **zero** effect on Stage 2!
  - *Subcase A2 (Reused tasks, overlap fraction $\gamma \in (0, 1]$):* Stage 2 reuses $\gamma N_1$ tasks already scored in Stage 1. Conditioning on $S_{1,t} \ge \tau$ leaks both task sampling variance and shared task errors into Stage 2 (Proposition 2.1).
- **Mechanism B: Update-Level Shared Blind Spot (Fresh Stage-2 Tasks, $\gamma = 0$):**
  Even with **100% fresh independent Stage-2 tasks**, harmful updates $t \in \mathcal{H}$ carry a latent bivariate blind-spot indicator $(V_{1,t}, V_{2,t}) \in \{0,1\}^2$ (with $S_{1,t} \perp V_{2,t} \mid V_{1,t}$ and Stage-2 tasks $\perp S_{1,t} \mid V_{2,t}$):
  - Marginal prevalences $\pi_1 = \mathbb{P}(V_{1,t}=1)$ and $\pi_2 = \mathbb{P}(V_{2,t}=1)$, conditional biases $\beta_s(1) = \bar{b}_s > 0$ and $\beta_s(0) = 0$, fixing marginal expected biases across harmful updates at $b_1 = \pi_1 \bar{b}_1$ and $b_2 = \pi_2 \bar{b}_2$.
  - **Update-level error correlation** $\rho := \text{Corr}(V_{1,t}, V_{2,t}) \in [\rho_{\min}, \rho_{\max}]$, so the joint shared-blind-spot probability is:
    $$\pi_{11}(\rho) := \mathbb{P}(V_{1,t}=1, V_{2,t}=1) = \pi_1 \pi_2 + \rho\sqrt{\pi_1(1-\pi_1)\pi_2(1-\pi_2)},$$
    with Fréchet-Hoeffding bounds $\rho_{\min} = \max\!\left(-\sqrt{\frac{\pi_1\pi_2}{(1-\pi_1)(1-\pi_2)}}, -\sqrt{\frac{(1-\pi_1)(1-\pi_2)}{\pi_1\pi_2}}\right)$ and $\rho_{\max} = \min\!\left(\sqrt{\frac{\pi_1(1-\pi_2)}{(1-\pi_1)\pi_2}}, \sqrt{\frac{\pi_2(1-\pi_1)}{(1-\pi_2)\pi_1}}\right)$.

---

## 3. Main Theorems, Proofs, and Numerical Verification

### Theorem 1 (Harmful vs. Exact-Null Separation & Harm-Protection Margin Condition)

Let $E_{t,i}$ be any nonnegative linear betting $e$-process (or convex mixture thereof) with predictable bets $\lambda_{t,i} \in [0, 1)$ applied to fresh Stage-2 observations $D_{t,i}^{(2)} \in [-1, 1]$.

1. **(a) Anytime-Valid Harm-Protection Margin Condition (Sufficiency).** Suppose for every update $t \in \mathcal{H}$ routed to Stage 2 ($A_t = 1$), the update-conditional Stage-2 asymmetric bias satisfies
   $$\beta_2(\theta_t, A_t=1) \;\le\; -\delta_t \qquad \big(\text{in particular, } \beta_2(\theta_t, A_t=1) \le \Delta_{\text{harm}}\big). \tag{1}$$
   Then $(E_{t,i})_{i=0}^{N_{\max}}$ is a nonnegative supermartingale with $E_{t,0} = 1$ under $\mathbb{P}(\cdot \mid \mathcal{G}_{t-1}, \theta_t, A_t=1)$, and:
   - *(Per-decision control, PACE):* $\mathbb{P}(\exists\, i \le N_{\max}: E_{t,i} \ge 1/\alpha \mid \mathcal{G}_{t-1}, \theta_t, A_t=1) \le \alpha$.
   - *(Stream-wide FWER control, SGM-CTHS):* Under any predictable audit-cap rule with $\sum_{k=1}^{M_{\text{cap}}} \alpha_k \le \alpha$,
     $$\text{FWER}_{\text{harm}} := \mathbb{P}\!\left(\exists\, t \in \mathcal{H} : A_t=1,\; \max_{i \le N_{\max}} E_{t,i} \ge \frac{1}{\alpha_{k(t)}}\right) \;\le\; \sum_{k=1}^{M_{\text{cap}}} \alpha_k \;\le\; \alpha.$$
2. **(b) Exact-Null Breakdown (Zero Margin).** For any exact-null update $t \in \mathcal{N}_0$ ($\delta_t = 0$), ANY strictly positive bias $\beta_2(\theta_t, A_t=1) > 0$ yields $\mu_2 = \beta_2 > 0$, violating the supermartingale property. Moreover, for any betting rule achieving positive asymptotic log-wealth rate $g(\beta_2) > 0$ (including any fixed grid containing $\lambda \in (0, \frac{2\beta_2}{\mathbb{E}[(D^{(2)})^2]})$ and ONS with $\lambda_{\max} > 0$),
   $$\lim_{N_{\max} \to \infty} \mathbb{P}\!\left(\exists\, i \le N_{\max} : E_{t,i} \ge 1/\alpha_k \;\middle|\; \theta_t, A_t=1\right) = 1.$$
3. **(c) Sharpness for Harmful Updates (Necessity for Large $N_{\max}$).** Conversely, for any harmful update with $\beta_2(\theta_t, A_t=1) > -\delta_t$, $\mu_2 = \delta_t + \beta_2 > 0$, so the approval probability converges to $1$ as $N_{\max} \to \infty$. Thus $\beta_2 \le -\delta_t$ is sharp.

**Proof.**
*(a)* For a single predictable betting process, $D_{t,i}^{(2)} \in [-1,1]$ and $\lambda_{t,i} \in [0,1)$ imply $1 + \lambda_{t,i} D_{t,i}^{(2)} > 0$, hence $E_{t,i} > 0$. By $\mathcal{F}_{t,i-1}$-measurability of $\lambda_{t,i}$ and (1):
$$\mathbb{E}[E_{t,i} \mid \mathcal{G}_{t-1}, \theta_t, \mathcal{F}_{t,i-1}, A_t=1] = E_{t,i-1}\Big(1 + \lambda_{t,i}\underbrace{(\delta_t + \beta_2(\theta_t, A_t=1))}_{\le\, 0}\Big) \le E_{t,i-1}.$$
By Tonelli's theorem, convex mixtures $\int E_{t,i}(\lambda)\, d\nu(\lambda)$ inherit the nonnegative supermartingale property. Ville's inequality gives $\mathbb{P}(\max_{i \le N_{\max}} E_{t,i} \ge 1/\alpha_k \mid \mathcal{G}_{t-1}, \theta_t, A_t=1) \le \alpha_k$. For stream-wide CTHS FWER, let $T_k := \inf\{t \le T : \sum_{s \le t} A_s = k\}$ (with $\inf \emptyset = \infty$) be the random stream index of the $k$-th audited update. Notice $\{T_k = t\} \in \sigma(\mathcal{G}_{t-1}, S_{1,t})$ and $A_{T_k} = 1$ on $\{T_k \le T\}$. By union bound over $k = 1, \dots, M_{\text{cap}}$ and the tower property:
$$\text{FWER}_{\text{harm}} \le \sum_{k=1}^{M_{\text{cap}}} \mathbb{E}\!\left[\mathbf{1}\{T_k \le T,\; T_k \in \mathcal{H}\}\,\mathbb{P}\!\left(\max_{i \le N_{\max}} E_{T_k, i} \ge \frac{1}{\alpha_k} \;\middle|\; \mathcal{G}_{T_k-1}, \theta_{T_k}, A_{T_k}=1\right)\right] \le \sum_{k=1}^{M_{\text{cap}}} \alpha_k \le \alpha.$$
*(b)-(c)* Suppose $\mu_2 = \delta_t + \beta_2 > 0$ on i.i.d. fresh tasks $D_{t,i}^{(2)}$ with second moment $v_2 = \mathbb{E}[(D^{(2)})^2] \in (0, 1]$. For any fixed $\lambda \in (0, 1)$, Taylor's remainder on $\log(1+x) \ge x - x^2$ for $x \ge -1/2$ gives for $\lambda \in (0, \min(1/2, \mu_2 / v_2))$:
$$\mathbb{E}[\log(1 + \lambda D^{(2)})] \ge \lambda \mu_2 - \lambda^2 v_2 > 0.$$
By the Strong Law of Large Numbers, $\frac{1}{N}\log E_{t,N}(\lambda) \to \mathbb{E}[\log(1+\lambda D^{(2)})] > 0$ a.s. For any mixture assigning positive weight $w_\lambda > 0$ to such a $\lambda$, $\log E_{t,N}^{\text{mix}} \ge \log w_\lambda + \log E_{t,N}(\lambda) \to +\infty$ a.s. For ONS, standard logarithmic regret against the best fixed $\lambda^* \in [0, \lambda_{\max}]$ gives $\log E_{t,N}^{\text{ONS}} \ge \log E_{t,N}(\lambda^*) - O(\log N) \to +\infty$ a.s. Hence $\mathbb{P}(\max_{i \le N_{\max}} E_{t,i} \ge 1/\alpha_k) \to 1$. $\square$

**Numerical Verification (Theorem 1, $p_0=0.55$, $\Delta_{\text{harm}}=0.05$, $N_{\max}=1000$ PACE / $1200$ SGM, $3000$ MC trials; CTHS $M_{\text{cap}}=7$, $1000$ streams):**

| Stage-2 Bias $\beta_2$ | Harm Margin $\Delta_{\text{harm}}-\beta_2$ | Exact-Null PACE ($\alpha=0.05$) | Exact-Null SGM Slot 1 ($\alpha_1=0.0193$) | Harmful PACE ($\alpha=0.05$) | Harmful SGM Slot 1 ($\alpha_1=0.0193$) | Worst-Case Stream CTHS Harm FWER ($\alpha=0.05$) |
|---:|---:|---:|---:|---:|---:|---:|
| `0.0000` | `+0.0500` | `0.032` | `0.010` | `0.0000` | `0.0000` | `0.0000` |
| `0.0225` *(5% FP on null)* | `+0.0275` | **`0.205`** | **`0.179`** | `0.0047` | `0.0003` | N/A |
| `0.0250` *(5% FP on harm)* | `+0.0250` | `0.241` | `0.226` | `0.0050` | `0.0003` | `0.0000` |
| `0.0500` *(Exact boundary)* | `0.0000` | `0.757` | `0.787` | **`0.0307`** | **`0.0117`** | **`0.0230`** |
| `0.0600` *(Margin broken)* | `-0.0100` | `0.894` | `0.939` | **`0.0680`** | **`0.0383`** | **`0.0940`** |
| `0.0750` | `-0.0250` | `0.982` | `0.995` | **`0.2037`** | **`0.1920`** | **`0.5500`** |

*Takeaway:* Theorem 1 completely explains the pilot's empirical finding: at 5% candidate-biased Stage 2 ($\beta_2 = 0.0225$ on exact nulls, $0.025$ on harmful updates), exact-null approval jumps immediately above $\alpha$ (driving stream-wide deployment-null FWER to 20% to 25.5%), whereas harmful updates still enjoy a `+2.5pp` safety margin and remain strictly controlled until $\beta_2$ crosses $\Delta_{\text{harm}} = 0.05$.

---

### Theorem 2 (Selection-Amplification Breakdown Under Update-Level Correlated Blind Spots)

Under **Mechanism B** (100% fresh Stage-2 tasks, $\gamma = 0$) with fixed marginal blind-spot parameters $(\pi_1, \pi_2, \bar{b}_1, \bar{b}_2)$ such that marginal Stage-2 bias is small ($b_2 = \pi_2 \bar{b}_2 < \Delta_{\text{harm}}$) while blind-spot conditional bias breaches the harm margin ($\bar{b}_2 > \Delta_{\text{harm}}$), let $s_1 := \mathbb{P}(S_{1,t} \ge \tau \mid V_{1,t}=1, t \in \mathcal{H}) > s_0 := \mathbb{P}(S_{1,t} \ge \tau \mid V_{1,t}=0, t \in \mathcal{H})$ and $s_{\text{ben}} := \mathbb{P}(S_{1,t} \ge \tau \mid t \in \mathcal{B})$. Let $\psi_2(v) := \mathbb{P}(\text{Stage 2 approves} \mid V_{2,t}=v, A_t=1, t \in \mathcal{H})$ with $\psi_2(0) \le \alpha$ and $\psi_2(1) \gg \alpha$, and let $\phi_{\text{slot}} \in (0, 1]$ denote the slot-availability probability under random update ordering.

1. **(a) Exact Conditional Enrichment Identity.** For any Stage-1-selected harmful update,
   $$\mathbb{P}(V_{2,t}=1 \mid S_{1,t} \ge \tau, t \in \mathcal{H}) \;=\; \pi_2 \;+\; \rho\,\sqrt{\pi_1(1-\pi_1)\pi_2(1-\pi_2)}\,\frac{s_1 - s_0}{\pi_1 s_1 + (1-\pi_1) s_0}. \tag{2}$$
   Consequently, the conditional expected Stage-2 bias among selected harmful updates is:
   $$\mathbb{E}[\beta_2(V_{2,t}) \mid S_{1,t} \ge \tau, t \in \mathcal{H}] \;=\; b_2 \;+\; \rho\,\bar{b}_2\sqrt{\pi_1(1-\pi_1)\pi_2(1-\pi_2)}\,\frac{s_1 - s_0}{\pi_1 s_1 + (1-\pi_1) s_0}. \tag{3}$$
   Notice that (2)-(3) are strictly increasing in $\rho$ **and strictly increasing in Stage-1 discrimination $s_1 / s_0$**: making Stage 1 sharper ($N_1 \uparrow \implies s_0/s_1 \to 0$) drives enrichment to its ceiling $\pi_{11}(\rho)/\pi_1 = \pi_2 + \rho\sqrt{\frac{(1-\pi_1)\pi_2(1-\pi_2)}{\pi_1}}$, flipping conditional bias above $\Delta_{\text{harm}}$ even when marginal $b_2 \ll \Delta_{\text{harm}}$.
2. **(b) Continuous Positive-Association Generalization.** More generally, if update-level biases $(\beta_{1,t}, \beta_{2,t})$ are positively associated (e.g., positively correlated bivariate normal/copula) and $S_{1,t} = \delta_t + \beta_{1,t} + \varepsilon_{1,t}$ with independent noise $\varepsilon_{1,t}$, then $g_1(\beta_1) = \mathbb{P}(S_{1,t} \ge \tau \mid \beta_1)$ is increasing, so by the FKG/Chebyshev association inequality:
   $$\mathbb{E}[\beta_{2,t} \mid S_{1,t} \ge \tau, t \in \mathcal{H}] > \mathbb{E}[\beta_{2,t} \mid t \in \mathcal{H}], \qquad \mathbb{P}(\beta_{2,t} > \Delta_{\text{harm}} \mid S_{1,t} \ge \tau, t \in \mathcal{H}) > \mathbb{P}(\beta_{2,t} > \Delta_{\text{harm}} \mid t \in \mathcal{H}).$$
3. **(c) Unconditional Harm Inversion vs. Uniform Random Auditing.** Compare selective two-stage screening against uniform random auditing at rate $q_{\text{rand}} \in (0, 1]$ (which audits every update w.p. $q_{\text{rand}}$ independently of $(V_1, V_2)$). Neglecting the $O(\psi_2(0))$ safe-update term (the exact condition replaces $q_{\text{rand}}$ by $q_{\text{rand}} + \frac{1-\pi_2}{\pi_2}\frac{\psi_2(0)}{\psi_2(1)}(q_{\text{rand}} - \phi_{\text{slot}}\mathbb{P}(S_1 \ge \tau \mid V_2=0))$), selective screening incurs **strictly higher unconditional per-harmful-update approval probability** than uniform random auditing ($P_{\text{harm}}^{\text{sel}} > P_{\text{harm}}^{\text{rand}}$) whenever $\phi_{\text{slot}}\,\mathbb{P}(S_{1,t} \ge \tau \mid V_{2,t}=1) > q_{\text{rand}}$, equivalently:
   $$\rho \;>\; \rho_{\text{harm}}^*(q_{\text{rand}}) \;:=\; \frac{q_{\text{rand}}/\phi_{\text{slot}} - \big(\pi_1 s_1 + (1-\pi_1) s_0\big)}{(s_1 - s_0)\sqrt{\pi_1(1-\pi_1)(1-\pi_2)/\pi_2}}. \tag{4}$$
4. **(d) Pareto-Dominance Inversion (Beneficial-per-Harm Ratio).** Define the **Selective Lift Factor** $L(\rho) := \frac{s_{\text{ben}}}{\mathbb{P}(S_{1,t} \ge \tau \mid V_{2,t}=1)}$. Then $\frac{\text{Ben}^{\text{sel}}/\text{Harm}^{\text{sel}}}{\text{Ben}^{\text{rand}}/\text{Harm}^{\text{rand}}} \approx L(\rho)$ (exact as $\psi_2(0) \to 0$, for constant threshold $\alpha_k \equiv \alpha$). Whenever blind-spot harmful updates pass Stage 1 more easily than beneficial updates ($s_1 > s_{\text{ben}}$), selective screening suffers **strictly worse beneficial-per-harm efficiency** than uniform random auditing ($L(\rho) < 1$) whenever:
   $$\rho \;>\; \rho_{\text{pareto}}^* \;:=\; \frac{s_{\text{ben}} - \big(\pi_1 s_1 + (1-\pi_1) s_0\big)}{(s_1 - s_0)\sqrt{\pi_1(1-\pi_1)(1-\pi_2)/\pi_2}}. \tag{5}$$

**Proof.**
*(a)* By $S_{1,t} \perp V_{2,t} \mid V_{1,t}$ and Bayes' rule, $\mathbb{P}(V_2=1, S_1 \ge \tau) = \pi_{11} s_1 + (\pi_2 - \pi_{11}) s_0 = \pi_2 s_0 + \pi_{11}(s_1 - s_0)$ and $\mathbb{P}(S_1 \ge \tau) = \pi_1 s_1 + (1-\pi_1) s_0$. Subtracting $\pi_2$ gives $\frac{(\pi_{11} - \pi_1\pi_2)(s_1 - s_0)}{\pi_1 s_1 + (1-\pi_1) s_0}$; substituting $\pi_{11} - \pi_1\pi_2 = \rho\sqrt{\pi_1(1-\pi_1)\pi_2(1-\pi_2)}$ yields (2), and multiplying by $\bar{b}_2$ yields (3).
*(b)* Since $\beta_1 \mapsto g_1(\beta_1)$ and $\beta_2 \mapsto \beta_2$ (resp. $\mathbf{1}\{\beta_2 > \Delta_{\text{harm}}\}$) are nondecreasing, positive association gives $\text{Cov}(g_1(\beta_1), \beta_2) > 0$, hence $\mathbb{E}[\beta_2 g_1(\beta_1)]/\mathbb{E}[g_1(\beta_1)] > \mathbb{E}[\beta_2]$.
*(c)-(d)* Under random update ordering, $\mathbb{P}(A_t=1 \mid V_2=1) = \phi_{\text{slot}}\mathbb{P}(S_1 \ge \tau \mid V_2=1)$, where $\mathbb{P}(S_1 \ge \tau \mid V_2=1) = \frac{\pi_{11}}{\pi_2} s_1 + (1 - \frac{\pi_{11}}{\pi_2}) s_0 = [\pi_1 + \rho\sqrt{\frac{\pi_1(1-\pi_1)(1-\pi_2)}{\pi_2}}](s_1 - s_0) + s_0$. Solving $\phi_{\text{slot}}\mathbb{P}(S_1 \ge \tau \mid V_2=1) > q_{\text{rand}}$ yields (4); solving $\mathbb{P}(S_1 \ge \tau \mid V_2=1) > s_{\text{ben}}$ yields (5). $\square$

**Proposition 2.1 (Mechanism A1 Fresh Tasks vs. Mechanism A2 Task Reuse).**
Suppose update-level blind spots are absent ($V_1 = V_2 = 0$), and Stage 2 reuses a fraction $\gamma \in [0, 1]$ of the $N_1$ Stage-1 tasks (with remaining $N_{\max} - \gamma N_1$ fresh tasks). If $\gamma = 0$ (Mechanism A1), $D_{t,i}^{(2)} \perp S_{1,t} \mid \theta_t$, so task-level error correlation $\rho_{\text{task}}$ causes zero post-selection inflation beyond $\beta_2(\theta_t)$. If $\gamma > 0$ (Mechanism A2), conditioning on $S_{1,t} \ge \tau$ shifts the conditional mean of the reused Stage-2 tasks upward by $\text{Cov}(D^{(1)}, D^{(2)}) / \text{Var}(S_1) \cdot \mathbb{E}[S_1 - \mu_1 \mid S_1 \ge \tau] > 0$, breaking supermartingale validity even under an exact unbiased null ($\delta_t = 0, \beta_1 = \beta_2 = 0$).

**Numerical Verification (Theorem 2, $R=2000$ streams, $T=25$ [5H/15N/5B], $M_{\text{cap}}=7$, $N_1=500$, $N_{\max}=1000$, $\pi_1=\pi_2=0.20, \bar{b}_1=0.15, \bar{b}_2=0.10 \implies b_2 = 0.02 \ll \Delta_{\text{harm}}=0.05$; $s_1=0.999, s_0=0.000, s_{\text{ben}}=0.856$; analytical $\rho_{\text{harm}}^*(q=0.30)=0.125$, $\rho_{\text{pareto}}^*=0.821$):**

| Correlation $\rho$ | Enrichment $\mathbb{P}(V_2=1 \mid S_1\ge\tau)$ (Ana / MC) | Cond. Bias $\mathbb{E}[\beta_2 \mid S_1\ge\tau]$ | Harmful FWER (Sel / Uniform $M_{\text{cap}}=7$) | Per-Dec Harm (Sel / Uniform $M_{\text{cap}}=7$) | Ben / Harm Ratio (Sel / Uniform) |
|---:|---:|---:|---:|---:|---:|
| `-0.20` | `0.040 / 0.038` | `0.0040` | `2.7% / 17.3%` | `0.5% / 3.6%` | `122.7 / 6.29` |
| `0.00` | `0.200 / 0.199` | `0.0200` | `13.0% / 17.9%` | `2.6% / 3.9%` | `25.30 / 5.99` |
| `+0.25` *(> $\rho_{\text{harm}}^*$)* | `0.400 / 0.398` | `0.0400` | **`24.0% / 18.5%`** | **`5.2% / 4.0%`** | `12.82 / 5.78` |
| `+0.50` | `0.600 / 0.598` | **`0.0600`** | **`33.9% / 19.1%`** | **`7.7% / 4.2%`** | `8.61 / 5.51` |
| `+0.75` | `0.800 / 0.799` | **`0.0800`** | **`43.9% / 16.5%`** | **`10.3% / 3.5%`** | `6.47 / 6.44` |
| `+0.90` *(> $\rho_{\text{pareto}}^*$)* | `0.920 / 0.914` | **`0.0920`** | **`48.6% / 19.4%`** | **`12.2% / 4.1%`** | **`5.45 / 5.58`** |
| `+1.00` | `1.000 / 1.000` | **`0.1000`** | **`50.4% / 17.3%`** | **`12.5% / 3.7%`** | **`5.35 / 6.12`** |

*Mechanism A2 verification (exact unbiased null $\delta_t=0, \beta_1=\beta_2=0$, selected on $S_1 \ge 0.025$):* PACE-ONS conditional FP rate is `2.0%` at $\gamma=0.00$ (fresh), jumping to `8.1%` ($\gamma=0.25$), `9.9%` ($\gamma=0.50$), and `16.2%` ($\gamma=1.00$).

---

### Theorem 3 (Strongest Achievable Guarantee: Margin-Shifted E-Process & Minimax Power Collapse)

Suppose the practitioner assumes an upper bound $b_{\max} \in [0, 1)$ on the worst-case conditional Stage-2 asymmetric bias among audited null/harmful updates:
$$\sup_{t \in \mathcal{H}} \beta_2(\theta_t, A_t=1) \le b_{\max} \qquad \text{(or } \sup_{t \in \mathcal{N}} \beta_2(\theta_t, A_t=1) \le b_{\max}\text{)}.$$
Set the **shifted null threshold** $m_0 := \max(0, b_{\max} - \Delta_{\text{harm}})$ for $\Delta_{\text{harm}}$-harmful control only, or $m_0 := b_{\max}$ for full deployment-null (exact-null + harmful) control.

1. **(a) Margin-Shifted Betting E-Process (Strongest Achievable Anytime-Valid Guarantee).** Define
   $$E_{t,i}^{(m_0)} := \prod_{m=1}^i \Big(1 + \lambda_{t,m}\big(D_{t,m}^{(2)} - m_0\big)\Big), \qquad \lambda_{t,m} \in \left[0,\; \frac{1}{1 + m_0}\right), \tag{6}$$
   (or any convex mixture over $[0, \frac{1}{1+m_0})$). Because $D_{t,m}^{(2)} - m_0 \in [-1 - m_0,\, 1 - m_0]$, the bet cap $\lambda_{t,m} < \frac{1}{1+m_0}$ ensures strict nonnegativity $E_{t,i}^{(m_0)} > 0$. Whenever $\mathbb{E}[D_{t,m}^{(2)} \mid \mathcal{F}_{t,m-1}, A_t=1] \le m_0$, $(E_{t,i}^{(m_0)})_{i \ge 0}$ is a nonnegative supermartingale with $E_{t,0}^{(m_0)} = 1$, restoring exact anytime-valid per-decision control $\le \alpha$ (PACE) and stream-wide CTHS FWER $\le \alpha$ (SGM).
2. **(b) Minimax Tightness / Exact Zero-TV Indistinguishability.** Let $\mathcal{P}_{\text{harm}}(b_{\max})$ be the class of paired binary Stage-2 distributions generated by harmful updates ($\delta \le -\Delta_{\text{harm}}$) with asymmetric candidate false-pass bias $\beta_2 \in [0, b_{\max}]$, and let $P_{\text{ben}}$ be any unbiased beneficial distribution ($\delta = \delta_{\text{ben}} > 0$, paired disagreement $d_{\text{pair}} \in (\delta_{\text{ben}}, \min(p_{\text{inc}}+p_{\text{cand}}, 2-p_{\text{inc}}-p_{\text{cand}}))$).
   - **Harmful-vs-Beneficial Collapse:** Whenever $b_{\max} \ge \Delta_{\text{harm}} + \delta_{\text{ben}}$ (and for full deployment-null control, whenever $b_{\max} \ge \delta_{\text{ben}}$), there exists $P_{\text{harm}}^* \in \mathcal{P}_{\text{harm}}(b_{\max})$ (resp. $\mathcal{P}_{\text{null}}(b_{\max})$) such that
     $$\text{TV}\!\left(P_{\text{harm}}^*,\; P_{\text{ben}}\right) = 0 \qquad \text{(identical law on } \{-1, 0, +1\}\text{!)}.$$
     Hence **no test** $\phi$ (sequential or fixed-sample, of any $N_{\max} \le \infty$) with uniform Type-I error $\le \alpha$ on $\mathcal{P}_{\text{harm}}(b_{\max})$ can achieve power exceeding $\alpha$ on $P_{\text{ben}}$:
     $$\sup_{\phi : \sup_{P \in \mathcal{P}_{\text{harm}}(b_{\max})} \mathbb{E}_P[\phi] \le \alpha} \mathbb{E}_{P_{\text{ben}}}[\phi] \;=\; \alpha.$$
   - **Harmful-vs-Exact-Null Collapse:** Once $b_{\max} \ge \Delta_{\text{harm}}$, $\text{TV}(P_{\text{harm}}^*, P_{\text{null, unbiased}}) = 0$, so no test can distinguish harmful updates from unbiased exact nulls.
3. **(c) Exact KL Sample-Size Inflation Law.** For $0 \le m_0 < \delta_{\text{ben}}$, the optimal log-wealth growth rate on an unbiased beneficial update is $g^*(\delta_{\text{ben}}, m_0) := \max_{\lambda \in [0, 1/(1+m_0))} \mathbb{E}_{P_{\text{ben}}}[\log(1 + \lambda(D - m_0))] \approx \frac{(\delta_{\text{ben}} - m_0)^2}{2\sigma^2}$, yielding an unavoidable expected stopping-time / sample-size inflation factor:
   $$\mathcal{I}(m_0) := \frac{g^*(\delta_{\text{ben}}, 0)}{g^*(\delta_{\text{ben}}, m_0)} \;\approx\; \left(\frac{\delta_{\text{ben}}}{\delta_{\text{ben}} - m_0}\right)^2, \qquad \lim_{m_0 \uparrow \delta_{\text{ben}}} \mathcal{I}(m_0) = +\infty.$$

**Proof.**
*(a)* Identical to Theorem 1(a) using $1 + \lambda_{t,m}(D_{t,m}^{(2)} - m_0) \ge 1 - \lambda_{t,m}(1 + m_0) > 0$ and $\mathbb{E}[D_{t,m}^{(2)} - m_0 \mid \mathcal{F}_{t,m-1}] \le 0$.
*(b)* Let $P_{\text{ben}}$ have $(p_{+1}^B, p_{-1}^B)$ with $p_{+1}^B - p_{-1}^B = \delta_{\text{ben}}$. Take a harmful update with $p_{\text{cand}} = p_{\text{inc}} - \Delta_{\text{harm}}$ and candidate false-pass rate $\eta_2 = \frac{\Delta_{\text{harm}} + \delta_{\text{ben}}}{1 - p_{\text{cand}}} \in (0, 1)$ (giving bias $\beta_2 = \eta_2(1 - p_{\text{cand}}) = \Delta_{\text{harm}} + \delta_{\text{ben}} \le b_{\max}$). Set $q_{10} = \frac{p_{-1}^B}{1 - \eta_2}$, $q_{01} = q_{10} - \Delta_{\text{harm}}$, $q_{00} = (1 - p_{\text{cand}}) - q_{10}$, $q_{11} = 1 - q_{00} - q_{01} - q_{10}$. Under candidate false-pass flipping $Y_{\text{cand}}=0 \to 1$ w.p. $\eta_2$, the observed probabilities are $\tilde{p}_{-1} = (1-\eta_2)q_{10} = p_{-1}^B$ and $\tilde{p}_{+1} = q_{01} + \eta_2 q_{00} = (q_{10} - \Delta_{\text{harm}}) + \eta_2(1 - p_{\text{cand}} - q_{10}) = (1-\eta_2)q_{10} - \Delta_{\text{harm}} + (\Delta_{\text{harm}} + \delta_{\text{ben}}) = p_{-1}^B + \delta_{\text{ben}} = p_{+1}^B$. Thus $\text{TV}(P_{\text{harm}}^*, P_{\text{ben}}) = 0$, and for any test $\phi$, $\mathbb{E}_{P_{\text{ben}}}[\phi] = \mathbb{E}_{P_{\text{harm}}^*}[\phi] \le \alpha$. *(Exact feasibility verification at $p_{\text{inc}}=0.55, \Delta_{\text{harm}}=\delta_{\text{ben}}=0.05, d_{\text{pair}}=0.20$: $\eta_2 = 0.20$, $(q_{00}, q_{01}, q_{10}, q_{11}) = (0.40625, 0.04375, 0.09375, 0.45625) \in (0,1)^4$, $\text{TV} = 2.78 \times 10^{-17}$.)*
*(c)* Standard second-order expansion of $g^*(\delta_{\text{ben}}, m_0)$ around $\lambda = 0$ with variance $\sigma^2 = \text{Var}_{P_{\text{ben}}}(D) = d_{\text{pair}} - \delta_{\text{ben}}^2$. $\square$

**Corollary 3.1 (Finite-Sample Stream Risk Bound Under Partial Blind-Spot Prevalence).**
Under Mechanism B (when $\bar{b}_2 > \Delta_{\text{harm}}$ makes margin-shifting to $\bar{b}_2$ infeasible for power), the unshifted CTHS SGM decision rule satisfies the exact non-asymptotic risk decomposition:
$$\text{FWER}_{\text{harm}} \;\le\; \alpha \;+\; |\mathcal{H}|\,\phi_{\text{slot}}\,\psi_2(1)\Big[\big(\pi_1\pi_2 + \rho\sqrt{\pi_1(1-\pi_1)\pi_2(1-\pi_2)}\big) s_1 + \big(\pi_2 - \pi_{11}(\rho)\big) s_0\Big].$$
Non-blind-spot harmful updates ($V_2 = 0$) are strictly bounded by $\alpha$, while excess risk scales **linearly in $\rho$**!

**Numerical Verification (Theorem 3, $p_0=0.55, \delta_{\text{ben}}=0.05, N_{\max}=1000, \alpha=0.05, 3000$ MC trials):**

| Shift $m_0$ | Exact KL Inflation $\mathcal{I}(m_0)$ | Boundary Null FP ($\mathbb{E}[D]=m_0$: PACE / SGM) | Unbiased Beneficial Power (PACE / SGM) |
|---:|---:|---:|---:|
| `0.0000` | `1.00x` | `0.029 / 0.031` | `81.9% / 88.8%` |
| `0.0100` | `1.56x` | `0.034 / 0.026` | `61.3% / 68.8%` |
| `0.0225` *(5% null bias)* | `3.29x` | `0.026 / 0.025` | `31.1% / 38.8%` |
| `0.0250` | `3.98x` | `0.028 / 0.028` | `25.1% / 31.5%` |
| `0.0350` | `11.05x` | `0.036 / 0.035` | `12.0% / 14.4%` |
| `0.0500` *($= \delta_{\text{ben}}$)* | `∞` | `0.027 / 0.028` | **`2.9% / 2.7%`** ($\le \alpha$!) |
| `0.0600` | `∞` | `0.031 / 0.031` | **`1.6% / 0.9%`** |

---

### Theorem 4 (Exact Cost-Matched Comparison Boundaries $(r^*, \rho^*)$)

Model expected total per-stream audit cost as:
$$B \;=\; T\,c_1 N_1 \;+\; \mathbb{E}[M_{\text{aud}}]\,\big(c_2 \bar{N}_2 + c_{\text{esc}}\big),$$
with Stage-2/Stage-1 per-pair cost ratio $r := c_2 / c_1 > 0$, normalized escalation/latency cost $\tilde{c}_{\text{esc}} := c_{\text{esc}} / c_1 \ge 0$, realized audit share $\bar{q} := \mathbb{E}[M_{\text{aud}}]/T$, and expected Stage-2 sample size per audited update $\bar{N}_2^{\text{sel}}$ (selective) vs. $\bar{N}_2^{\text{rand}}$ (uniform). Normalize per-update budget in $c_1$-units: $C_{\text{sel}} = N_1 + \bar{q}(r \bar{N}_2^{\text{sel}} + \tilde{c}_{\text{esc}})$. Let $\kappa_\psi := \psi_2^{\text{sel}}(\text{ben}) / \psi_2^{\text{rand}}(\text{ben})$ ($\kappa_\psi = 1$ for PACE; $\kappa_\psi \ge 1$ for CTHS SGM due to smaller $M_{\text{cap}} < T$).

1. **(a) Cost-Matched Uniform Random Auditing ($N_1 = 0$, same $N_{\max}$).** Matching $q_{\text{rand}}(r \bar{N}_2^{\text{rand}} + \tilde{c}_{\text{esc}}) = C_{\text{sel}}$ yields:
   $$q_{\text{rand}}^{\text{match}}(r) \;=\; \min\!\left(1,\; \frac{N_1 + \bar{q}\big(r \bar{N}_2^{\text{sel}} + \tilde{c}_{\text{esc}}\big)}{r \bar{N}_2^{\text{rand}} + \tilde{c}_{\text{esc}}}\right). \tag{7}$$
   - *Utility Dominance Boundary:* Let $\Delta_{\text{eff}} := \kappa_\psi \phi_{\text{slot}} s_{\text{ben}} \bar{N}_2^{\text{rand}} - \bar{q}\bar{N}_2^{\text{sel}}$. If $\Delta_{\text{eff}} \le 0$, selective screening **never** beats uniform auditing on beneficial approvals for any $r > 0$. If $\Delta_{\text{eff}} > 0$, selective screening achieves strictly higher beneficial approvals iff:
     $$r \;>\; r_{\text{util}}^* \;:=\; \max\!\left(0,\; \frac{N_1 - \tilde{c}_{\text{esc}}\big(\kappa_\psi\phi_{\text{slot}} s_{\text{ben}} - \bar{q}\big)}{\kappa_\psi\phi_{\text{slot}} s_{\text{ben}} \bar{N}_2^{\text{rand}} - \bar{q}\bar{N}_2^{\text{sel}}}\right). \tag{8}$$
   - *Safety Boundary & The Expensive-Auditor Amplification Paradox:* Substituting $q_{\text{rand}}^{\text{match}}(r)$ into (4) yields the cost-matched correlation ceiling $\rho_{\text{harm}}^*(r) := \rho_{\text{harm}}^*(q_{\text{rand}}^{\text{match}}(r))$. Because $q_{\text{rand}}^{\text{match}}(r)$ is **strictly decreasing in $r$** (converging to $\bar{q}\bar{N}_2^{\text{sel}}/\bar{N}_2^{\text{rand}}$ as $r \to \infty$), **making Stage 2 more expensive ($r \uparrow$) improves selective screening's utility advantage while strictly TIGHTENING its safe correlation ceiling $\rho_{\text{harm}}^*(r)$**!
2. **(b) Cost-Matched Reduced-Sample Single-Stage Stage 2 ($q = 100\%, N_1 = 0$, reduced cap $N_{\max}^{\text{red}}$).** Matching $r\,\mathbb{E}[N_2(N_{\max}^{\text{red}})] + \tilde{c}_{\text{esc}} = C_{\text{sel}}$ gives feasible average Stage-2 sample budget per update:
   $$\bar{N}_2^{\text{red}}(r) \;=\; \bar{q}\bar{N}_2^{\text{sel}} + \frac{N_1 - (1 - \bar{q})\tilde{c}_{\text{esc}}}{r}. \tag{9}$$
   Single-stage Stage 2 is infeasible if $(1-\bar{q})\tilde{c}_{\text{esc}} \ge N_1 + r\bar{q}\bar{N}_2^{\text{sel}}$. Otherwise, because sequential betting power $\psi_2(\delta_{\text{ben}}; N_{\max}^{\text{red}})$ drops sharply once $N_{\max}^{\text{red}}$ falls below the Wald/KL crossing scale $N_{\text{cross}} \approx \frac{\log(1/\alpha)}{g^*(\delta_{\text{ben}}, 0)}$, there exists a critical cost ratio $r_{\text{single}}^*$ such that:
   - For $r < r_{\text{single}}^*$: reduced-sample single-stage Stage 2 achieves **higher beneficial power AND zero Stage-1 enrichment** (strictly safer under $\rho > 0$)!
   - For $r > r_{\text{single}}^*$: selective two-stage screening wins on beneficial power by concentrating samples onto $M_{\text{cap}}$ candidates, provided $\rho < \rho_{\text{harm}}^*(r)$.
3. **(c) Exact Safe & Cost-Effective Operating Window.** Selective two-stage screening improves utility over both cost-matched baselines without suffering selection-amplified harm degradation **if and only if**:
   $$r > \max(r_{\text{util}}^*, r_{\text{single}}^*) \qquad \text{AND} \qquad \Big(b_{\max} \le \Delta_{\text{harm}} \;\;\text{or}\;\; \rho < \rho_{\text{harm}}^*(r)\Big). \tag{10}$$

**Numerical Verification (Theorem 4, PACE-ONS, $N_1=500, N_{\max}=1000, \tilde{c}_{\text{esc}}=0$, $\pi_1=\pi_2=0.20, \bar{b}_1=0.15, \bar{b}_2=0.10$; critical ratios $r_{\text{util}}^* = 0.89$ [$0.84$ at $\tilde{c}_{\text{esc}}=50$, $0.68$ at $\tilde{c}_{\text{esc}}=200$], $r_{\text{single}}^* = 1.00$):**

| Cost Ratio $r = c_2/c_1$ | Cost-Matched $q_{\text{rand}}^{\text{match}}$ | Cost-Matched Single-Stage $N_{\max}^{\text{red}}$ | Beneficial Approval (Sel / Rand / Single-Red) | Per-Dec Harm (Sel@$\rho=.75$ / Sel@$\rho=1$ / Rand / Single-Red) | Safe Correlation Ceiling $\rho_{\text{harm}}^*(r)$ | Winning Regime |
|---:|---:|---:|---:|---:|---:|---|
| `0.5` | `1.000` | `1000` | `0.670 / 0.814 / 0.815` | `0.103 / 0.125 / 0.141 / 0.140` | `+1.059` | Single-stage & Uniform dominate utility |
| `1.0` | `0.747` | `724` | `0.670 / 0.609 / 0.669` | `0.103 / 0.125 / 0.105 / 0.112` | `+0.728` | Reduced Single-Stage ties utility, safer at $\rho > 0.75$ |
| `1.5` | `0.557` | `527` | `0.670 / 0.454 / 0.530` | `0.103 / 0.125 / 0.078 / 0.085` | `+0.480` | Selective wins utility; fails safety if $\rho > 0.48$ |
| `2.0` | `0.463` | `431` | `0.670 / 0.377 / 0.448` | `0.103 / 0.125 / 0.065 / 0.073` | `+0.355` | Selective wins utility; fails safety if $\rho > 0.36$ |
| `5.0` | `0.292` | `265` | `0.670 / 0.238 / 0.271` | `0.103 / 0.125 / 0.041 / 0.046` | `+0.132` | **2.5x-3.0x higher harm** at $\rho \ge 0.75$! |
| `10.0` | `0.235` | `211` | `0.670 / 0.191 / 0.211` | `0.103 / 0.125 / 0.033 / 0.036` | `+0.057` | **3.1x-3.8x higher harm** at $\rho \ge 0.75$! |
| `50.0` | `0.189` | `169` | `0.670 / 0.154 / 0.165` | `0.103 / 0.125 / 0.027 / 0.030` | **`-0.002`** | **3.8x-4.6x higher harm** at $\rho \ge 0.75$! |

---

## 4. Testable vs. Untestable Assumptions & Falsifiable Predictions for Experiments

### 4.1 Auditability Classification

| Auditability Tier | Quantities / Assumptions | Diagnostic Method | What Remains Unidentifiable |
|---|---|---|---|
| **Tier 1: Testable from paired Stage-1 / Stage-2 traces alone** *(no gold oracle)* | Cost ratio $r = c_2/c_1$, escalation cost $\tilde{c}_{\text{esc}}$, Stage-1 pass rate $\hat{q}$, audit slot exhaustion / front-loaded ordering drift, Stage-1/Stage-2 score correlation, and **relative bias difference** $\beta_1 - \beta_2$ (from $D^{(1)} - D^{(2)}$ on audited updates). | Online monitoring of audit queue arrival rate, epoch utilization, and paired discrepancy $S_{1,t} - \hat{\mu}_{2,t}$. | **Cannot identify $\beta_2$ alone!** If Stage 1 and Stage 2 share the exact same blind spot ($\beta_1 = \beta_2 > \Delta_{\text{harm}}$), their paired difference is **zero** ($\beta_1 - \beta_2 = 0$), looking deceptively well-calibrated! |
| **Tier 2: Testable ONLY with an independent labeled gold calibration set** *(gold oracle $Y^{\text{true}}$ on calibration updates)* | Marginal biases $(b_1, b_2)$, empirical blind-spot prevalence $\pi_2$, update-level correlation $\rho$ on known failure families, and empirical selection amplification $\hat{\beta}_2(A_t=1) - \hat{\beta}_2(\text{uniform})$. | Audit a uniformly random calibration subset AND a Stage-1-selected calibration subset against gold $Y^{\text{true}}$; test $H_0: \beta_2(S_1 \ge \tau) \le \beta_2(\text{uniform})$. | Valid only for failure modes represented in the calibration distribution (in-distribution). |
| **Tier 3: Fundamentally untestable without a live deployment gold oracle** | Worst-case bias ceiling $b_{\max} = \sup_{t \in \mathcal{H}} \beta_2(\theta_t, A_t=1)$ on **novel/adversarial** unseen failure modes; zero exact-null bias $\beta_2(\mathcal{N}_0) = 0$; out-of-distribution shared blind spots under adaptive candidate optimization (Goodharting against both stages). | None from offline or proxy traces; requires post-deployment canary monitoring / shadow rollback or margin-shifted conservatism (at the Theorem 3 power price). | Zero-TV indistinguishability (Theorem 3b) proves no statistical test on $(D^{(1)}, D^{(2)})$ alone can detect a novel shared blind spot with $\beta_2 \ge \Delta_{\text{harm}} + \delta_{\text{ben}}$. |

### 4.2 Direct Falsifiable Predictions for the `v2` Experimental Suite

1. **Sharp Harm Margin Cliff (Theorem 1):** Holding $\Delta_{\text{harm}} = 0.05$, sweep Stage-2 asymmetric bias $\beta_2 \in [0, 0.08]$: exact-null FWER rises immediately for $\beta_2 > 0$, while Harmful FWER stays $\le \alpha$ for all $\beta_2 \le 0.05$ and crosses $\alpha$ immediately above $\beta_2 = 0.05$.
2. **Correlation Sweep at Fixed Marginals (Theorem 2):** Hold $(b_1, b_2)$ fixed with $b_2 = 0.02 \ll \Delta_{\text{harm}} = 0.05$ and sweep $\rho \in [-0.2, 1.0]$ across fresh Stage-2 tasks: selective screening's Harmful FWER should cross uniform random auditing right near $\rho_{\text{harm}}^*$ and invert on `Ben/Harm` right near $\rho_{\text{pareto}}^*$, while *increasing* $N_1$ (sharper Stage 1) should *worsen* harm at high $\rho$.
3. **Fresh vs. Reused Task Separation (Proposition 2.1):** Sweeping overlap $\gamma \in \{0, 0.25, 0.5, 1.0\}$ under an unbiased exact null must show valid $\le \alpha$ FP at $\gamma = 0$ and monotonic blowup for $\gamma > 0$.
4. **Margin-Shifted Power Cliff (Theorem 3):** Deploying $E_{t,i}^{(m_0)}$ with $\lambda \in [0, 1/(1+m_0))$ must restore strict $\le \alpha$ FWER at the boundary $\beta_2 = m_0$ while reproducing the KL sample-size inflation curve $\mathcal{I}(m_0)$ and power collapse to $\le \alpha$ at $m_0 = \delta_{\text{ben}}$.
5. **Cost-Matched 2D Phase Diagram in $(r, \rho)$ (Theorem 4):** Comparing (i) Selective Two-Stage, (ii) Cost-Matched Uniform Random Auditing, and (iii) Cost-Matched Reduced-Sample Single-Stage Stage 2 across $r \in [0.5, 50]$ and $\rho \in [0, 1]$ (plus $\tilde{c}_{\text{esc}} > 0$, workload shift, and front-loaded ordering with FCFS vs. epoch rollover) must reproduce both boundaries $r > \max(r_{\text{util}}^*, r_{\text{single}}^*)$ and $\rho < \rho_{\text{harm}}^*(r)$, explicitly preserving the null/negative regions where simpler baselines win!
