#!/usr/bin/env python3
"""Numerical verification of the mathematical theory for correlated two-stage sequential release gates.

Verifies:
  1. Theorem 1: Harmful vs. Exact-Null Separation & Harm-Protection Margin Condition
  2. Theorem 2: Selection-Amplification Breakdown (Update-Level Correlated Blind Spots)
                + Mechanism A1 (Fresh) vs A2 (Reused Tasks)
  3. Theorem 3: Margin-Shifted Betting E-Process, Exact Zero-TV Indistinguishability,
                and Sample-Size Inflation / Power Collapse
  4. Theorem 4: Exact Cost-Matched Comparison Boundaries (r*, rho*) vs.
                Cost-Matched Uniform Random Auditing & Reduced-Sample Single-Stage Stage 2
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Core paired binary outcome sampler & betting e-processes
# ---------------------------------------------------------------------------

def paired_probs(p_inc: float, p_cand: float, target_d_pair: float = 0.20) -> Tuple[float, float, float, float]:
    """Return (q00, q01, q10, q11) for (Y_inc, Y_cand) with given marginals and disagreement."""
    delta = p_cand - p_inc
    d_min = abs(delta)
    d_max = min(p_inc + p_cand, 2.0 - p_inc - p_cand)
    d = min(max(target_d_pair, d_min + 1e-9), d_max - 1e-9)
    q01 = 0.5 * (d + delta)
    q10 = 0.5 * (d - delta)
    q11 = p_inc - q10
    q00 = 1.0 - q11 - q01 - q10
    assert min(q00, q01, q10, q11) >= -1e-12, (q00, q01, q10, q11)
    return max(0.0, q00), max(0.0, q01), max(0.0, q10), max(0.0, q11)


def sample_paired_diff(
    rng: np.random.Generator,
    n_trials: int,
    n_tasks: int,
    p_inc: float,
    p_cand: float,
    eta_cand_fp: float = 0.0,
    target_d_pair: float = 0.20,
) -> np.ndarray:
    """Sample paired differences D = Y_cand_obs - Y_inc_obs in {-1, 0, +1} of shape (n_trials, n_tasks).
    Candidate-only false-pass probability eta_cand_fp flips Y_cand=0 -> 1 with prob eta_cand_fp.
    """
    q00, q01, q10, q11 = paired_probs(p_inc, p_cand, target_d_pair)
    # After flipping Y_cand=0 -> 1 w.p. eta_cand_fp:
    # D = +1 occurs from (0,1) always, plus (0,0) w.p. eta
    # D = -1 occurs from (1,0) w.p. (1 - eta)
    # D = 0  occurs from remainder
    p_plus = q01 + eta_cand_fp * q00
    p_minus = (1.0 - eta_cand_fp) * q10
    u = rng.random((n_trials, n_tasks))
    d = np.zeros((n_trials, n_tasks), dtype=np.int8)
    d[u < p_plus] = 1
    d[(u >= p_plus) & (u < p_plus + p_minus)] = -1
    return d


def sgm_grid_eprocess_cross(
    d_batch: np.ndarray,
    threshold: float,
    m0: float = 0.0,
    lambdas: Tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40),
) -> Tuple[np.ndarray, np.ndarray]:
    """Run uniform mixture of linear betting e-processes for H0: E[D] <= m0.
    Returns (crossed: bool[n_trials], stop_time: int[n_trials]).
    """
    n_trials, n_tasks = d_batch.shape
    lam_cap = 0.99 / (1.0 + m0)
    lams = np.array([min(l, lam_cap) for l in lambdas], dtype=np.float64)
    # Process in chunks for memory efficiency
    log_w = np.zeros((n_trials, len(lams)), dtype=np.float64)
    crossed = np.zeros(n_trials, dtype=bool)
    stop_t = np.full(n_trials, n_tasks, dtype=np.int32)
    log_thresh = math.log(threshold)

    shifted = d_batch.astype(np.float64) - m0
    active = np.ones(n_trials, dtype=bool)
    for i in range(n_tasks):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        x = shifted[idx, i][:, None]  # (k, 1)
        factors = 1.0 + x * lams[None, :]
        # Guard numerical precision
        log_w[idx] += np.log(np.maximum(factors, 1e-300))
        # log mean exp over lambdas
        lw = log_w[idx]
        m = np.max(lw, axis=1)
        log_e = m + np.log(np.mean(np.exp(lw - m[:, None]), axis=1))
        hit = log_e >= log_thresh
        if np.any(hit):
            hit_idx = idx[hit]
            crossed[hit_idx] = True
            stop_t[hit_idx] = i + 1
            active[hit_idx] = False
    return crossed, stop_t


def pace_ons_eprocess_cross(
    d_batch: np.ndarray,
    threshold: float = 20.0,
    m0: float = 0.0,
    lam0: float = 0.15,
    a0: float = 1.0,
    lam_max: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run PACE-ONS adaptive betting e-process for H0: E[D] <= m0.
    Returns (crossed: bool[n_trials], stop_time: int[n_trials]).
    """
    n_trials, n_tasks = d_batch.shape
    eff_lam_max = min(lam_max, 0.95 / (1.0 + m0))
    lam = np.full(n_trials, min(lam0, eff_lam_max), dtype=np.float64)
    acc = np.full(n_trials, a0, dtype=np.float64)
    log_e = np.zeros(n_trials, dtype=np.float64)
    crossed = np.zeros(n_trials, dtype=bool)
    stop_t = np.full(n_trials, n_tasks, dtype=np.int32)
    log_thresh = math.log(threshold)

    shifted = d_batch.astype(np.float64) - m0
    active = np.ones(n_trials, dtype=bool)
    for i in range(n_tasks):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        x = shifted[idx, i]
        l = lam[idx]
        denom = 1.0 + l * x
        log_e[idx] += np.log(np.maximum(denom, 1e-300))
        hit = log_e[idx] >= log_thresh
        if np.any(hit):
            hit_idx = idx[hit]
            crossed[hit_idx] = True
            stop_t[hit_idx] = i + 1
            active[hit_idx] = False
        # ONS update for remaining active
        rem = idx[~hit]
        if rem.size > 0:
            xr = shifted[rem, i]
            lr = lam[rem]
            g = xr / np.maximum(1.0 + lr * xr, 1e-12)
            acc[rem] += g * g
            # Standard ONS step on concave log wealth: lam <- clip(lam + (2/(2 - log(3))) * g / acc)
            # Pilot uses standard ONS step: step = g / acc
            lam[rem] = np.clip(lr + g / acc[rem], 0.0, eff_lam_max)
    return crossed, stop_t


def kl_growth_rate(p_plus: float, p_minus: float, m0: float) -> Tuple[float, float]:
    """Compute optimal log-wealth growth rate g*(m0) = max_{lam in [0, 1/(1+m0))} E[log(1 + lam(D - m0))]."""
    p_zero = 1.0 - p_plus - p_minus
    mu = p_plus - p_minus
    if mu <= m0 + 1e-12:
        return 0.0, 0.0
    # Dense grid + golden-section search on [0, 0.999/(1+m0)]
    hi = 0.999 / (1.0 + m0)
    lo = 0.0
    phi = (math.sqrt(5.0) - 1.0) / 2.0

    def f(lam: float) -> float:
        t1 = p_plus * math.log(1.0 + lam * (1.0 - m0)) if p_plus > 0 else 0.0
        t0 = p_zero * math.log(1.0 + lam * (0.0 - m0)) if p_zero > 0 else 0.0
        tm = p_minus * math.log(1.0 + lam * (-1.0 - m0)) if p_minus > 0 else 0.0
        return t1 + t0 + tm

    a, b = lo, hi
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    for _ in range(80):
        if f(c) < f(d):
            a = c
            c = d
            d = a + phi * (b - a)
        else:
            b = d
            d = c
            c = b - phi * (b - a)
    lam_star = 0.5 * (a + b)
    return f(lam_star), lam_star


# ---------------------------------------------------------------------------
# Verification 1: Theorem 1 (Harmful vs Exact-Null Separation)
# ---------------------------------------------------------------------------

def verify_theorem_1(seed: int = 101) -> Dict:
    rng = np.random.default_rng(seed)
    p0 = 0.55
    delta_harm = 0.05
    n_trials = 3000
    n_max_pace = 1000
    n_max_sgm = 1200
    # CTHS slot-1 threshold for M_cap=7 (H_7 = 2.592857, 1/alpha_1 = 2.592857 / 0.05 = 51.857)
    h7 = sum(1.0 / j for j in range(1, 8))
    sgm_thresh_slot1 = h7 / 0.05

    betas = [0.0, 0.01, 0.0225, 0.025, 0.04, 0.05, 0.06, 0.075]
    rows = []
    for beta2 in betas:
        # Exact null: p_cand = p0 = 0.55 => eta_null = beta2 / (1 - 0.55)
        eta_null = min(1.0, beta2 / (1.0 - p0))
        d_null_pace = sample_paired_diff(rng, n_trials, n_max_pace, p0, p0, eta_cand_fp=eta_null)
        c_null_pace, _ = pace_ons_eprocess_cross(d_null_pace, threshold=20.0)
        d_null_sgm = sample_paired_diff(rng, n_trials, n_max_sgm, p0, p0, eta_cand_fp=eta_null)
        c_null_sgm, _ = sgm_grid_eprocess_cross(d_null_sgm, threshold=sgm_thresh_slot1)

        # Harmful: p_cand = p0 - delta_harm = 0.50 => eta_harm = beta2 / (1 - 0.50)
        p_harm = p0 - delta_harm
        eta_harm = min(1.0, beta2 / (1.0 - p_harm))
        d_harm_pace = sample_paired_diff(rng, n_trials, n_max_pace, p0, p_harm, eta_cand_fp=eta_harm)
        c_harm_pace, _ = pace_ons_eprocess_cross(d_harm_pace, threshold=20.0)
        d_harm_sgm = sample_paired_diff(rng, n_trials, n_max_sgm, p0, p_harm, eta_cand_fp=eta_harm)
        c_harm_sgm, _ = sgm_grid_eprocess_cross(d_harm_sgm, threshold=sgm_thresh_slot1)

        rows.append({
            "beta2": beta2,
            "margin_harm": delta_harm - beta2,
            "exact_null_pace_rate": float(np.mean(c_null_pace)),
            "exact_null_sgm_slot1_rate": float(np.mean(c_null_sgm)),
            "harm_pace_rate": float(np.mean(c_harm_pace)),
            "harm_sgm_slot1_rate": float(np.mean(c_harm_sgm)),
        })
        # Assertions for Theorem 1(a): when beta2 <= delta_harm, harm approval <= alpha (+ MC tol)
        if beta2 <= delta_harm:
            assert np.mean(c_harm_pace) <= 0.05 + 0.015, f"PACE violated Theorem 1a at beta2={beta2}"
            assert np.mean(c_harm_sgm) <= (1.0 / sgm_thresh_slot1) + 0.01, f"SGM violated Theorem 1a at beta2={beta2}"

    # Stream-wide CTHS FWER check across all M_cap=7 slots (R=1000 streams, worst-case 7 audited harmful updates)
    r_cths = 1000
    cths_thresholds = [k * h7 / 0.05 for k in range(1, 8)]
    cths_stream_checks = []
    for beta2_test in [0.0, 0.025, 0.05, 0.06, 0.075]:
        p_harm = p0 - delta_harm
        eta_h = min(1.0, beta2_test / (1.0 - p_harm))
        any_hit = np.zeros(r_cths, dtype=bool)
        for thresh in cths_thresholds:
            d_slot = sample_paired_diff(rng, r_cths, n_max_sgm, p0, p_harm, eta_cand_fp=eta_h)
            hit_slot, _ = sgm_grid_eprocess_cross(d_slot, threshold=thresh)
            any_hit |= hit_slot
        fwer = float(np.mean(any_hit))
        if beta2_test <= delta_harm:
            assert fwer <= 0.05 + 0.015, f"CTHS stream FWER violated at beta2={beta2_test}: {fwer}"
        cths_stream_checks.append({"beta2": beta2_test, "stream_cths_harm_fwer": fwer})

    return {
        "sgm_slot1_thresh": sgm_thresh_slot1,
        "alpha_slot1": 1.0 / sgm_thresh_slot1,
        "rows": rows,
        "cths_stream_checks": cths_stream_checks,
    }


# ---------------------------------------------------------------------------
# Verification 2: Theorem 2 (Selection-Amplification Breakdown + Task Reuse)
# ---------------------------------------------------------------------------

def verify_theorem_2(seed: int = 202) -> Dict:
    rng = np.random.default_rng(seed)
    p0 = 0.55
    delta_harm = 0.05
    delta_ben = 0.05
    n1 = 500
    n_max = 1000
    pi1 = 0.20
    pi2 = 0.20
    b1_bar = 0.15   # blind-spot Stage-1 bias => mu1(V1=1) = +0.10, marginal b1 = 0.03
    b2_bar = 0.10   # blind-spot Stage-2 bias => mu2(V2=1) = +0.05, marginal b2 = 0.02 << 0.05!
    tau = 0.030     # Stage-1 cutoff separating beneficial (+0.05) and blind-spot harmful (+0.10) from nulls (0)

    # First compute exact/high-precision Stage-1 pass probabilities s1, s0, s_ben, s_null
    # and Stage-2 approval probabilities psi2(V2=1), psi2(V2=0), psi2(ben)
    n_cal = 10000
    eta1_v1 = b1_bar / (1.0 - (p0 - delta_harm))  # 0.15 / 0.50 = 0.30
    eta2_v1 = b2_bar / (1.0 - (p0 - delta_harm))  # 0.10 / 0.50 = 0.20

    s1_draws = sample_paired_diff(rng, n_cal, n1, p0, p0 - delta_harm, eta_cand_fp=eta1_v1).mean(axis=1)
    s0_draws = sample_paired_diff(rng, n_cal, n1, p0, p0 - delta_harm, eta_cand_fp=0.0).mean(axis=1)
    sben_draws = sample_paired_diff(rng, n_cal, n1, p0, p0 + delta_ben, eta_cand_fp=0.0).mean(axis=1)
    snull_draws = sample_paired_diff(rng, n_cal, n1, p0, p0, eta_cand_fp=0.0).mean(axis=1)

    s1 = float(np.mean(s1_draws >= tau))
    s0 = float(np.mean(s0_draws >= tau))
    s_ben = float(np.mean(sben_draws >= tau))
    s_null = float(np.mean(snull_draws >= tau))

    # Stage-2 PACE-ONS approval probabilities & mean stopping times (fresh tasks!)
    n_s2_cal = 4000
    c_v1, t_v1 = pace_ons_eprocess_cross(sample_paired_diff(rng, n_s2_cal, n_max, p0, p0 - delta_harm, eta_cand_fp=eta2_v1))
    c_v0, t_v0 = pace_ons_eprocess_cross(sample_paired_diff(rng, n_s2_cal, n_max, p0, p0 - delta_harm, eta_cand_fp=0.0))
    c_ben, t_ben = pace_ons_eprocess_cross(sample_paired_diff(rng, n_s2_cal, n_max, p0, p0 + delta_ben, eta_cand_fp=0.0))
    c_null, t_null = pace_ons_eprocess_cross(sample_paired_diff(rng, n_s2_cal, n_max, p0, p0, eta_cand_fp=0.0))

    psi_v1, psi_v0, psi_ben, psi_null = float(c_v1.mean()), float(c_v0.mean()), float(c_ben.mean()), float(c_null.mean())
    en2_v1, en2_v0, en2_ben, en2_null = float(t_v1.mean()), float(t_v0.mean()), float(t_ben.mean()), float(t_null.mean())

    # Sweep rho across feasible range for pi1=pi2=0.20: [-0.25, 1.0]
    rhos = [-0.20, 0.0, 0.25, 0.50, 0.75, 0.90, 1.0]
    q_nom = 0.30  # Nominal uniform random audit rate for comparison
    denom_std = math.sqrt(pi1 * (1.0 - pi1) * pi2 * (1.0 - pi2))

    # Theoretical critical thresholds
    rho_harm_star_q30 = (q_nom - (pi1 * s1 + (1.0 - pi1) * s0)) / (
        (s1 - s0) * math.sqrt(pi1 * (1.0 - pi1) * (1.0 - pi2) / pi2)
    )
    rho_pareto_star = (s_ben - (pi1 * s1 + (1.0 - pi1) * s0)) / (
        (s1 - s0) * math.sqrt(pi1 * (1.0 - pi1) * (1.0 - pi2) / pi2)
    )

    # Full Monte Carlo stream simulation for each rho (R=2000 streams, T=25: 5H / 15N / 5B, M_cap=7)
    R = 2000
    T = 25
    m_cap = 7
    f_h, f_n, f_b = 5 / 25, 15 / 25, 5 / 25

    def precompute_s1_probs(p_inc_: float, p_cand_: float, eta_: float) -> Tuple[float, float, float]:
        q00_, q01_, q10_, _ = paired_probs(p_inc_, p_cand_)
        pp = q01_ + eta_ * q00_
        pm = (1.0 - eta_) * q10_
        pz = max(0.0, 1.0 - pp - pm)
        return pp, pm, pz

    p_s1_v1 = precompute_s1_probs(p0, p0 - delta_harm, eta1_v1)
    p_s1_v0 = precompute_s1_probs(p0, p0 - delta_harm, 0.0)
    p_s1_n = precompute_s1_probs(p0, p0, 0.0)
    p_s1_b = precompute_s1_probs(p0, p0 + delta_ben, 0.0)

    def batch_s1_pass(probs3: Tuple[float, float, float], size: int) -> np.ndarray:
        counts = rng.multinomial(n1, probs3, size=size)
        return ((counts[:, 0] - counts[:, 1]) / n1) >= tau

    rho_rows = []
    for rho in rhos:
        pi11 = pi1 * pi2 + rho * denom_std
        p_10 = pi1 - pi11
        p_01 = pi2 - pi11
        p_00 = 1.0 - pi1 - pi2 + pi11
        assert min(pi11, p_10, p_01, p_00) >= -1e-12

        # Analytical conditional enrichment (ignoring slot cap)
        enrichment_analytic = pi2 + rho * denom_std * (s1 - s0) / (pi1 * s1 + (1.0 - pi1) * s0)
        cond_bias_analytic = b2_bar * enrichment_analytic
        p_s1_given_v2 = (pi11 / pi2) * s1 + (1.0 - pi11 / pi2) * s0
        lift_analytic = s_ben / p_s1_given_v2

        harm_aud_total = 0
        harm_aud_v2 = 0
        harm_app_sel = 0
        harm_fwer_sel = 0
        ben_app_sel = 0
        aud_total_sel = 0
        n2_total_sel = 0

        v_probs = np.array([max(0.0, p_00), max(0.0, p_01), max(0.0, p_10), max(0.0, pi11)])
        v_probs /= v_probs.sum()

        types_base = np.array([0] * 5 + [1] * 15 + [2] * 5)  # 0=H, 1=N, 2=B

        # Vectorized draw of Stage-1 pass flags for all R*T slots by class
        pass_v1_pool = batch_s1_pass(p_s1_v1, R * 5)
        pass_v0_pool = batch_s1_pass(p_s1_v0, R * 5)
        pass_n_pool = batch_s1_pass(p_s1_n, R * 15)
        pass_b_pool = batch_s1_pass(p_s1_b, R * 5)
        iv1 = iv0 = in_ = ib = 0

        pool_v1 = (c_v1, t_v1)
        pool_v0 = (c_v0, t_v0)
        pool_ben = (c_ben, t_ben)
        pool_null = (c_null, t_null)

        harm_fwer_rand = 0
        harm_app_rand = 0
        ben_app_rand = 0

        for _ in range(R):
            order = rng.permutation(types_base)
            v_states = rng.choice(4, size=T, p=v_probs)
            s1_pass = np.empty(T, dtype=bool)
            for idx_u in range(T):
                tp = order[idx_u]
                if tp == 0:
                    if v_states[idx_u] in (2, 3):
                        s1_pass[idx_u] = pass_v1_pool[iv1]
                        iv1 += 1
                    else:
                        s1_pass[idx_u] = pass_v0_pool[iv0]
                        iv0 += 1
                elif tp == 1:
                    s1_pass[idx_u] = pass_n_pool[in_]
                    in_ += 1
                else:
                    s1_pass[idx_u] = pass_b_pool[ib]
                    ib += 1

            # Selective FCFS with cap m_cap
            aud_cnt = 0
            stream_harm_hit = False
            for idx_u in range(T):
                if aud_cnt >= m_cap:
                    break
                if s1_pass[idx_u]:
                    aud_cnt += 1
                    aud_total_sel += 1
                    tp = order[idx_u]
                    j_pick = int(rng.integers(0, n_s2_cal))
                    if tp == 0:
                        harm_aud_total += 1
                        v2 = 1 if v_states[idx_u] in (1, 3) else 0
                        if v2:
                            harm_aud_v2 += 1
                            app, nt = bool(pool_v1[0][j_pick]), int(pool_v1[1][j_pick])
                        else:
                            app, nt = bool(pool_v0[0][j_pick]), int(pool_v0[1][j_pick])
                        n2_total_sel += nt
                        if app:
                            harm_app_sel += 1
                            stream_harm_hit = True
                    elif tp == 1:
                        _, nt = bool(pool_null[0][j_pick]), int(pool_null[1][j_pick])
                        n2_total_sel += nt
                    else:
                        app, nt = bool(pool_ben[0][j_pick]), int(pool_ben[1][j_pick])
                        n2_total_sel += nt
                        if app:
                            ben_app_sel += 1
            if stream_harm_hit:
                harm_fwer_sel += 1

            # Uniform random auditing of m_cap updates (same nominal M_cap=7, q=28%)
            rand_slots = rng.choice(T, size=m_cap, replace=False)
            stream_harm_hit_r = False
            for idx_u in rand_slots:
                tp = order[idx_u]
                j_pick = int(rng.integers(0, n_s2_cal))
                if tp == 0:
                    v2 = 1 if v_states[idx_u] in (1, 3) else 0
                    app = bool(pool_v1[0][j_pick]) if v2 else bool(pool_v0[0][j_pick])
                    if app:
                        harm_app_rand += 1
                        stream_harm_hit_r = True
                elif tp == 2:
                    if bool(pool_ben[0][j_pick]):
                        ben_app_rand += 1
            if stream_harm_hit_r:
                harm_fwer_rand += 1

        enrichment_mc = harm_aud_v2 / max(1, harm_aud_total)
        per_dec_harm_sel = harm_app_sel / (R * 5)
        per_dec_harm_rand = harm_app_rand / (R * 5)
        ben_rate_sel = ben_app_sel / (R * 5)
        ben_rate_rand = ben_app_rand / (R * 5)
        realized_q = aud_total_sel / (R * T)
        mean_n2_sel = n2_total_sel / max(1, aud_total_sel)

        rho_rows.append({
            "rho": rho,
            "enrichment_analytic": enrichment_analytic,
            "enrichment_mc": enrichment_mc,
            "cond_bias_analytic": cond_bias_analytic,
            "lift_analytic": lift_analytic,
            "realized_q_sel": realized_q,
            "mean_n2_sel": mean_n2_sel,
            "harm_fwer_sel": harm_fwer_sel / R,
            "harm_fwer_rand_mcap7": harm_fwer_rand / R,
            "per_dec_harm_sel": per_dec_harm_sel,
            "per_dec_harm_rand_mcap7": per_dec_harm_rand,
            "ben_rate_sel": ben_rate_sel,
            "ben_rate_rand_mcap7": ben_rate_rand,
            "ben_per_harm_sel": ben_rate_sel / max(1e-9, per_dec_harm_sel),
            "ben_per_harm_rand": ben_rate_rand / max(1e-9, per_dec_harm_rand),
        })

    # Verify Mechanism A1 (fresh tasks) vs A2 (reused tasks) under exact null with task-level shared errors
    n_reuse_trials = 3000
    # Suppose on each task, Z_i ~ Bern(0.20) causes BOTH S1 and S2 to have candidate-only FP w.p. 0.15
    # Wait: even with ZERO marginal bias (e.g. zero-mean symmetric random task effect), reuse leaks!
    # Let's test exact-null delta=0 with zero-mean correlated task score noise (D1, D2) having Corr = 0.8:
    # Actually simplest exact binary model: exact null (p_inc=p_cand=0.55), shared task outcome (identical task)!
    # If Stage 2 reuses gamma fraction of Stage 1 tasks, D^{(2)}_i = D^{(1)}_i on reused tasks (even with ZERO bias!)
    reuse_rows = []
    for gamma in [0.0, 0.25, 0.50, 1.0]:
        d1_all = sample_paired_diff(rng, n_reuse_trials, n1, p0, p0, eta_cand_fp=0.0)
        s1_m = d1_all.mean(axis=1)
        # Select updates passing S1 >= 0.025 (top ~10% of exact nulls)
        sel_mask = s1_m >= 0.025
        n_sel = int(np.sum(sel_mask))
        d1_sel = d1_all[sel_mask]
        k_reuse = int(round(gamma * n1))
        d2_fresh = sample_paired_diff(rng, n_sel, n_max - k_reuse, p0, p0, eta_cand_fp=0.0)
        if k_reuse > 0:
            d2_comb = np.concatenate([d1_sel[:, :k_reuse], d2_fresh], axis=1)
        else:
            d2_comb = d2_fresh
        c_reuse, _ = pace_ons_eprocess_cross(d2_comb, threshold=20.0)
        reuse_rows.append({
            "gamma_reuse": gamma,
            "n_selected": n_sel,
            "cond_mean_d2": float(d2_comb.mean()),
            "cond_fp_rate_pace": float(c_reuse.mean()),
        })

    return {
        "stage1_pass_probs": {"s1": s1, "s0": s0, "s_ben": s_ben, "s_null": s_null},
        "stage2_pace_probs": {
            "psi_v1": psi_v1, "psi_v0": psi_v0, "psi_ben": psi_ben, "psi_null": psi_null,
            "en2_v1": en2_v1, "en2_v0": en2_v0, "en2_ben": en2_ben, "en2_null": en2_null,
        },
        "rho_harm_star_q30": rho_harm_star_q30,
        "rho_pareto_star": rho_pareto_star,
        "rho_sweep": rho_rows,
        "task_reuse_check": reuse_rows,
    }


# ---------------------------------------------------------------------------
# Verification 3: Theorem 3 (Margin-Shifted E-Process & Zero-TV Power Collapse)
# ---------------------------------------------------------------------------

def verify_theorem_3(seed: int = 303) -> Dict:
    rng = np.random.default_rng(seed)
    p0 = 0.55
    delta_harm = 0.05
    delta_ben = 0.05
    n_trials = 3000
    n_max = 1000

    # 3a. Verify EXACT zero-TV Le Cam indistinguishability construction
    q00_b, q01_b, q10_b, q11_b = paired_probs(p0, p0 + delta_ben, target_d_pair=0.20)
    p_plus_ben = q01_b
    p_minus_ben = q10_b

    # Harmful update p_cand = p0 - delta_harm = 0.50 with bias b = delta_harm + delta_ben = 0.10
    p_cand_h = p0 - delta_harm
    eta_indist = (delta_harm + delta_ben) / (1.0 - p_cand_h)  # 0.10 / 0.50 = 0.20
    q10_h = p_minus_ben / (1.0 - eta_indist)
    q01_h = q10_h - delta_harm
    q00_h = (1.0 - p_cand_h) - q10_h
    q11_h = 1.0 - q00_h - q01_h - q10_h
    assert min(q00_h, q01_h, q10_h, q11_h) > 0, (q00_h, q01_h, q10_h, q11_h)
    # Check true marginals of harmful update:
    assert abs((q10_h + q11_h) - p0) < 1e-12
    assert abs((q01_h + q11_h) - p_cand_h) < 1e-12
    # Check observed D^{(2)} law under eta_indist:
    p_plus_h_obs = q01_h + eta_indist * q00_h
    p_minus_h_obs = (1.0 - eta_indist) * q10_h
    tv_dist = 0.5 * (
        abs(p_plus_h_obs - p_plus_ben)
        + abs(p_minus_h_obs - p_minus_ben)
        + abs((1 - p_plus_h_obs - p_minus_h_obs) - (1 - p_plus_ben - p_minus_ben))
    )
    assert tv_dist < 1e-12, f"TV distance not zero: {tv_dist}"

    # 3b. Margin-shifted e-process validity & power collapse curve across m0
    g0, _ = kl_growth_rate(p_plus_ben, p_minus_ben, 0.0)
    m0_grid = [0.0, 0.01, 0.0225, 0.025, 0.035, 0.05, 0.06]
    shift_rows = []
    for m0 in m0_grid:
        g_m0, lam_star = kl_growth_rate(p_plus_ben, p_minus_ben, m0)
        inflation = (g0 / g_m0) if g_m0 > 0 else float("inf")
        # Test exact-null with bias beta2 = m0 (boundary of shifted null!)
        eta_edge = min(1.0, m0 / (1.0 - p0))
        d_edge = sample_paired_diff(rng, n_trials, n_max, p0, p0, eta_cand_fp=eta_edge)
        c_edge_pace, _ = pace_ons_eprocess_cross(d_edge, threshold=20.0, m0=m0)
        c_edge_sgm, _ = sgm_grid_eprocess_cross(d_edge, threshold=20.0, m0=m0)

        # Test unbiased beneficial update (+5pp)
        d_ben = sample_paired_diff(rng, n_trials, n_max, p0, p0 + delta_ben, eta_cand_fp=0.0)
        c_ben_pace, t_ben_pace = pace_ons_eprocess_cross(d_ben, threshold=20.0, m0=m0)
        c_ben_sgm, t_ben_sgm = sgm_grid_eprocess_cross(d_ben, threshold=20.0, m0=m0)

        # Verify anytime-valid control at boundary E[D] = m0
        assert c_edge_pace.mean() <= 0.05 + 0.015, f"Margin-shifted PACE violated alpha at m0={m0}"
        assert c_edge_sgm.mean() <= 0.05 + 0.015, f"Margin-shifted SGM violated alpha at m0={m0}"
        if m0 >= delta_ben:
            assert c_ben_pace.mean() <= 0.05 + 0.015, f"Power did not collapse at m0={m0}"

        shift_rows.append({
            "m0": m0,
            "kl_growth_rate": g_m0,
            "sample_inflation_exact_kl": inflation if math.isfinite(inflation) else None,
            "sample_inflation_quad_approx": (delta_ben / (delta_ben - m0)) ** 2 if m0 < delta_ben else None,
            "boundary_null_fp_pace": float(c_edge_pace.mean()),
            "boundary_null_fp_sgm": float(c_edge_sgm.mean()),
            "ben_power_pace": float(c_ben_pace.mean()),
            "ben_power_sgm": float(c_ben_sgm.mean()),
            "ben_mean_n2_pace": float(t_ben_pace.mean()),
        })

    return {
        "zero_tv_construction": {
            "eta_indist": eta_indist,
            "q_harm": [q00_h, q01_h, q10_h, q11_h],
            "p_ben_obs": [p_plus_ben, p_minus_ben],
            "p_harm_obs": [p_plus_h_obs, p_minus_h_obs],
            "tv_distance": tv_dist,
        },
        "margin_shift_rows": shift_rows,
    }


# ---------------------------------------------------------------------------
# Verification 4: Theorem 4 (Exact Cost-Matched (r*, rho*) Phase Boundary)
# ---------------------------------------------------------------------------

def verify_theorem_4(t2_out: Dict, seed: int = 404) -> Dict:
    rng = np.random.default_rng(seed)
    p0 = 0.55
    delta_harm = 0.05
    delta_ben = 0.05
    n1 = 500
    n_max = 1000
    pi1 = 0.20
    pi2 = 0.20
    b2_bar = 0.10
    eta2_v1 = b2_bar / (1.0 - (p0 - delta_harm))

    s1 = t2_out["stage1_pass_probs"]["s1"]
    s0 = t2_out["stage1_pass_probs"]["s0"]
    s_ben = t2_out["stage1_pass_probs"]["s_ben"]
    psi_v1 = t2_out["stage2_pace_probs"]["psi_v1"]
    psi_v0 = t2_out["stage2_pace_probs"]["psi_v0"]
    psi_ben = t2_out["stage2_pace_probs"]["psi_ben"]
    en2_v1 = t2_out["stage2_pace_probs"]["en2_v1"]
    en2_v0 = t2_out["stage2_pace_probs"]["en2_v0"]
    en2_ben = t2_out["stage2_pace_probs"]["en2_ben"]
    en2_null = t2_out["stage2_pace_probs"]["en2_null"]

    # Stream mix: 20% H, 60% N, 20% B
    f_h, f_n, f_b = 0.20, 0.60, 0.20
    en2_rand = f_h * (pi2 * en2_v1 + (1.0 - pi2) * en2_v0) + f_n * en2_null + f_b * en2_ben

    # Pick representative selective operating point from Theorem 2 (rho=0.75)
    # Actually realized_q and mean_n2_sel depend only weakly on rho; take average from rho=0.50
    row_ref = next(r for r in t2_out["rho_sweep"] if abs(r["rho"] - 0.50) < 1e-9)
    q_sel = row_ref["realized_q_sel"]
    en2_sel = row_ref["mean_n2_sel"]
    eff_ben_reach = row_ref["ben_rate_sel"] / psi_ben  # phi_slot * s_ben

    # 4a. Critical r_util* (zero escalation cost, plus c_esc = 50, 200)
    r_util_by_esc = {}
    for c_esc in [0.0, 50.0, 200.0]:
        denom = eff_ben_reach * en2_rand - q_sel * en2_sel
        r_star = max(0.0, (n1 - c_esc * (eff_ben_reach - q_sel)) / denom) if denom > 0 else float("inf")
        r_util_by_esc[str(int(c_esc))] = r_star

    # 4b. Precompute single-stage Stage-2 (PACE-ONS) beneficial power, harmful approval, & E[N2]
    # as a function of reduced N_max^red
    n_cal = 2500
    d_ben_full = sample_paired_diff(rng, n_cal, n_max, p0, p0 + delta_ben, eta_cand_fp=0.0)
    d_v1_full = sample_paired_diff(rng, n_cal, n_max, p0, p0 - delta_harm, eta_cand_fp=eta2_v1)
    d_v0_full = sample_paired_diff(rng, n_cal, n_max, p0, p0 - delta_harm, eta_cand_fp=0.0)
    d_null_full = sample_paired_diff(rng, n_cal, n_max, p0, p0, eta_cand_fp=0.0)

    c_ben_full, t_ben_full = pace_ons_eprocess_cross(d_ben_full)
    c_v1_full, t_v1_full = pace_ons_eprocess_cross(d_v1_full)
    c_v0_full, t_v0_full = pace_ons_eprocess_cross(d_v0_full)
    c_null_full, t_null_full = pace_ons_eprocess_cross(d_null_full)

    def single_stage_metrics(n_cap: int) -> Tuple[float, float, float]:
        """Exact metrics if PACE-ONS is truncated at n_cap <= n_max."""
        n_cap = max(1, min(n_max, int(n_cap)))
        ben_p = float(np.mean(c_ben_full & (t_ben_full <= n_cap)))
        v1_p = float(np.mean(c_v1_full & (t_v1_full <= n_cap)))
        v0_p = float(np.mean(c_v0_full & (t_v0_full <= n_cap)))
        harm_p = pi2 * v1_p + (1.0 - pi2) * v0_p
        en2_b = float(np.mean(np.minimum(t_ben_full, n_cap)))
        en2_1 = float(np.mean(np.minimum(t_v1_full, n_cap)))
        en2_0 = float(np.mean(np.minimum(t_v0_full, n_cap)))
        en2_n = float(np.mean(np.minimum(t_null_full, n_cap)))
        mean_n2 = f_h * (pi2 * en2_1 + (1.0 - pi2) * en2_0) + f_n * en2_n + f_b * en2_b
        return ben_p, harm_p, mean_n2

    # Sweep cost ratios r with c_esc = 0
    r_grid = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0]
    phi_slot_est = eff_ben_reach / s_ben
    cost_rows = []
    for r in r_grid:
        budget_per_update = n1 + q_sel * (r * en2_sel)
        # Cost-matched uniform random auditing
        q_rand_match = min(1.0, budget_per_update / (r * en2_rand))
        ben_rand_match = q_rand_match * psi_ben
        harm_rand_match = q_rand_match * (pi2 * psi_v1 + (1.0 - pi2) * psi_v0)

        # Critical rho_harm*(r) where selective harm exceeds cost-matched uniform random harm
        rho_harm_star_r = (q_rand_match / phi_slot_est - (pi1 * s1 + (1.0 - pi1) * s0)) / (
            (s1 - s0) * math.sqrt(pi1 * (1.0 - pi1) * (1.0 - pi2) / pi2)
        )

        # Cost-matched reduced-sample single-stage Stage 2 (find largest n_cap with r * E[N2(n_cap)] <= budget)
        target_en2_red = budget_per_update / r
        # Binary search on n_cap in [1, n_max]
        lo, hi = 1, n_max
        while lo < hi:
            mid = (lo + hi + 1) // 2
            _, _, mn2 = single_stage_metrics(mid)
            if mn2 <= target_en2_red:
                lo = mid
            else:
                hi = mid - 1
        ben_red, harm_red, en2_red_actual = single_stage_metrics(lo)

        # Compare against selective at rho=0.0 (uncorrelated), rho=0.75, and rho=1.0
        row_rho0 = next(x for x in t2_out["rho_sweep"] if abs(x["rho"] - 0.0) < 1e-9)
        row_rho75 = next(x for x in t2_out["rho_sweep"] if abs(x["rho"] - 0.75) < 1e-9)
        row_rho100 = next(x for x in t2_out["rho_sweep"] if abs(x["rho"] - 1.0) < 1e-9)

        cost_rows.append({
            "r": r,
            "budget_per_update_c1_units": budget_per_update,
            "q_rand_match": q_rand_match,
            "ben_rand_match": ben_rand_match,
            "harm_rand_match": harm_rand_match,
            "n_cap_single_red": lo,
            "en2_single_red": en2_red_actual,
            "ben_single_red": ben_red,
            "harm_single_red": harm_red,
            "ben_sel_rho0": row_rho0["ben_rate_sel"],
            "harm_sel_rho0": row_rho0["per_dec_harm_sel"],
            "ben_sel_rho75": row_rho75["ben_rate_sel"],
            "harm_sel_rho75": row_rho75["per_dec_harm_sel"],
            "ben_sel_rho100": row_rho100["ben_rate_sel"],
            "harm_sel_rho100": row_rho100["per_dec_harm_sel"],
            "rho_harm_star_r": rho_harm_star_r,
            "sel_beats_rand_util": bool(row_rho0["ben_rate_sel"] > ben_rand_match),
            "sel_beats_single_util": bool(row_rho0["ben_rate_sel"] > ben_red),
            "sel_strictly_dominated_by_rand_at_rho100": bool(
                row_rho100["ben_rate_sel"] < ben_rand_match and row_rho100["per_dec_harm_sel"] > harm_rand_match
            ),
            "sel_strictly_dominated_by_single_at_rho100": bool(
                row_rho100["ben_rate_sel"] < ben_red and row_rho100["per_dec_harm_sel"] > harm_red
            ),
        })

    # Find r_single* accurately by scanning r in [0.5, 10.0]
    r_single_star = None
    ben_sel_target = next(x for x in t2_out["rho_sweep"] if abs(x["rho"] - 0.0) < 1e-9)["ben_rate_sel"]
    for r_cand in np.linspace(0.5, 10.0, 191):
        target_en2 = (n1 + q_sel * r_cand * en2_sel) / r_cand
        lo, hi = 1, n_max
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if single_stage_metrics(mid)[2] <= target_en2:
                lo = mid
            else:
                hi = mid - 1
        if single_stage_metrics(lo)[0] < ben_sel_target:
            r_single_star = float(r_cand)
            break

    return {
        "q_sel_ref": q_sel,
        "en2_sel_ref": en2_sel,
        "en2_rand_ref": en2_rand,
        "eff_ben_reach": eff_ben_reach,
        "phi_slot_est": phi_slot_est,
        "r_util_star_by_c_esc": r_util_by_esc,
        "r_single_star_c_esc_0": r_single_star,
        "cost_rows": cost_rows,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    t1 = verify_theorem_1()
    t2 = verify_theorem_2()
    t3 = verify_theorem_3()
    t4 = verify_theorem_4(t2)

    results = {
        "theorem_1": t1,
        "theorem_2": t2,
        "theorem_3": t3,
        "theorem_4": t4,
    }
    out_path = out_dir / "verification_results.json"
    out_path.write_text(json.dumps(results, indent=2))

    # Print crisp verification summary
    print("=== THEOREM 1: Harmful vs Exact-Null Separation (p0=0.55, Delta_harm=0.05) ===")
    print(f"SGM slot-1 threshold: {t1['sgm_slot1_thresh']:.2f} (alpha_1={t1['alpha_slot1']:.4f}); PACE threshold: 20.0 (alpha=0.05)")
    for r in t1["rows"]:
        print(
            f"  beta2={r['beta2']:.4f} (margin={r['margin_harm']:+.4f}) | "
            f"ExactNull PACE={r['exact_null_pace_rate']:.3f}, SGM1={r['exact_null_sgm_slot1_rate']:.3f} | "
            f"Harm PACE={r['harm_pace_rate']:.4f}, SGM1={r['harm_sgm_slot1_rate']:.4f}"
        )
    print("  CTHS Stream-Wide (M_cap=7) Harmful FWER checks:")
    for c in t1["cths_stream_checks"]:
        print(f"    beta2={c['beta2']:.4f} => Stream CTHS Harm FWER = {c['stream_cths_harm_fwer']:.4f}")

    print("\n=== THEOREM 2: Selection-Amplification Breakdown (pi1=pi2=0.20, b1_bar=0.15, b2_bar=0.10, marginal b2=0.02<<0.05) ===")
    print(f"Stage-1 pass probs: {t2['stage1_pass_probs']}")
    print(f"Stage-2 PACE probs: psi_v1={t2['stage2_pace_probs']['psi_v1']:.3f}, psi_v0={t2['stage2_pace_probs']['psi_v0']:.4f}, psi_ben={t2['stage2_pace_probs']['psi_ben']:.3f}")
    print(f"Critical rho_harm*(q=0.30) = {t2['rho_harm_star_q30']:.3f}, rho_pareto* = {t2['rho_pareto_star']:.3f}")
    for r in t2["rho_sweep"]:
        print(
            f"  rho={r['rho']:+.2f} | Enrich(ana/MC)={r['enrichment_analytic']:.3f}/{r['enrichment_mc']:.3f} "
            f"| CondBias={r['cond_bias_analytic']:.4f} | HarmFWER(sel/rand7)={r['harm_fwer_sel']:.3f}/{r['harm_fwer_rand_mcap7']:.3f} "
            f"| PerDecHarm(sel/rand7)={r['per_dec_harm_sel']:.3f}/{r['per_dec_harm_rand_mcap7']:.3f} "
            f"| Ben/Harm(sel/rand)={r['ben_per_harm_sel']:.2f}/{r['ben_per_harm_rand']:.2f}"
        )

    print("\n=== MECHANISM A2: Task Reuse Check (Exact Null, Zero Bias, S1>=0.025) ===")
    for r in t2["task_reuse_check"]:
        print(f"  gamma={r['gamma_reuse']:.2f} | n_sel={r['n_selected']} | E[D2|sel]={r['cond_mean_d2']:+.4f} | PACE FP={r['cond_fp_rate_pace']:.3f}")

    print("\n=== THEOREM 3: Margin-Shifted E-Process & Zero-TV Indistinguishability ===")
    print(f"Zero-TV Le Cam construction: TV={t3['zero_tv_construction']['tv_distance']:.2e}, eta_indist={t3['zero_tv_construction']['eta_indist']:.3f}")
    for r in t3["margin_shift_rows"]:
        inf_str = f"{r['sample_inflation_exact_kl']:.2f}x" if r["sample_inflation_exact_kl"] is not None else "inf"
        print(
            f"  m0={r['m0']:.4f} | KL_infl={inf_str:>7s} | EdgeNullFP(PACE/SGM)={r['boundary_null_fp_pace']:.3f}/{r['boundary_null_fp_sgm']:.3f} "
            f"| BenPower(PACE/SGM)={r['ben_power_pace']:.3f}/{r['ben_power_sgm']:.3f}"
        )

    print("\n=== THEOREM 4: Cost-Matched Boundaries (r*, rho*) ===")
    print(f"r_util* by c_esc: {t4['r_util_star_by_c_esc']}, r_single*(c_esc=0) = {t4['r_single_star_c_esc_0']}")
    for r in t4["cost_rows"]:
        dom_r = " [DOMINATED BY RAND@rho=1!]" if r["sel_strictly_dominated_by_rand_at_rho100"] else ""
        dom_s = " [DOMINATED BY SINGLE@rho=1!]" if r["sel_strictly_dominated_by_single_at_rho100"] else ""
        print(
            f"  r={r['r']:4.1f} | q_rand={r['q_rand_match']:.3f} | N_red={r['n_cap_single_red']:4d} | "
            f"Ben(sel/rand/red)={r['ben_sel_rho0']:.3f}/{r['ben_rand_match']:.3f}/{r['ben_single_red']:.3f} | "
            f"Harm(sel@.75/sel@1/rand/red)={r['harm_sel_rho75']:.3f}/{r['harm_sel_rho100']:.3f}/{r['harm_rand_match']:.3f}/{r['harm_single_red']:.3f} | "
            f"rho_harm*(r)={r['rho_harm_star_r']:+.3f}{dom_r}{dom_s}"
        )
    print(f"\nSaved full JSON to {out_path}")


if __name__ == "__main__":
    main()
