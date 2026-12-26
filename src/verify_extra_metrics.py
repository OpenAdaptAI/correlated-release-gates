#!/usr/bin/env python3
"""Reproduce exact FCFS population convolutions and extra paired stream-level CIs cited in the manuscript.

Writes results/extra_verification_metrics.json without modifying results/correlated_study_v2.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

import run_correlated_study as rcs


def exact_s1_pass_prob(p_inc: float, delta: float, n1: int, tau: float, eta1: float = 0.0) -> float:
    """Exact pass probability P(S1 >= tau) via trinomial DP convolution over D in {-1, 0, +1}."""
    p_cand = p_inc + delta
    d_max = min(p_inc + p_cand, 2.0 - p_inc - p_cand)
    d = max(abs(delta), min(rcs.D_PAIR_TARGET, d_max))
    p10 = 0.5 * (d + delta)
    p01 = 0.5 * (d - delta)
    p11 = p_inc - p01
    p00 = 1.0 - p11 - p10 - p01
    # Candidate false pass flips (Y_inc, Y_cand)=(0,0)->(0,1) [D: 0->+1] and (1,0)->(1,1) [D: -1->0]
    p_plus = p10 + eta1 * p00
    p_minus = (1.0 - eta1) * p01
    p_zero = 1.0 - p_plus - p_minus

    # Exact FFT / direct DP for sum of n1 i.i.d. trinomials in {-1, 0, +1}
    # Use log-free exact 1D convolution via np.convolve in binary exponentiation
    kernel = np.array([p_minus, p_zero, p_plus], dtype=np.float64)
    dist = np.array([1.0], dtype=np.float64)
    base = kernel
    m = n1
    while m > 0:
        if m & 1:
            dist = np.convolve(dist, base)
        m >>= 1
        if m > 0:
            base = np.convolve(base, base)
    sums = np.arange(-n1, n1 + 1, dtype=np.float64)
    return float(np.sum(dist[sums >= tau * n1 - 1e-12]))


def exact_fcfs_slot_availability(pass_probs: list[float], m_cap: int) -> float:
    """Exact FCFS slot availability P(fewer than m_cap prior passes) averaged over uniformly random position."""
    n_others = len(pass_probs)
    T = n_others + 1
    # Compute elementary symmetric DP of how many of k randomly chosen others pass:
    # By symmetry of uniform permutation, at position t (0..T-1), a random subset of size t precedes us.
    # Build DP[k, j] = P(exact j passes among a random subset of size k from others)
    # Using inclusion via exact Poisson-binomial over subsets:
    # Average over position t: E_{S:|S|=t}[P(sum_{i in S} X_i < m_cap)].
    # Exact DP by iterating through each other item with probability p_i:
    # track dp[k][j] = sum over subsets of size k of prob(j passes) / C(n_others, k) — simpler:
    # track unnormalized W[k, j] = sum_{|S|=k} P(passes in S == j), then divide by C(n_others, k).
    W = np.zeros((n_others + 1, n_others + 1), dtype=np.float64)
    W[0, 0] = 1.0
    for idx, p in enumerate(pass_probs):
        W_new = W.copy()
        # Including item idx increases subset size k -> k+1
        W_new[1 : idx + 2, : idx + 1] += W[: idx + 1, : idx + 1] * (1.0 - p)
        W_new[1 : idx + 2, 1 : idx + 2] += W[: idx + 1, : idx + 1] * p
        W = W_new
    total = 0.0
    for t in range(T):
        c_nt = math.comb(n_others, t)
        prob_avail = float(np.sum(W[t, : min(m_cap, t + 1)]) / c_nt)
        total += prob_avail
    return total / T


def main() -> None:
    study = json.loads((WORKSPACE_DIR / "results" / "correlated_study_v2.json").read_text())
    tau = study["out_of_regime_clean_taus"]["500"]["0.30"]
    m_cap = rcs.hard_integer_cap(0.30, rcs.STREAM_LENGTH)  # 7

    # 1. Exact population pass probabilities & FCFS slot availability under Mechanism B at rho = 1.0
    eta1_h = rcs.MECH_B_BAR1 / (1.0 - (rcs.ANCHOR_P0 - rcs.DELTA_HARM))
    s1 = exact_s1_pass_prob(rcs.ANCHOR_P0, -rcs.DELTA_HARM, rcs.STAGE1_N, tau, eta1=eta1_h)
    s0 = exact_s1_pass_prob(rcs.ANCHOR_P0, -rcs.DELTA_HARM, rcs.STAGE1_N, tau, eta1=0.0)
    s_null = exact_s1_pass_prob(rcs.ANCHOR_P0, 0.0, rcs.STAGE1_N, tau, eta1=0.0)
    s_ben = exact_s1_pass_prob(rcs.ANCHOR_P0, rcs.DELTA_BEN, rcs.STAGE1_N, tau, eta1=0.0)
    s_harm_marg = rcs.MECH_B_PI1 * s1 + (1.0 - rcs.MECH_B_PI1) * s0

    # Other 24 candidates when focal candidate is harmful vs beneficial:
    others_for_harm = [s_harm_marg] * (rcs.N_HARMFUL - 1) + [s_null] * rcs.N_EXACT_NULL + [s_ben] * rcs.N_BENEFICIAL
    others_for_ben = [s_harm_marg] * rcs.N_HARMFUL + [s_null] * rcs.N_EXACT_NULL + [s_ben] * (rcs.N_BENEFICIAL - 1)
    phi_harm = exact_fcfs_slot_availability(others_for_harm, m_cap)
    phi_ben = exact_fcfs_slot_availability(others_for_ben, m_cap)
    reach_ben = phi_ben * s_ben
    reach_harm_rho1 = phi_harm * s1

    # 2. Replay Block 2A (rho=1.0) and Block 4 (r=10, rho=1.0) with exact locked seeds for paired CIs
    block_seeds = study["metadata"]["block_seeds"]
    R = study["metadata"]["R_streams"]

    # Replay Block 2A up to rho = 1.00 (exact seed consumption!)
    rng2 = np.random.default_rng(block_seeds[1])
    rho_grid_2a = [-0.20, 0.00, 0.25, 0.50, 0.75, 0.90, 1.00]
    b2a_rho1_ci = None
    for rho in rho_grid_2a:
        data = rcs.simulate_mech_b_streams(rng2, R, rho, n1=rcs.STAGE1_N, n2_max=rcs.N_MAX_SGM)
        types, s1_arr, D2 = data["types"], data["s1"], data["D2"]
        aud_sel, slot_sel = rcs.route_stream_audits(s1_arr, tau, m_cap, cap_rule="fcfs")
        aud_rnd = np.zeros((R, rcs.STREAM_LENGTH), dtype=bool)
        slot_rnd = np.zeros((R, rcs.STREAM_LENGTH), dtype=np.int32)
        for r_i in range(R):
            chosen = np.sort(rng2.choice(rcs.STREAM_LENGTH, size=m_cap, replace=False))
            aud_rnd[r_i, chosen] = True
            slot_rnd[r_i, chosen] = np.arange(1, m_cap + 1, dtype=np.int32)
        if abs(rho - 1.0) < 1e-9:
            app_s, _ = rcs.evaluate_stage2_decisions(D2, aud_sel, slot_sel, "PACE", m_cap, 0.0, rcs.N_MAX_PACE)
            app_r, _ = rcs.evaluate_stage2_decisions(D2, aud_rnd, slot_rnd, "PACE", m_cap, 0.0, rcs.N_MAX_PACE)
            is_h, is_b = (types == -1), (types == 1)
            hs = np.sum(app_s & is_h, axis=1).astype(np.float64)
            bs = np.sum(app_s & is_b, axis=1).astype(np.float64)
            hr = np.sum(app_r & is_h, axis=1).astype(np.float64)
            br = np.sum(app_r & is_b, axis=1).astype(np.float64)
            rng_b = np.random.default_rng(rcs.BOOT_SEED)
            idx = rng_b.integers(0, R, size=(2000, R))
            rat_s = np.sum(bs[idx], axis=1) / np.sum(hs[idx], axis=1)
            rat_r = np.sum(br[idx], axis=1) / np.sum(hr[idx], axis=1)
            diff = rat_s - rat_r
            b2a_rho1_ci = {
                "sel_ben_per_harm": float(np.sum(bs) / np.sum(hs)),
                "unif_ben_per_harm": float(np.sum(br) / np.sum(hr)),
                "diff_point": float(np.sum(bs) / np.sum(hs) - np.sum(br) / np.sum(hr)),
                "ci95": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))],
            }

    # Replay Block 4 datasets up to rho = 1.00 (exact seed consumption!)
    rng4 = np.random.default_rng(block_seeds[3])
    b4_r10_rho1_cis = None
    for rho in [0.00, 0.25, 0.50, 0.75, 1.00]:
        types = rcs.generate_stream_types(rng4, R, ordering="random")
        v1 = np.zeros((R, rcs.STREAM_LENGTH), dtype=np.int8)
        v2 = np.zeros((R, rcs.STREAM_LENGTH), dtype=np.int8)
        h_mask = types == -1
        v1_h, v2_h = rcs.sample_bivariate_bernoulli(rng4, (int(np.sum(h_mask)),), rcs.MECH_B_PI1, rcs.MECH_B_PI2, rho)
        v1[h_mask], v2[h_mask] = v1_h, v2_h
        s1_arr = np.empty((R, rcs.STREAM_LENGTH), dtype=np.float64)
        D2_corr = np.empty((R, rcs.STREAM_LENGTH, rcs.N_MAX_PACE), dtype=np.float64)
        for tp_val, delta in ((-1, -rcs.DELTA_HARM), (0, 0.0), (1, rcs.DELTA_BEN)):
            mask = types == tp_val
            cnt = int(np.sum(mask))
            yi1, yc1 = rcs.sample_paired_outcomes_matrix(rng4, (cnt, rcs.STAGE1_N), rcs.ANCHOR_P0, delta)
            if tp_val == -1:
                eta1 = rcs.MECH_B_BAR1 / (1.0 - (rcs.ANCHOR_P0 + delta))
                flips1 = (yc1 == 0) & (v1[mask][:, None] == 1) & (rng4.random(yc1.shape) < eta1)
                D1 = (np.where(flips1, 1, yc1) - yi1).astype(np.float64)
            else:
                D1 = (yc1 - yi1).astype(np.float64)
            s1_arr[mask] = np.mean(D1, axis=1)
            yi2, yc2 = rcs.sample_paired_outcomes_matrix(rng4, (cnt, rcs.N_MAX_PACE), rcs.ANCHOR_P0, delta)
            if tp_val == -1:
                eta2 = rcs.MECH_B_BAR2 / (1.0 - (rcs.ANCHOR_P0 + delta))
                flips2 = (yc2 == 0) & (v2[mask][:, None] == 1) & (rng4.random(yc2.shape) < eta2)
                D2_corr[mask] = (np.where(flips2, 1, yc2) - yi2).astype(np.float64)
            else:
                D2_corr[mask] = (yc2 - yi2).astype(np.float64)
        u_rand_aud = rng4.random((R, rcs.STREAM_LENGTH))

        if abs(rho - 1.0) < 1e-9:
            aud_fcfs, slot_fcfs = rcs.route_stream_audits(s1_arr, tau, m_cap, cap_rule="fcfs")
            app_sel, _ = rcs.evaluate_stage2_decisions(D2_corr, aud_fcfs, slot_fcfs, "PACE", m_cap, 0.0, rcs.N_MAX_PACE)
            all_aud = np.ones((R, rcs.STREAM_LENGTH), dtype=bool)
            all_slots = np.broadcast_to(np.arange(1, rcs.STREAM_LENGTH + 1, dtype=np.int32)[None, :], (R, rcs.STREAM_LENGTH))
            app_all, _ = rcs.evaluate_stage2_decisions(D2_corr, all_aud, all_slots, "PACE", rcs.STREAM_LENGTH, 0.0, rcs.N_MAX_PACE)

            q_m = study["block4_cost_matched"]["phase_grid_cesc_0"]["10.0"]["1.00"]["q_rand_match"]
            aud_rand = u_rand_aud < q_m
            app_rand = app_all & aud_rand

            is_h, is_b = (types == -1), (types == 1)
            fwer_s = np.any(app_sel & is_h, axis=1).astype(np.float64)
            fwer_r = np.any(app_rand & is_h, axis=1).astype(np.float64)
            fwer_ci = rcs.paired_diff_bootstrap_ci(fwer_s, fwer_r)

            hs = np.sum(app_sel & is_h, axis=1).astype(np.float64)
            bs = np.sum(app_sel & is_b, axis=1).astype(np.float64)
            hr = np.sum(app_rand & is_h, axis=1).astype(np.float64)
            br = np.sum(app_rand & is_b, axis=1).astype(np.float64)
            rng_b = np.random.default_rng(rcs.BOOT_SEED)
            idx = rng_b.integers(0, R, size=(2000, R))
            rat_s = np.sum(bs[idx], axis=1) / np.sum(hs[idx], axis=1)
            rat_r = np.sum(br[idx], axis=1) / np.sum(hr[idx], axis=1)
            diff_bh = rat_s - rat_r

            # Assert exact parity with archived JSON!
            arch = study["block4_cost_matched"]["phase_grid_cesc_0"]["10.0"]["1.00"]
            assert abs(float(np.mean(fwer_s)) - arch["selective_fcfs_pace"]["fwer_harm"]) < 1e-12
            assert abs(float(np.mean(fwer_r)) - arch["uniform_random_matched"]["fwer_harm"]) < 1e-12

            b4_r10_rho1_cis = {
                "fwer_harm_sel": float(np.mean(fwer_s)),
                "fwer_harm_unif": float(np.mean(fwer_r)),
                "fwer_harm_diff_ci95": fwer_ci,
                "ben_per_harm_sel": float(np.sum(bs) / np.sum(hs)),
                "ben_per_harm_unif": float(np.sum(br) / np.sum(hr)),
                "ben_per_harm_diff_ci95": [float(np.quantile(diff_bh, 0.025)), float(np.quantile(diff_bh, 0.975))],
            }

    # 3. Extract Block 2B unlabeled-quantile sensitivity directly from archived JSON
    f2b = study["block2_factorial"]["factorial_2b_ordering_bias"]
    unlabeled_sens = {}
    for k in (
        "random|s1_20|s2_oracle_0|fcfs",
        "random|s1_45|s2_oracle_0|fcfs",
        "front_loaded_harmful|s1_20|s2_oracle_0|fcfs",
        "front_loaded_harmful|s1_45|s2_oracle_0|fcfs",
    ):
        unlabeled_sens[k] = {
            "frozen_tau_ben_rate": f2b[k]["PACE"]["beneficial_rate"],
            "unlabeled_quantile_tau": f2b[k]["unlabeled_quantile_sensitivity_PACE"]["tau_unlabeled"],
            "unlabeled_quantile_ben_rate": f2b[k]["unlabeled_quantile_sensitivity_PACE"]["beneficial_rate"],
        }

    out = {
        "exact_population_fcfs_at_tau_0p018": {
            "tau": tau,
            "s1_blind_harm": s1,
            "s0_ordinary_harm": s0,
            "s_exact_null": s_null,
            "s_ben": s_ben,
            "phi_slot_harm": phi_harm,
            "phi_slot_ben": phi_ben,
            "reach_ben": reach_ben,
            "reach_harm_rho1": reach_harm_rho1,
            "pop_efficiency_ratio_ben_over_harm_rho1": reach_ben / reach_harm_rho1,
        },
        "block2a_rho1_ben_per_harm_paired_ci": b2a_rho1_ci,
        "block4_r10_rho1_paired_cis": b4_r10_rho1_cis,
        "block2b_unlabeled_quantile_sensitivity": unlabeled_sens,
    }
    out_path = WORKSPACE_DIR / "results" / "extra_verification_metrics.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
