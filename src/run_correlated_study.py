#!/usr/bin/env python3
"""Prospective experimental study for Correlated Two-Stage Sequential Release Gates (v2).

Protocol ID: RG-CORR-V2-2026-12-24
Frozen protocol: ../protocol/FROZEN_PROTOCOL_V2.md (verified via SHA-256 lock).

Implements all five pre-registered experimental blocks:
  - Block 1: Harm-protection margin cliff & exact-null separation (Theorem 1).
  - Block 2: Decoupled factorial study crossing ordering, Stage-1 bias, Stage-2 bias,
             shared-error correlation rho at fixed marginals (Mechanism B, fresh tasks),
             Stage-1 sharpness ablation (N1), fresh-vs-reused task control (Mechanism A1/A2),
             and decoupled workload shift (Theorem 2 & Proposition 2.1).
  - Block 3: Margin-shifted betting e-process & minimax power collapse (Theorem 3).
  - Block 4: Cost-matched comparison & (r, rho) phase diagram across Single-Stage Stage 1,
             Cost-Matched Reduced Single-Stage Stage 2, Cost-Matched Uniform Random Auditing,
             Selective Two-Stage (FCFS & Epoch Rollover), Margin-Shifted Robust Selective,
             and Idealized Oracle Stage 2, charging Stage 1, Stage 2, escalation, and
             empirical latency (Theorem 4).
  - Block 5: Empirical validation on immutable non-sensitive saved-record fixtures on disk
             (effect_e2e, ui_readback, incremental_value, AgentRewardBench, Voyager v3,
             WebArena-Verified) plus explicit missing-evidence audit.

Dependencies: Python 3.10+ standard library and NumPy only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Frozen Protocol Constants (RG-CORR-V2-2026-12-24)
# ---------------------------------------------------------------------------
PROTOCOL_ID = "RG-CORR-V2-2026-12-24"
DEBUG_SEED = 2026122400
DEV_SEED = 2026122401
TEST_MASTER_SEED = 2026122499
BOOT_SEED = 2026122477

DEFAULT_R = 400
DEFAULT_R_DEV = 300
STREAM_LENGTH = 25
N_HARMFUL = 5
N_EXACT_NULL = 15
N_BENEFICIAL = 5

ANCHOR_P0 = 0.55
DELTA_HARM = 0.05
DELTA_BEN = 0.05
D_PAIR_TARGET = 0.20
ALPHA = 0.05
# Implied stream-level harmful FWER ceiling for N_HARMFUL independent alpha-level tests (~0.2262)
MAX_IMPLIED_FWER_HARM = 1.0 - (1.0 - ALPHA) ** N_HARMFUL

STAGE1_N = 500
N_MAX_PACE = 1000
N_MAX_SGM = 1200

PACE_ONS_LAM0 = 0.15
PACE_ONS_A0 = 1.0
PACE_ONS_LAM_MAX = 0.50
SGM_LAMBDAS = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40], dtype=np.float64)

# Mechanism B fixed-marginal blind-spot benchmark parameters
MECH_B_PI1 = 0.20
MECH_B_PI2 = 0.20
MECH_B_BAR1 = 0.15  # b1 = 0.03
MECH_B_BAR2 = 0.10  # b2 = 0.02 << DELTA_HARM = 0.05

# Workload shift parameters (matched to locked pilot for direct continuity)
WL_FAULT_PREVALENCE = 0.20
WL_CLEAN_HARM_DELTA = 0.025
WL_FAULT_COND_FAIL = 0.70

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
PROTOCOL_PATH = WORKSPACE_DIR / "protocol" / "FROZEN_PROTOCOL_V2.md"
PROTOCOL_LOCK_PATH = WORKSPACE_DIR / "protocol" / "PROTOCOL_LOCK.sha256"
LOCKED_PILOT_SUMMARY = Path(
    os.environ.get(
        "RELEASE_GATE_PILOT_SUMMARY",
        str(WORKSPACE_DIR.parent / "release-gate-stress-pilot" / "results" / "summary.json"),
    )
)

# Optional external empirical fixtures (read-only; configured via env vars or relative dir)
_FIXTURES_ROOT = Path(os.environ.get("CORRELATED_GATES_FIXTURES_DIR", str(WORKSPACE_DIR / "fixtures")))
EMPIRICAL_FIXTURES: Dict[str, Path] = {
    "effect_e2e": _FIXTURES_ROOT / "effect_e2e" / "results.json",
    "ui_readback": _FIXTURES_ROOT / "ui_readback" / "results.json",
    "incremental_value": _FIXTURES_ROOT / "incremental_value" / "score.json",
    "arb_workarena": _FIXTURES_ROOT / "arb_and_workarena_audit.json",
    "bon_crossbench": _FIXTURES_ROOT / "bon_and_crossbench_results.json",
}


# ---------------------------------------------------------------------------
# Protocol Lock & Statistical Helpers
# ---------------------------------------------------------------------------
def verify_protocol_lock() -> str:
    """Verify FROZEN_PROTOCOL_V2.md matches its locked SHA-256 digest."""
    actual = hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()
    if PROTOCOL_LOCK_PATH.exists():
        expected = PROTOCOL_LOCK_PATH.read_text().strip().split()[0]
        if actual != expected:
            raise RuntimeError(
                f"Protocol SHA-256 mismatch: actual={actual} != locked={expected}"
            )
    return actual


def harmonic_number(m: int) -> float:
    if m < 1:
        raise ValueError("m must be >= 1")
    return float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))


def sgm_harmonic_alpha(slot_index: int, max_confirmations: int, alpha: float = ALPHA) -> float:
    if slot_index < 1 or slot_index > max_confirmations:
        raise ValueError(f"slot_index={slot_index} outside 1..{max_confirmations}")
    return alpha / (slot_index * harmonic_number(max_confirmations))


def hard_integer_cap(q_stream: float, stream_length: int = STREAM_LENGTH) -> int:
    if not (math.isfinite(q_stream) and 0.0 <= q_stream <= 1.0):
        raise ValueError(f"Invalid q_stream={q_stream}")
    if q_stream == 0.0:
        return 0
    if q_stream == 1.0:
        return stream_length
    return int(math.floor(q_stream * stream_length + 1e-12))


def epoch_cumulative_cap(
    step_idx: int,
    m_cap: int,
    stream_length: int = STREAM_LENGTH,
    n_epochs: int = 5,
) -> int:
    if m_cap <= 0:
        return 0
    if m_cap >= stream_length:
        return stream_length
    epoch_size = stream_length / n_epochs
    epoch_num = min(n_epochs, int(step_idx // epoch_size) + 1)
    if epoch_num == n_epochs:
        return m_cap
    return max(1, min(m_cap, int(math.floor(m_cap * epoch_num / n_epochs))))


def binomial_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [
        lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        for j in range(k + 1)
    ]
    m = max(log_terms)
    return min(1.0, math.exp(m) * sum(math.exp(lt - m) for lt in log_terms))


def clopper_pearson_ci(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float, float]:
    """Return (two_sided_lo, two_sided_hi, one_sided_ucb) exact Clopper-Pearson bounds."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid k={k}, n={n}")
    alpha = 1.0 - confidence

    # One-sided upper bound at confidence level
    if k == n:
        ucb = 1.0
    elif k == 0:
        ucb = 1.0 - (alpha ** (1.0 / n))
    else:
        lo, hi = 0.0, 1.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if binomial_cdf(k, n, mid) > alpha:
                lo = mid
            else:
                hi = mid
        ucb = hi

    # Two-sided upper bound (alpha / 2)
    if k == n:
        hi2 = 1.0
    elif k == 0:
        hi2 = 1.0 - ((alpha / 2.0) ** (1.0 / n))
    else:
        lo, hi = 0.0, 1.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if binomial_cdf(k, n, mid) > alpha / 2.0:
                lo = mid
            else:
                hi = mid
        hi2 = hi

    # Two-sided lower bound (alpha / 2)
    if k == 0:
        lo2 = 0.0
    elif k == n:
        lo2 = (alpha / 2.0) ** (1.0 / n)
    else:
        lo, hi = 0.0, 1.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if 1.0 - binomial_cdf(k - 1, n, mid) > alpha / 2.0:
                hi = mid
            else:
                lo = mid
        lo2 = lo

    return lo2, hi2, ucb


def paired_diff_bootstrap_ci(
    a_per_stream: np.ndarray,
    b_per_stream: np.ndarray,
    n_boot: int = 2000,
    seed: int = BOOT_SEED,
) -> Dict[str, float]:
    """Paired stream-level bootstrap 95% CI for mean(a - b)."""
    diff = np.asarray(a_per_stream, dtype=np.float64) - np.asarray(b_per_stream, dtype=np.float64)
    r = diff.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, r, size=(n_boot, r))
    means = np.mean(diff[idx], axis=1)
    return {
        "diff_mean": float(np.mean(diff)),
        "ci95_lo": float(np.quantile(means, 0.025)),
        "ci95_hi": float(np.quantile(means, 0.975)),
    }


# ---------------------------------------------------------------------------
# E-Processes (Scalar Reference & Fast Exact Vectorized Batch)
# ---------------------------------------------------------------------------
def admissible_lam_max(m0: float, base_cap: float = PACE_ONS_LAM_MAX) -> float:
    if m0 < 0.0 or m0 >= 1.0:
        raise ValueError(f"m0={m0} must be in [0, 1)")
    return min(base_cap, 0.99 / (1.0 + m0))


def sgm_lambdas_for_shift(m0: float) -> np.ndarray:
    cap = 0.95 / (1.0 + m0)
    if float(np.max(SGM_LAMBDAS)) < cap:
        return SGM_LAMBDAS.copy()
    return SGM_LAMBDAS * (cap / float(np.max(SGM_LAMBDAS)))


def pace_ons_decide_scalar(
    D: np.ndarray,
    alpha: float = ALPHA,
    m0: float = 0.0,
    lam0: float = PACE_ONS_LAM0,
    A0: float = PACE_ONS_A0,
) -> Tuple[bool, int]:
    """Reference scalar PACE-ONS with optional margin shift m0."""
    lam_max = admissible_lam_max(m0)
    lam = min(lam0, lam_max)
    A = A0
    c_ons = 2.0 / (2.0 - math.log(3.0))
    thresh = math.log(1.0 / alpha)
    log_w = 0.0
    for i in range(D.size):
        d = float(D[i]) - m0
        log_w += math.log1p(lam * d)
        if log_w >= thresh:
            return True, i + 1
        z = d / (1.0 + lam * d)
        A += z * z
        lam = lam + c_ons * z / A
        if lam < 0.0:
            lam = 0.0
        elif lam > lam_max:
            lam = lam_max
    return False, int(D.size)


def pace_ons_decide_batch(
    D: np.ndarray,
    alphas: np.ndarray,
    m0: float = 0.0,
    lam0: float = PACE_ONS_LAM0,
    A0: float = PACE_ONS_A0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact vectorized PACE-ONS over K updates of shape (K, N_max)."""
    K, n_max = D.shape
    if K == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int32)
    lam_max = admissible_lam_max(m0)
    lam = np.full(K, min(lam0, lam_max), dtype=np.float64)
    A = np.full(K, A0, dtype=np.float64)
    c_ons = 2.0 / (2.0 - math.log(3.0))
    thresh = np.log(1.0 / np.asarray(alphas, dtype=np.float64))
    log_w = np.zeros(K, dtype=np.float64)
    approved = np.zeros(K, dtype=bool)
    stop_n = np.full(K, n_max, dtype=np.int32)
    active = np.ones(K, dtype=bool)

    for i in range(n_max):
        if not np.any(active):
            break
        d = D[:, i] - m0
        prod_term = lam * d
        log_w = np.where(active, log_w + np.log1p(np.where(active, prod_term, 0.0)), log_w)
        newly_crossed = active & (log_w >= thresh)
        if np.any(newly_crossed):
            approved[newly_crossed] = True
            stop_n[newly_crossed] = i + 1
            active[newly_crossed] = False
        if not np.any(active):
            break
        z = np.where(active, d / (1.0 + np.where(active, prod_term, 0.0)), 0.0)
        A = np.where(active, A + z * z, A)
        lam_new = np.clip(lam + c_ons * z / A, 0.0, lam_max)
        lam = np.where(active, lam_new, lam)

    return approved, stop_n


def sgm_decide_scalar(
    D: np.ndarray,
    alpha_slot: float,
    m0: float = 0.0,
) -> Tuple[bool, int]:
    """Reference scalar SGM 7-point betting mixture with optional margin shift m0."""
    lams = sgm_lambdas_for_shift(m0)
    D_shift = np.asarray(D, dtype=np.float64) - m0
    log_terms = np.cumsum(np.log1p(lams[:, None] * D_shift[None, :]), axis=1)
    m = np.max(log_terms, axis=0)
    log_e = m + np.log(np.mean(np.exp(log_terms - m[None, :]), axis=0))
    thresh = math.log(1.0 / alpha_slot)
    crossings = np.flatnonzero(log_e >= thresh)
    if crossings.size > 0:
        return True, int(crossings[0] + 1)
    return False, int(D.size)


def sgm_decide_batch(
    D: np.ndarray,
    alpha_slots: np.ndarray,
    m0: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact vectorized SGM 7-point betting mixture over K updates of shape (K, N_max)."""
    K, n_max = D.shape
    if K == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int32)
    lams = sgm_lambdas_for_shift(m0)
    D_shift = np.asarray(D, dtype=np.float64) - m0
    # Compute log_e in chunks if K is large to keep peak memory tiny
    approved = np.zeros(K, dtype=bool)
    stop_n = np.full(K, n_max, dtype=np.int32)
    thresh = np.log(1.0 / np.asarray(alpha_slots, dtype=np.float64))
    chunk = 512
    for s0 in range(0, K, chunk):
        s1 = min(K, s0 + chunk)
        dc = D_shift[s0:s1]  # (C, N)
        # (L, C, N)
        log_terms = np.cumsum(np.log1p(lams[:, None, None] * dc[None, :, :]), axis=2)
        mx = np.max(log_terms, axis=0)
        log_e = mx + np.log(np.mean(np.exp(log_terms - mx[None, :, :]), axis=0))
        hit = log_e >= thresh[s0:s1, None]
        any_hit = np.any(hit, axis=1)
        approved[s0:s1] = any_hit
        first_idx = np.argmax(hit, axis=1)
        stop_n[s0:s1] = np.where(any_hit, first_idx + 1, n_max)
    return approved, stop_n


# ---------------------------------------------------------------------------
# Outcome Generation & Corruption Mechanisms
# ---------------------------------------------------------------------------
def sample_paired_outcomes_matrix(
    rng: np.random.Generator,
    shape: Tuple[int, ...],
    p_inc: float,
    delta: float,
    d_target: float = D_PAIR_TARGET,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample paired binary arrays (Y_inc, Y_cand) with strict probability bounds."""
    p_cand = p_inc + delta
    if not (0.01 - 1e-12 <= p_inc <= 0.99 + 1e-12):
        raise ValueError(f"p_inc={p_inc:.5f} outside [0.01, 0.99]")
    if not (0.01 - 1e-12 <= p_cand <= 0.99 + 1e-12):
        raise ValueError(f"p_cand={p_cand:.5f} outside [0.01, 0.99]")
    d_max = min(p_inc + p_cand, 2.0 - p_inc - p_cand)
    d = max(abs(delta), min(d_target, d_max))
    p10 = 0.5 * (d + delta)
    p01 = 0.5 * (d - delta)
    p11 = p_inc - p01
    if min(p11, p10, p01, 1.0 - (p11 + p10 + p01)) < -1e-12:
        raise ValueError("Invalid paired cell probabilities")

    u = rng.random(shape)
    y_inc = ((u < p11) | ((u >= p11 + p10) & (u < p11 + p10 + p01))).astype(np.int8)
    y_cand = (u < (p11 + p10)).astype(np.int8)
    return y_inc, y_cand


def apply_candidate_false_pass(
    rng: np.random.Generator,
    y_inc: np.ndarray,
    y_cand: np.ndarray,
    eta: float,
) -> np.ndarray:
    """Flip Y_cand=0 -> 1 independently w.p. eta, returning D = Y_cand_obs - Y_inc."""
    if eta <= 0.0:
        return (y_cand - y_inc).astype(np.float64)
    if eta > 1.0 + 1e-12:
        raise ValueError(f"eta={eta:.5f} exceeds 1.0")
    eta = min(1.0, eta)
    flips = (y_cand == 0) & (rng.random(y_cand.shape) < eta)
    y_obs = np.where(flips, 1, y_cand)
    return (y_obs - y_inc).astype(np.float64)


def apply_symmetric_noise(
    rng: np.random.Generator,
    y_inc: np.ndarray,
    y_cand: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Flip Y_inc and Y_cand independently w.p. eps."""
    if eps <= 0.0:
        return (y_cand - y_inc).astype(np.float64)
    f_inc = rng.random(y_inc.shape) < eps
    f_cand = rng.random(y_cand.shape) < eps
    y_i = np.where(f_inc, 1 - y_inc, y_inc)
    y_c = np.where(f_cand, 1 - y_cand, y_cand)
    return (y_c - y_i).astype(np.float64)


def sample_bivariate_bernoulli(
    rng: np.random.Generator,
    shape: Tuple[int, ...],
    pi1: float,
    pi2: float,
    rho: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample (V1, V2) in {0,1}^2 with exact marginals (pi1, pi2) and correlation rho."""
    cov = rho * math.sqrt(pi1 * (1.0 - pi1) * pi2 * (1.0 - pi2))
    p11 = pi1 * pi2 + cov
    p10 = pi1 - p11
    p01 = pi2 - p11
    p00 = 1.0 - p11 - p10 - p01
    if min(p11, p10, p01, p00) < -1e-12:
        raise ValueError(f"Infeasible rho={rho} for pi1={pi1}, pi2={pi2}")
    p11 = max(0.0, p11)
    p10 = max(0.0, p10)
    p01 = max(0.0, p01)
    u = rng.random(shape)
    v1 = (u < (p11 + p10)).astype(np.int8)
    v2 = ((u < p11) | ((u >= p11 + p10) & (u < p11 + p10 + p01))).astype(np.int8)
    return v1, v2


def generate_stream_types(
    rng: np.random.Generator,
    R: int,
    ordering: str = "random",
) -> np.ndarray:
    """Generate update type matrix of shape (R, T) with values in {-1 (H), 0 (N0), +1 (B)}."""
    base = np.array([-1] * N_HARMFUL + [0] * N_EXACT_NULL + [1] * N_BENEFICIAL, dtype=np.int8)
    types = np.empty((R, STREAM_LENGTH), dtype=np.int8)
    if ordering == "random":
        for r in range(R):
            types[r] = rng.permutation(base)
    elif ordering == "front_loaded_harmful":
        tail_base = np.array([0] * N_EXACT_NULL + [1] * N_BENEFICIAL, dtype=np.int8)
        for r in range(R):
            types[r, :N_HARMFUL] = -1
            types[r, N_HARMFUL:] = rng.permutation(tail_base)
    else:
        raise ValueError(f"Unknown ordering={ordering}")
    return types


# ---------------------------------------------------------------------------
# Out-of-Regime Clean Threshold Calibration (DEV_SEED ONLY, ZERO LABELS!)
# ---------------------------------------------------------------------------
def calibrate_out_of_regime_taus(
    q_values: Sequence[float] = (0.20, 0.30),
    n1_values: Sequence[int] = (100, 500, 2000),
    r_dev: int = DEFAULT_R_DEV,
    dev_seed: int = DEV_SEED,
) -> Dict[str, Dict[str, float]]:
    """Calibrate clean Stage-1 score quantiles on DEV_SEED with ZERO ground-truth labels."""
    rng = np.random.default_rng(dev_seed)
    types = generate_stream_types(rng, r_dev, ordering="random")
    out: Dict[str, Dict[str, float]] = {}
    for n1 in n1_values:
        scores = np.empty((r_dev, STREAM_LENGTH), dtype=np.float64)
        for tp_val, delta in ((-1, -DELTA_HARM), (0, 0.0), (1, DELTA_BEN)):
            mask = types == tp_val
            cnt = int(np.sum(mask))
            y_i, y_c = sample_paired_outcomes_matrix(rng, (cnt, n1), ANCHOR_P0, delta)
            scores[mask] = np.mean((y_c - y_i).astype(np.float64), axis=1)
        flat = scores.ravel()
        out[str(n1)] = {f"{q:.2f}": float(np.quantile(flat, 1.0 - q)) for q in q_values}
    return out


# ---------------------------------------------------------------------------
# Stream Evaluator & Metric Aggregator
# ---------------------------------------------------------------------------
def summarize_stream_results(
    types: np.ndarray,
    audited: np.ndarray,
    approved: np.ndarray,
    n1_used: np.ndarray,
    n2_used: np.ndarray,
    cost_r: float = 1.0,
    c_esc: float = 0.0,
) -> Dict[str, Any]:
    """Compute all pre-specified estimands with exact denominators & Clopper-Pearson CIs."""
    R, T = types.shape
    is_h = types == -1
    is_n0 = types == 0
    is_b = types == 1
    is_null = is_h | is_n0

    h_app_stream = np.any(approved & is_h, axis=1)
    n0_app_stream = np.any(approved & is_n0, axis=1)
    null_app_stream = np.any(approved & is_null, axis=1)

    h_k = int(np.sum(h_app_stream))
    n0_k = int(np.sum(n0_app_stream))
    null_k = int(np.sum(null_app_stream))

    h_lo, h_hi, h_ucb = clopper_pearson_ci(h_k, R)
    n0_lo, n0_hi, n0_ucb = clopper_pearson_ci(n0_k, R)
    nu_lo, nu_hi, nu_ucb = clopper_pearson_ci(null_k, R)

    h_tot = int(np.sum(is_h))
    n0_tot = int(np.sum(is_n0))
    b_tot = int(np.sum(is_b))

    h_app_cnt = int(np.sum(approved & is_h))
    n0_app_cnt = int(np.sum(approved & is_n0))
    b_app_cnt = int(np.sum(approved & is_b))

    h_aud_cnt = int(np.sum(audited & is_h))
    n0_aud_cnt = int(np.sum(audited & is_n0))
    b_aud_cnt = int(np.sum(audited & is_b))
    tot_aud_cnt = int(np.sum(audited))

    pd_h_lo, pd_h_hi, pd_h_ucb = clopper_pearson_ci(h_app_cnt, h_tot)
    b_lo, b_hi, _ = clopper_pearson_ci(b_app_cnt, b_tot)

    # Cost per stream in Stage-1 pair units
    stream_cost = np.sum(n1_used, axis=1) + np.sum(
        audited.astype(np.float64) * (cost_r * n2_used + c_esc), axis=1
    )

    ben_per_harm = float(b_app_cnt / h_app_cnt) if h_app_cnt > 0 else None

    return {
        "streams": R,
        "fwer_harm_count": h_k,
        "fwer_harm": h_k / R,
        "fwer_harm_ci95": [h_lo, h_hi],
        "fwer_harm_ucb95": h_ucb,
        "fwer_exact_null_count": n0_k,
        "fwer_exact_null": n0_k / R,
        "fwer_exact_null_ci95": [n0_lo, n0_hi],
        "fwer_exact_null_ucb95": n0_ucb,
        "fwer_composite_null_count": null_k,
        "fwer_composite_null": null_k / R,
        "fwer_composite_null_ci95": [nu_lo, nu_hi],
        "fwer_composite_null_ucb95": nu_ucb,
        "harm_approved_count": h_app_cnt,
        "harm_total_count": h_tot,
        "per_decision_harm": h_app_cnt / h_tot,
        "per_decision_harm_ci95": [pd_h_lo, pd_h_hi],
        "per_decision_harm_ucb95": pd_h_ucb,
        "exact_null_approved_count": n0_app_cnt,
        "exact_null_total_count": n0_tot,
        "per_decision_exact_null": n0_app_cnt / n0_tot,
        "beneficial_approved_count": b_app_cnt,
        "beneficial_total_count": b_tot,
        "beneficial_rate": b_app_cnt / b_tot,
        "beneficial_rate_ci95": [b_lo, b_hi],
        "audited_total_count": tot_aud_cnt,
        "audited_harm_count": h_aud_cnt,
        "audited_exact_null_count": n0_aud_cnt,
        "audited_beneficial_count": b_aud_cnt,
        "mean_audits_per_stream": tot_aud_cnt / R,
        "cond_pdec_harm": (h_app_cnt / h_aud_cnt) if h_aud_cnt > 0 else None,
        "cond_pdec_exact_null": (n0_app_cnt / n0_aud_cnt) if n0_aud_cnt > 0 else None,
        "ben_per_harm": ben_per_harm,
        "mean_n1_per_stream": float(np.mean(np.sum(n1_used, axis=1))),
        "mean_n2_per_audited": float(np.sum(n2_used[audited]) / tot_aud_cnt) if tot_aud_cnt > 0 else 0.0,
        "mean_cost_c1_per_stream": float(np.mean(stream_cost)),
        "_per_stream_harm_any": h_app_stream.astype(np.float64),
        "_per_stream_harm_rate": np.sum(approved & is_h, axis=1).astype(np.float64) / N_HARMFUL,
        "_per_stream_ben_rate": np.sum(approved & is_b, axis=1).astype(np.float64) / N_BENEFICIAL,
    }


def strip_private_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def route_stream_audits(
    s1_scores: np.ndarray,
    tau: float,
    m_cap: int,
    cap_rule: str = "fcfs",
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (audited[R, T], slot_idx[R, T]) where slot_idx is 1..m_cap if audited else 0."""
    R, T = s1_scores.shape
    audited = np.zeros((R, T), dtype=bool)
    slot_idx = np.zeros((R, T), dtype=np.int32)
    if m_cap <= 0:
        return audited, slot_idx
    passes = s1_scores >= tau
    for t in range(T):
        cum_before = np.sum(audited[:, :t], axis=1)
        if cap_rule == "fcfs":
            cap_t = m_cap
        elif cap_rule == "epoch_rollover":
            cap_t = epoch_cumulative_cap(t, m_cap, T)
        else:
            raise ValueError(f"Unknown cap_rule={cap_rule}")
        take = passes[:, t] & (cum_before < cap_t)
        audited[:, t] = take
        slot_idx[:, t] = np.where(take, cum_before + 1, 0)
    return audited, slot_idx


def evaluate_stage2_decisions(
    D2_all: np.ndarray,
    audited: np.ndarray,
    slot_idx: np.ndarray,
    gate: str,
    m_cap: int,
    m0: float = 0.0,
    n_max_cap: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run gate ('PACE' or 'SGM') on audited (r, t) cells of D2_all[R, T, N_max]."""
    R, T, N_avail = D2_all.shape
    n_use = N_avail if n_max_cap is None else min(N_avail, int(n_max_cap))
    approved = np.zeros((R, T), dtype=bool)
    n2_used = np.zeros((R, T), dtype=np.int32)
    rr, tt = np.nonzero(audited)
    if rr.size == 0:
        return approved, n2_used
    D_sub = D2_all[rr, tt, :n_use]
    if gate == "PACE":
        alphas = np.full(rr.size, ALPHA, dtype=np.float64)
        app_sub, stop_sub = pace_ons_decide_batch(D_sub, alphas, m0=m0)
    elif gate == "SGM":
        h_m = harmonic_number(max(1, m_cap))
        slots = slot_idx[rr, tt].astype(np.float64)
        alphas = ALPHA / (slots * h_m)
        app_sub, stop_sub = sgm_decide_batch(D_sub, alphas, m0=m0)
    else:
        raise ValueError(f"Unknown gate={gate}")
    approved[rr, tt] = app_sub
    n2_used[rr, tt] = stop_sub
    return approved, n2_used


# ---------------------------------------------------------------------------
# Block 1: Harm-Protection Margin Cliff & Exact-Null Separation (Theorem 1)
# ---------------------------------------------------------------------------
def run_block1_margin_cliff(
    R: int,
    tau_clean_30: float,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    m_cap = hard_integer_cap(0.30, STREAM_LENGTH)  # 7
    types = generate_stream_types(rng, R, ordering="random")

    # Clean Stage 1 (beta_1 = 0)
    s1 = np.empty((R, STREAM_LENGTH), dtype=np.float64)
    for tp_val, delta in ((-1, -DELTA_HARM), (0, 0.0), (1, DELTA_BEN)):
        mask = types == tp_val
        yi, yc = sample_paired_outcomes_matrix(rng, (int(np.sum(mask)), STAGE1_N), ANCHOR_P0, delta)
        s1[mask] = np.mean((yc - yi).astype(np.float64), axis=1)

    audited, slot_idx = route_stream_audits(s1, tau_clean_30, m_cap, cap_rule="fcfs")
    n1_arr = np.full((R, STREAM_LENGTH), STAGE1_N, dtype=np.int32)

    # Pre-sample base Stage-2 paired outcomes (CRN across bias levels!)
    n_max_buf = max(N_MAX_PACE, N_MAX_SGM)
    yi2 = np.empty((R, STREAM_LENGTH, n_max_buf), dtype=np.int8)
    yc2 = np.empty((R, STREAM_LENGTH, n_max_buf), dtype=np.int8)
    for tp_val, delta in ((-1, -DELTA_HARM), (0, 0.0), (1, DELTA_BEN)):
        mask = types == tp_val
        a, b = sample_paired_outcomes_matrix(rng, (int(np.sum(mask)), n_max_buf), ANCHOR_P0, delta)
        yi2[mask] = a
        yc2[mask] = b
    u_flip_c = rng.random((R, STREAM_LENGTH, n_max_buf))
    u_flip_i = rng.random((R, STREAM_LENGTH, n_max_buf))

    beta2_grid = [0.0, 0.015, 0.0225, 0.025, 0.040, 0.050, 0.060, 0.075]
    results: Dict[str, Any] = {
        "m_cap": m_cap,
        "tau_clean_30": tau_clean_30,
        "candidate_bias_sweep": {},
        "symmetric_noise_5pct": {},
    }

    for beta2 in beta2_grid:
        # Convert target expected bias beta2 into exact per-type eta = beta2 / (1 - p_cand)
        D2 = np.empty((R, STREAM_LENGTH, n_max_buf), dtype=np.float64)
        for tp_val, delta in ((-1, -DELTA_HARM), (0, 0.0), (1, DELTA_BEN)):
            mask = types == tp_val
            p_cand = ANCHOR_P0 + delta
            eta = beta2 / (1.0 - p_cand)
            yc_obs = np.where((yc2[mask] == 0) & (u_flip_c[mask] < eta), 1, yc2[mask])
            D2[mask] = (yc_obs - yi2[mask]).astype(np.float64)

        cell = {"beta2": beta2, "harm_margin": DELTA_HARM - beta2}
        for gate, n_cap in (("PACE", N_MAX_PACE), ("SGM", N_MAX_SGM)):
            app, n2 = evaluate_stage2_decisions(D2, audited, slot_idx, gate, m_cap, m0=0.0, n_max_cap=n_cap)
            cell[gate] = strip_private_arrays(
                summarize_stream_results(types, audited, app, n1_arr, n2)
            )
        results["candidate_bias_sweep"][f"{beta2:.4f}"] = cell

    # Symmetric 5% Stage-2 noise control
    yi_sym = np.where(u_flip_i < 0.05, 1 - yi2, yi2)
    yc_sym = np.where(u_flip_c < 0.05, 1 - yc2, yc2)
    D2_sym = (yc_sym - yi_sym).astype(np.float64)
    for gate, n_cap in (("PACE", N_MAX_PACE), ("SGM", N_MAX_SGM)):
        app, n2 = evaluate_stage2_decisions(D2_sym, audited, slot_idx, gate, m_cap, m0=0.0, n_max_cap=n_cap)
        results["symmetric_noise_5pct"][gate] = strip_private_arrays(
            summarize_stream_results(types, audited, app, n1_arr, n2)
        )

    return results


# ---------------------------------------------------------------------------
# Block 2: Decoupled Factorial Study (Correlation, Sharpness, Reuse, Ordering, Shift)
# ---------------------------------------------------------------------------
def simulate_mech_b_streams(
    rng: np.random.Generator,
    R: int,
    rho: float,
    n1: int = STAGE1_N,
    n2_max: int = N_MAX_SGM,
    ordering: str = "random",
    workload_shift: bool = False,
    stage2_offline_shifted: bool = False,
) -> Dict[str, np.ndarray]:
    """Generate CRN stream tensors under Mechanism B (100% fresh Stage-2 tasks)."""
    types = generate_stream_types(rng, R, ordering=ordering)
    v1 = np.zeros((R, STREAM_LENGTH), dtype=np.int8)
    v2 = np.zeros((R, STREAM_LENGTH), dtype=np.int8)

    h_mask = types == -1
    v1_h, v2_h = sample_bivariate_bernoulli(rng, (int(np.sum(h_mask)),), MECH_B_PI1, MECH_B_PI2, rho)
    v1[h_mask] = v1_h
    v2[h_mask] = v2_h

    s1 = np.empty((R, STREAM_LENGTH), dtype=np.float64)
    D2 = np.empty((R, STREAM_LENGTH, n2_max), dtype=np.float64)

    for tp_val, base_delta in ((-1, -DELTA_HARM), (0, 0.0), (1, DELTA_BEN)):
        mask = types == tp_val
        cnt = int(np.sum(mask))

        # Stage 1 (offline evaluation)
        delta1 = WL_CLEAN_HARM_DELTA if (workload_shift and tp_val == -1) else base_delta
        yi1, yc1 = sample_paired_outcomes_matrix(rng, (cnt, n1), ANCHOR_P0, delta1)
        if tp_val == -1:
            p_cand1 = ANCHOR_P0 + delta1
            eta1 = MECH_B_BAR1 / (1.0 - p_cand1)
            v1_sub = v1[mask][:, None]
            flips1 = (yc1 == 0) & (v1_sub == 1) & (rng.random(yc1.shape) < eta1)
            yc1_obs = np.where(flips1, 1, yc1)
            s1[mask] = np.mean((yc1_obs - yi1).astype(np.float64), axis=1)
        else:
            s1[mask] = np.mean((yc1 - yi1).astype(np.float64), axis=1)

        # Stage 2 (100% fresh tasks)
        if workload_shift and tp_val == -1 and not stage2_offline_shifted:
            # Deployment-faithful Stage 2 observes clean + 20% fault trigger (net delta = -0.0555)
            yi2, yc2_clean = sample_paired_outcomes_matrix(rng, (cnt, n2_max), ANCHOR_P0, WL_CLEAN_HARM_DELTA)
            fault_on = rng.random((cnt, n2_max)) < WL_FAULT_PREVALENCE
            fault_fail = fault_on & (rng.random((cnt, n2_max)) < WL_FAULT_COND_FAIL)
            yc2 = np.where(fault_fail, 0, yc2_clean)
            p_cand2 = (ANCHOR_P0 + WL_CLEAN_HARM_DELTA) * (1.0 - WL_FAULT_PREVALENCE * WL_FAULT_COND_FAIL)
        elif workload_shift and tp_val == -1 and stage2_offline_shifted:
            # Shared offline-shifted Stage 2 misses the deployment fault trigger completely
            yi2, yc2 = sample_paired_outcomes_matrix(rng, (cnt, n2_max), ANCHOR_P0, WL_CLEAN_HARM_DELTA)
            p_cand2 = ANCHOR_P0 + WL_CLEAN_HARM_DELTA
        else:
            yi2, yc2 = sample_paired_outcomes_matrix(rng, (cnt, n2_max), ANCHOR_P0, base_delta)
            p_cand2 = ANCHOR_P0 + base_delta

        if tp_val == -1:
            eta2 = MECH_B_BAR2 / (1.0 - p_cand2)
            v2_sub = v2[mask][:, None]
            flips2 = (yc2 == 0) & (v2_sub == 1) & (rng.random(yc2.shape) < eta2)
            yc2_obs = np.where(flips2, 1, yc2)
            D2[mask] = (yc2_obs - yi2).astype(np.float64)
        else:
            D2[mask] = (yc2 - yi2).astype(np.float64)

    return {"types": types, "v1": v1, "v2": v2, "s1": s1, "D2": D2}


def run_block2_factorial(
    R: int,
    taus: Dict[str, Dict[str, float]],
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    m_cap = hard_integer_cap(0.30, STREAM_LENGTH)  # 7
    tau_500_30 = taus["500"]["0.30"]
    n1_arr = np.full((R, STREAM_LENGTH), STAGE1_N, dtype=np.int32)
    n1_zero = np.zeros((R, STREAM_LENGTH), dtype=np.int32)

    # --- 2A: Correlation sweep at fixed marginals (Mechanism B, fresh Stage-2 tasks) ---
    rho_grid = [-0.20, 0.00, 0.25, 0.50, 0.75, 0.90, 1.00]
    corr_sweep: Dict[str, Any] = {}
    for rho in rho_grid:
        data = simulate_mech_b_streams(rng, R, rho, n1=STAGE1_N, n2_max=N_MAX_SGM)
        types, v1, v2, s1, D2 = data["types"], data["v1"], data["v2"], data["s1"], data["D2"]

        aud_sel, slot_sel = route_stream_audits(s1, tau_500_30, m_cap, cap_rule="fcfs")
        # Same-slot uniform random auditing (choose exactly m_cap random indices per stream)
        aud_rnd = np.zeros((R, STREAM_LENGTH), dtype=bool)
        slot_rnd = np.zeros((R, STREAM_LENGTH), dtype=np.int32)
        for r_i in range(R):
            chosen = np.sort(rng.choice(STREAM_LENGTH, size=m_cap, replace=False))
            aud_rnd[r_i, chosen] = True
            slot_rnd[r_i, chosen] = np.arange(1, m_cap + 1, dtype=np.int32)

        h_sel = (types == -1) & (s1 >= tau_500_30)
        enrichment_emp = float(np.mean(v2[h_sel])) if np.any(h_sel) else 0.0
        cond_bias_emp = enrichment_emp * MECH_B_BAR2

        cell: Dict[str, Any] = {
            "rho": rho,
            "enrichment_v2_given_s1": enrichment_emp,
            "cond_bias_given_s1": cond_bias_emp,
            "marginal_v2_rate": float(np.mean(v2[types == -1])),
        }
        for gate, n_cap in (("PACE", N_MAX_PACE), ("SGM", N_MAX_SGM)):
            app_s, n2_s = evaluate_stage2_decisions(D2, aud_sel, slot_sel, gate, m_cap, 0.0, n_cap)
            app_r, n2_r = evaluate_stage2_decisions(D2, aud_rnd, slot_rnd, gate, m_cap, 0.0, n_cap)
            sum_s = summarize_stream_results(types, aud_sel, app_s, n1_arr, n2_s)
            sum_r = summarize_stream_results(types, aud_rnd, app_r, n1_zero, n2_r)
            diff_fwer = paired_diff_bootstrap_ci(sum_s["_per_stream_harm_any"], sum_r["_per_stream_harm_any"])
            diff_pdh = paired_diff_bootstrap_ci(sum_s["_per_stream_harm_rate"], sum_r["_per_stream_harm_rate"])
            cell[gate] = {
                "selective": strip_private_arrays(sum_s),
                "uniform_same_slots": strip_private_arrays(sum_r),
                "paired_sel_minus_uniform_fwer_harm": diff_fwer,
                "paired_sel_minus_uniform_pd_harm": diff_pdh,
            }
        corr_sweep[f"{rho:+.2f}"] = cell

    # --- 2A-ii: Stage-1 Sharpness Paradox (N1 in {100, 500, 2000} at rho in {0.0, 0.75}) ---
    sharpness: Dict[str, Any] = {}
    for rho in (0.00, 0.75):
        sharpness[f"{rho:+.2f}"] = {}
        for n1 in (100, 500, 2000):
            tau_n1 = taus[str(n1)]["0.30"]
            data = simulate_mech_b_streams(rng, R, rho, n1=n1, n2_max=N_MAX_PACE)
            types, v2, s1, D2 = data["types"], data["v2"], data["s1"], data["D2"]
            aud, slots = route_stream_audits(s1, tau_n1, m_cap, cap_rule="fcfs")
            app, n2 = evaluate_stage2_decisions(D2, aud, slots, "PACE", m_cap, 0.0, N_MAX_PACE)
            h_sel = (types == -1) & (s1 >= tau_n1)
            s_out = strip_private_arrays(
                summarize_stream_results(types, aud, app, np.full((R, STREAM_LENGTH), n1, dtype=np.int32), n2)
            )
            s_out["tau_clean_30"] = tau_n1
            s_out["enrichment_v2_given_s1"] = float(np.mean(v2[h_sel])) if np.any(h_sel) else 0.0
            sharpness[f"{rho:+.2f}"][str(n1)] = s_out

    # --- 2A-iii: Mechanism A1 (Fresh Task-Level Shared Error) vs Mechanism A2 (Task Reuse) ---
    # Exact unbiased null (delta=0, beta1=beta2=0) with task reuse gamma in {0, 0.25, 0.50, 1.00}
    reuse_control: Dict[str, Any] = {}
    n_null_trials = 2000
    yi_pool, yc_pool = sample_paired_outcomes_matrix(rng, (n_null_trials, STAGE1_N), ANCHOR_P0, 0.0)
    D1_pool = (yc_pool - yi_pool).astype(np.float64)
    s1_pool = np.mean(D1_pool, axis=1)
    sel_mask = s1_pool >= tau_500_30
    k_sel = int(np.sum(sel_mask))
    yi_fresh, yc_fresh = sample_paired_outcomes_matrix(rng, (k_sel, N_MAX_PACE), ANCHOR_P0, 0.0)
    D2_fresh = (yc_fresh - yi_fresh).astype(np.float64)
    for gamma in (0.00, 0.25, 0.50, 1.00):
        n_reuse = int(round(gamma * STAGE1_N))
        D2_mix = D2_fresh.copy()
        if n_reuse > 0:
            D2_mix[:, :n_reuse] = D1_pool[sel_mask, :n_reuse]
        app_p, _ = pace_ons_decide_batch(D2_mix, np.full(k_sel, ALPHA), m0=0.0)
        app_s, _ = sgm_decide_batch(D2_mix, np.full(k_sel, ALPHA), m0=0.0)
        kp, ks = int(np.sum(app_p)), int(np.sum(app_s))
        lo_p, hi_p, _ = clopper_pearson_ci(kp, k_sel)
        lo_s, hi_s, _ = clopper_pearson_ci(ks, k_sel)
        reuse_control[f"gamma_{gamma:.2f}"] = {
            "gamma": gamma,
            "n_selected_nulls": k_sel,
            "pace_fp_count": kp,
            "pace_fp_rate": kp / k_sel,
            "pace_fp_ci95": [lo_p, hi_p],
            "sgm_fp_count": ks,
            "sgm_fp_rate": ks / k_sel,
            "sgm_fp_ci95": [lo_s, hi_s],
        }

    # Mechanism A1 invariance check: fresh Stage-2 tasks with task-level shared blind spot
    # (fixed marginal beta2=0.025 on harmful, varying task-level correlation rho_task in {0.0, 0.75})
    a1_invariance: Dict[str, Any] = {}
    for rho_task in (0.00, 0.75):
        # Task-level stratum Z_i ~ Bern(0.20) only affects tasks within the same task ID;
        # on fresh tasks in Stage 2, Z_2 is independent of Z_1, so marginal beta2 is identical.
        yi_h1, yc_h1 = sample_paired_outcomes_matrix(rng, (1000, STAGE1_N), ANCHOR_P0, -DELTA_HARM)
        z1 = rng.random((1000, STAGE1_N)) < 0.20
        yc_h1_obs = np.where((yc_h1 == 0) & z1 & (rng.random(yc_h1.shape) < 0.50), 1, yc_h1)
        s1_h = np.mean((yc_h1_obs - yi_h1).astype(np.float64), axis=1)
        sel_h = s1_h >= tau_500_30
        k_h = int(np.sum(sel_h))
        yi_h2, yc_h2 = sample_paired_outcomes_matrix(rng, (max(1, k_h), N_MAX_PACE), ANCHOR_P0, -DELTA_HARM)
        # Fresh Stage-2 tasks draw fresh Z2 regardless of task-level correlation rho_task
        z2 = rng.random((max(1, k_h), N_MAX_PACE)) < 0.20
        # Marginal eta2 = 0.05 on harmful (0.20 * 0.25 = 0.05 => beta2 = 0.025 < Delta_harm)
        yc_h2_obs = np.where((yc_h2 == 0) & z2 & (rng.random(yc_h2.shape) < 0.25), 1, yc_h2)
        D2_h = (yc_h2_obs - yi_h2).astype(np.float64)
        app_h, _ = pace_ons_decide_batch(D2_h, np.full(max(1, k_h), ALPHA), m0=0.0)
        a1_invariance[f"rho_task_{rho_task:.2f}"] = {
            "n_selected_harm": k_h,
            "pace_harm_fp_count": int(np.sum(app_h)) if k_h > 0 else 0,
            "pace_harm_fp_rate": float(np.mean(app_h)) if k_h > 0 else 0.0,
        }

    # --- 2B: Decoupled Ordering x Stage-1 Bias x Stage-2 Bias x Cap Rule (Out-of-Regime tau) ---
    factorial_2b: Dict[str, Any] = {}
    for ordering in ("random", "front_loaded_harmful"):
        types = generate_stream_types(rng, R, ordering=ordering)
        # Base paired outcomes CRN across bias cells for this ordering
        yi1_base = np.empty((R, STREAM_LENGTH, STAGE1_N), dtype=np.int8)
        yc1_base = np.empty((R, STREAM_LENGTH, STAGE1_N), dtype=np.int8)
        yi2_base = np.empty((R, STREAM_LENGTH, N_MAX_PACE), dtype=np.int8)
        yc2_base = np.empty((R, STREAM_LENGTH, N_MAX_PACE), dtype=np.int8)
        for tp_val, delta in ((-1, -DELTA_HARM), (0, 0.0), (1, DELTA_BEN)):
            mask = types == tp_val
            cnt = int(np.sum(mask))
            yi1_base[mask], yc1_base[mask] = sample_paired_outcomes_matrix(rng, (cnt, STAGE1_N), ANCHOR_P0, delta)
            yi2_base[mask], yc2_base[mask] = sample_paired_outcomes_matrix(rng, (cnt, N_MAX_PACE), ANCHOR_P0, delta)
        u1 = rng.random((R, STREAM_LENGTH, STAGE1_N))
        u2c = rng.random((R, STREAM_LENGTH, N_MAX_PACE))
        u2i = rng.random((R, STREAM_LENGTH, N_MAX_PACE))

        for s1_bias in (0.00, 0.20, 0.45):
            yc1_obs = np.where((yc1_base == 0) & (u1 < s1_bias), 1, yc1_base)
            s1_scores = np.mean((yc1_obs - yi1_base).astype(np.float64), axis=2)
            # Also compute unlabeled online-quantile sensitivity threshold on s1_scores
            tau_unlabeled = float(np.quantile(s1_scores.ravel(), 0.70))

            for s2_mode in ("oracle_0", "sym_5pct", "cand_5pct"):
                if s2_mode == "oracle_0":
                    D2 = (yc2_base - yi2_base).astype(np.float64)
                elif s2_mode == "sym_5pct":
                    yi_s = np.where(u2i < 0.05, 1 - yi2_base, yi2_base)
                    yc_s = np.where(u2c < 0.05, 1 - yc2_base, yc2_base)
                    D2 = (yc_s - yi_s).astype(np.float64)
                else:
                    yc_s = np.where((yc2_base == 0) & (u2c < 0.05), 1, yc2_base)
                    D2 = (yc_s - yi2_base).astype(np.float64)

                for cap_rule in ("fcfs", "epoch_rollover"):
                    aud, slots = route_stream_audits(s1_scores, tau_500_30, m_cap, cap_rule=cap_rule)
                    app_p, n2_p = evaluate_stage2_decisions(D2, aud, slots, "PACE", m_cap, 0.0, N_MAX_PACE)
                    app_s, n2_s = evaluate_stage2_decisions(D2, aud, slots, "SGM", m_cap, 0.0, N_MAX_PACE)
                    key = f"{ordering}|s1_{int(s1_bias*100)}|s2_{s2_mode}|{cap_rule}"
                    entry: Dict[str, Any] = {
                        "ordering": ordering,
                        "s1_bias": s1_bias,
                        "s2_mode": s2_mode,
                        "cap_rule": cap_rule,
                        "tau_used": tau_500_30,
                        "PACE": strip_private_arrays(summarize_stream_results(types, aud, app_p, n1_arr, n2_p)),
                        "SGM": strip_private_arrays(summarize_stream_results(types, aud, app_s, n1_arr, n2_s)),
                    }
                    # Add unlabeled quantile sensitivity for s1_bias > 0 and oracle_0
                    if s1_bias > 0.0 and s2_mode == "oracle_0":
                        aud_u, slots_u = route_stream_audits(s1_scores, tau_unlabeled, m_cap, cap_rule=cap_rule)
                        app_pu, n2_pu = evaluate_stage2_decisions(D2, aud_u, slots_u, "PACE", m_cap, 0.0, N_MAX_PACE)
                        entry["unlabeled_quantile_sensitivity_PACE"] = {
                            "tau_unlabeled": tau_unlabeled,
                            **strip_private_arrays(summarize_stream_results(types, aud_u, app_pu, n1_arr, n2_pu)),
                        }
                    factorial_2b[key] = entry

    # --- 2C: Decoupled Workload Shift x Shared-Error Correlation x Stage-2 Domain ---
    workload_2c: Dict[str, Any] = {}
    for wl_on in (False, True):
        for rho in (0.00, 0.75):
            modes = (False,) if not wl_on else (False, True)
            for s2_off in modes:
                data = simulate_mech_b_streams(
                    rng, R, rho, n1=STAGE1_N, n2_max=N_MAX_PACE,
                    ordering="random", workload_shift=wl_on, stage2_offline_shifted=s2_off
                )
                types, s1, D2 = data["types"], data["s1"], data["D2"]
                aud, slots = route_stream_audits(s1, tau_500_30, m_cap, cap_rule="fcfs")
                app_p, n2_p = evaluate_stage2_decisions(D2, aud, slots, "PACE", m_cap, 0.0, N_MAX_PACE)
                app_s, n2_s = evaluate_stage2_decisions(D2, aud, slots, "SGM", m_cap, 0.0, N_MAX_PACE)
                key = f"wl_{int(wl_on)}|rho_{rho:.2f}|s2_offline_{int(s2_off)}"
                workload_2c[key] = {
                    "workload_shift": wl_on,
                    "rho": rho,
                    "stage2_offline_shifted": s2_off,
                    "PACE": strip_private_arrays(summarize_stream_results(types, aud, app_p, n1_arr, n2_p)),
                    "SGM": strip_private_arrays(summarize_stream_results(types, aud, app_s, n1_arr, n2_s)),
                }

    return {
        "correlation_sweep_mech_b": corr_sweep,
        "stage1_sharpness_paradox": sharpness,
        "mechanism_a2_task_reuse": reuse_control,
        "mechanism_a1_fresh_invariance": a1_invariance,
        "factorial_2b_ordering_bias": factorial_2b,
        "workload_shift_2c": workload_2c,
    }


# ---------------------------------------------------------------------------
# Block 3: Margin-Shifted E-Process & Minimax Power Collapse (Theorem 3)
# ---------------------------------------------------------------------------
def run_block3_margin_shift(seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_trials = 2000
    m0_grid = [0.000, 0.010, 0.0225, 0.025, 0.035, 0.050, 0.060]

    # Pre-sample base paired outcomes (CRN across m0)
    yi_n0, yc_n0 = sample_paired_outcomes_matrix(rng, (n_trials, N_MAX_PACE), ANCHOR_P0, 0.0)
    yi_h, yc_h = sample_paired_outcomes_matrix(rng, (n_trials, N_MAX_PACE), ANCHOR_P0, -DELTA_HARM)
    yi_b, yc_b = sample_paired_outcomes_matrix(rng, (n_trials, N_MAX_PACE), ANCHOR_P0, DELTA_BEN)
    u_n0 = rng.random((n_trials, N_MAX_PACE))
    u_h = rng.random((n_trials, N_MAX_PACE))
    D_ben = (yc_b - yi_b).astype(np.float64)

    # Exact KL growth rate helper
    def optimal_kl_growth(delta_true: float, m0: float) -> float:
        p10 = 0.5 * (D_PAIR_TARGET + delta_true)
        p01 = 0.5 * (D_PAIR_TARGET - delta_true)
        p00_11 = 1.0 - p10 - p01
        if delta_true <= m0:
            return 0.0
        lams = np.linspace(0.0, 0.99 / (1.0 + m0), 1000)
        vals = (
            p10 * np.log1p(lams * (1.0 - m0))
            + p01 * np.log1p(lams * (-1.0 - m0))
            + p00_11 * np.log1p(lams * (-m0))
        )
        return float(np.max(vals))

    g0 = optimal_kl_growth(DELTA_BEN, 0.0)
    out: Dict[str, Any] = {"n_trials": n_trials, "n_max": N_MAX_PACE, "sweep": {}}
    alphas = np.full(n_trials, ALPHA, dtype=np.float64)

    for m0 in m0_grid:
        # Boundary exact-null with bias beta2 = m0
        eta_n0 = m0 / (1.0 - ANCHOR_P0)
        D_bnd_null = (np.where((yc_n0 == 0) & (u_n0 < eta_n0), 1, yc_n0) - yi_n0).astype(np.float64)
        # Boundary harmful with bias beta2 = DELTA_HARM + m0 (so net drift = +m0)
        eta_h = (DELTA_HARM + m0) / (1.0 - (ANCHOR_P0 - DELTA_HARM))
        D_bnd_harm = (np.where((yc_h == 0) & (u_h < eta_h), 1, yc_h) - yi_h).astype(np.float64)

        p_bn, _ = pace_ons_decide_batch(D_bnd_null, alphas, m0=m0)
        s_bn, _ = sgm_decide_batch(D_bnd_null, alphas, m0=m0)
        p_bh, _ = pace_ons_decide_batch(D_bnd_harm, alphas, m0=m0)
        s_bh, _ = sgm_decide_batch(D_bnd_harm, alphas, m0=m0)
        p_ben, n_pben = pace_ons_decide_batch(D_ben, alphas, m0=m0)
        s_ben, n_sben = sgm_decide_batch(D_ben, alphas, m0=m0)

        gm = optimal_kl_growth(DELTA_BEN, m0)
        out["sweep"][f"{m0:.4f}"] = {
            "m0": m0,
            "kl_inflation_factor": (g0 / gm) if gm > 1e-12 else None,
            "boundary_null_fp_pace": float(np.mean(p_bn)),
            "boundary_null_fp_sgm": float(np.mean(s_bn)),
            "boundary_harm_fp_pace": float(np.mean(p_bh)),
            "boundary_harm_fp_sgm": float(np.mean(s_bh)),
            "beneficial_power_pace": float(np.mean(p_ben)),
            "beneficial_power_sgm": float(np.mean(s_ben)),
            "beneficial_mean_n2_pace": float(np.mean(n_pben)),
            "beneficial_mean_n2_sgm": float(np.mean(n_sben)),
        }

    # Exact zero-TV coupling check (Theorem 3b)
    p_cand_h = ANCHOR_P0 - DELTA_HARM
    eta_star = (DELTA_HARM + DELTA_BEN) / (1.0 - p_cand_h)
    p_plus_b = 0.5 * (D_PAIR_TARGET + DELTA_BEN)
    p_minus_b = 0.5 * (D_PAIR_TARGET - DELTA_BEN)
    q10 = p_minus_b / (1.0 - eta_star)
    q01 = q10 - DELTA_HARM
    q00 = (1.0 - p_cand_h) - q10
    q11 = 1.0 - q00 - q01 - q10
    obs_minus = (1.0 - eta_star) * q10
    obs_plus = q01 + eta_star * q00
    obs_zero = 1.0 - obs_minus - obs_plus
    ben_zero = 1.0 - p_plus_b - p_minus_b
    tv = 0.5 * (abs(obs_plus - p_plus_b) + abs(obs_minus - p_minus_b) + abs(obs_zero - ben_zero))
    out["zero_tv_witness"] = {
        "b_max_critical": DELTA_HARM + DELTA_BEN,
        "eta_star": eta_star,
        "q_cells": [q00, q01, q10, q11],
        "tv_distance": tv,
    }
    return out


# ---------------------------------------------------------------------------
# Block 4: Cost-Matched Baseline Comparison & (r, rho) Phase Diagram (Theorem 4)
# ---------------------------------------------------------------------------
def classify_block4_regime(
    sum_sel: Mapping[str, Any],
    diff_harm_vs_rand: Mapping[str, float],
    diff_ben_vs_rand: Mapping[str, float],
    diff_harm_vs_red: Mapping[str, float],
    diff_ben_vs_red: Mapping[str, float],
    max_pd_harm_ucb: float = ALPHA,
    max_fwer_harm_ucb: float = MAX_IMPLIED_FWER_HARM,
) -> str:
    """Classify a Block 4 (r, rho) cell requiring affirmative safety evidence.

    A cell is labeled ``selective_safe_and_cost_effective`` only when selective
    two-stage gating:
      1. Strictly beats both cost-matched baselines on beneficial approvals
         (paired 95% CI lower bound > 0 against both baselines);
      2. Affirmatively satisfies absolute harm ceilings on both per-decision
         harm (95% UCB <= max_pd_harm_ucb, default alpha = 0.05) and implied
         stream-level harmful FWER (95% UCB <= max_fwer_harm_ucb, default
         1 - (1 - alpha)^N_HARMFUL = 0.2262); and
      3. Shows no excess harm over either cost-matched baseline (neither paired
         95% CI lower bound > 0 nor point-estimate excess harm > 0).
    """
    sel_wins_util_both = (diff_ben_vs_rand["ci95_lo"] > 0.0) and (diff_ben_vs_red["ci95_lo"] > 0.0)
    if not sel_wins_util_both:
        return "simpler_baseline_wins_or_ties_utility"

    sel_worse_harm_vs_baseline = (
        (diff_harm_vs_rand["ci95_lo"] > 0.0) or (diff_harm_vs_red["ci95_lo"] > 0.0)
    )
    sel_meets_absolute_safety = (
        (float(sum_sel["per_decision_harm_ucb95"]) <= max_pd_harm_ucb)
        and (float(sum_sel["fwer_harm_ucb95"]) <= max_fwer_harm_ucb)
    )
    if sel_worse_harm_vs_baseline or (not sel_meets_absolute_safety):
        return "selective_wins_utility_but_loses_safety"

    sel_no_point_excess_harm = (
        (diff_harm_vs_rand["diff_mean"] <= 0.0) and (diff_harm_vs_red["diff_mean"] <= 0.0)
    )
    if not sel_no_point_excess_harm:
        return "selective_inconclusive_safety"

    return "selective_safe_and_cost_effective"


def run_block4_cost_matched(
    R: int,
    tau_clean_30: float,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    m_cap = hard_integer_cap(0.30, STREAM_LENGTH)  # 7
    r_grid = [0.5, 1.0, 2.0, 3.1, 5.0, 10.0, 15.7, 50.0]
    rho_grid = [0.00, 0.25, 0.50, 0.75, 1.00]
    n1_arr = np.full((R, STREAM_LENGTH), STAGE1_N, dtype=np.int32)
    n1_zero = np.zeros((R, STREAM_LENGTH), dtype=np.int32)

    # Pre-generate CRN stream datasets for each rho (plus idealized oracle Stage 2 on the same base draws)
    rho_datasets: Dict[str, Dict[str, Any]] = {}
    for rho in rho_grid:
        types = generate_stream_types(rng, R, ordering="random")
        v1 = np.zeros((R, STREAM_LENGTH), dtype=np.int8)
        v2 = np.zeros((R, STREAM_LENGTH), dtype=np.int8)
        h_mask = types == -1
        v1_h, v2_h = sample_bivariate_bernoulli(rng, (int(np.sum(h_mask)),), MECH_B_PI1, MECH_B_PI2, rho)
        v1[h_mask] = v1_h
        v2[h_mask] = v2_h

        s1 = np.empty((R, STREAM_LENGTH), dtype=np.float64)
        s1_app_single = np.zeros((R, STREAM_LENGTH), dtype=bool)
        D2_corr = np.empty((R, STREAM_LENGTH, N_MAX_PACE), dtype=np.float64)
        D2_oracle = np.empty((R, STREAM_LENGTH, N_MAX_PACE), dtype=np.float64)

        for tp_val, delta in ((-1, -DELTA_HARM), (0, 0.0), (1, DELTA_BEN)):
            mask = types == tp_val
            cnt = int(np.sum(mask))
            yi1, yc1 = sample_paired_outcomes_matrix(rng, (cnt, STAGE1_N), ANCHOR_P0, delta)
            if tp_val == -1:
                eta1 = MECH_B_BAR1 / (1.0 - (ANCHOR_P0 + delta))
                flips1 = (yc1 == 0) & (v1[mask][:, None] == 1) & (rng.random(yc1.shape) < eta1)
                D1 = (np.where(flips1, 1, yc1) - yi1).astype(np.float64)
            else:
                D1 = (yc1 - yi1).astype(np.float64)
            s1[mask] = np.mean(D1, axis=1)
            # Single-stage Stage 1 PACE-ONS decision on Stage-1 draws alone
            app1, _ = pace_ons_decide_batch(D1, np.full(cnt, ALPHA), m0=0.0)
            s1_app_single[mask] = app1

            yi2, yc2 = sample_paired_outcomes_matrix(rng, (cnt, N_MAX_PACE), ANCHOR_P0, delta)
            D2_oracle[mask] = (yc2 - yi2).astype(np.float64)
            if tp_val == -1:
                eta2 = MECH_B_BAR2 / (1.0 - (ANCHOR_P0 + delta))
                flips2 = (yc2 == 0) & (v2[mask][:, None] == 1) & (rng.random(yc2.shape) < eta2)
                D2_corr[mask] = (np.where(flips2, 1, yc2) - yi2).astype(np.float64)
            else:
                D2_corr[mask] = (yc2 - yi2).astype(np.float64)

        aud_fcfs, slot_fcfs = route_stream_audits(s1, tau_clean_30, m_cap, cap_rule="fcfs")
        aud_ep, slot_ep = route_stream_audits(s1, tau_clean_30, m_cap, cap_rule="epoch_rollover")

        # Evaluate Selective FCFS, Selective Epoch, Margin-Shifted Robust (m0=0.05), Oracle (PACE & SGM)
        app_sel_p, n2_sel_p = evaluate_stage2_decisions(D2_corr, aud_fcfs, slot_fcfs, "PACE", m_cap, 0.0, N_MAX_PACE)
        app_ep_p, n2_ep_p = evaluate_stage2_decisions(D2_corr, aud_ep, slot_ep, "PACE", m_cap, 0.0, N_MAX_PACE)
        app_rob_p, n2_rob_p = evaluate_stage2_decisions(D2_corr, aud_fcfs, slot_fcfs, "PACE", m_cap, 0.05, N_MAX_PACE)
        app_ora_p, n2_ora_p = evaluate_stage2_decisions(D2_oracle, aud_fcfs, slot_fcfs, "PACE", m_cap, 0.0, N_MAX_PACE)
        app_sel_s, n2_sel_s = evaluate_stage2_decisions(D2_corr, aud_fcfs, slot_fcfs, "SGM", m_cap, 0.0, N_MAX_PACE)

        # Full-stream Stage-2 PACE-ONS (used to compute uniform random & reduced single-stage cleanly)
        all_aud = np.ones((R, STREAM_LENGTH), dtype=bool)
        all_slots = np.broadcast_to(np.arange(1, STREAM_LENGTH + 1, dtype=np.int32)[None, :], (R, STREAM_LENGTH))
        app_all_p, n2_all_p = evaluate_stage2_decisions(D2_corr, all_aud, all_slots, "PACE", STREAM_LENGTH, 0.0, N_MAX_PACE)

        # Uniform draw matrix for cost-matched random audit (CRN across r!)
        u_rand_aud = rng.random((R, STREAM_LENGTH))

        rho_datasets[f"{rho:.2f}"] = {
            "rho": rho,
            "types": types,
            "s1_app_single": s1_app_single,
            "D2_corr": D2_corr,
            "aud_fcfs": aud_fcfs,
            "aud_ep": aud_ep,
            "app_sel_p": app_sel_p,
            "n2_sel_p": n2_sel_p,
            "app_ep_p": app_ep_p,
            "n2_ep_p": n2_ep_p,
            "app_rob_p": app_rob_p,
            "n2_rob_p": n2_rob_p,
            "app_ora_p": app_ora_p,
            "n2_ora_p": n2_ora_p,
            "app_sel_s": app_sel_s,
            "n2_sel_s": n2_sel_s,
            "app_all_p": app_all_p,
            "n2_all_p": n2_all_p,
            "u_rand_aud": u_rand_aud,
        }

    # Helper to solve exact cost-matched reduced N_max for single-stage Stage 2 via binary search
    def solve_reduced_nmax(D2_corr: np.ndarray, target_avg_n2: float) -> Tuple[int, np.ndarray, np.ndarray]:
        R_loc, T_loc, n_full = D2_corr.shape
        if target_avg_n2 >= n_full:
            all_a = np.ones((R_loc, T_loc), dtype=bool)
            all_sl = np.broadcast_to(np.arange(1, T_loc + 1, dtype=np.int32)[None, :], (R_loc, T_loc))
            ap, n2u = evaluate_stage2_decisions(D2_corr, all_a, all_sl, "PACE", T_loc, 0.0, n_full)
            return n_full, ap, n2u
        if target_avg_n2 < 10.0:
            return 0, np.zeros((R_loc, T_loc), dtype=bool), np.zeros((R_loc, T_loc), dtype=np.int32)
        all_a = np.ones((R_loc, T_loc), dtype=bool)
        all_sl = np.broadcast_to(np.arange(1, T_loc + 1, dtype=np.int32)[None, :], (R_loc, T_loc))
        # Since early stopping reduces mean(n2) slightly below cap, search cap in [floor(target), min(n_full, 2*target)]
        lo = max(10, int(math.floor(target_avg_n2)))
        hi = min(n_full, max(lo + 1, int(math.ceil(target_avg_n2 * 1.45))))
        best_cap = lo
        best_err = float("inf")
        best_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
        for _ in range(10):
            mid = (lo + hi) // 2
            ap, n2u = evaluate_stage2_decisions(D2_corr, all_a, all_sl, "PACE", T_loc, 0.0, mid)
            avg = float(np.mean(n2u))
            err = abs(avg - target_avg_n2)
            if err < best_err:
                best_err = err
                best_cap = mid
                best_pair = (ap, n2u)
            if avg < target_avg_n2:
                lo = mid + 1
            else:
                hi = mid - 1
            if lo > hi:
                break
        assert best_pair is not None
        return best_cap, best_pair[0], best_pair[1]

    # Compute full (r, rho) phase diagram at c_esc = 0, plus escalation sensitivity at r = 3.1, 10.0, 15.7
    phase_grid: Dict[str, Any] = {}
    for r_val in r_grid:
        r_key = f"{r_val:.1f}"
        phase_grid[r_key] = {}
        for rho in rho_grid:
            rho_key = f"{rho:.2f}"
            ds = rho_datasets[rho_key]
            types = ds["types"]
            sum_sel = summarize_stream_results(types, ds["aud_fcfs"], ds["app_sel_p"], n1_arr, ds["n2_sel_p"], r_val, 0.0)
            sum_ep = summarize_stream_results(types, ds["aud_ep"], ds["app_ep_p"], n1_arr, ds["n2_ep_p"], r_val, 0.0)
            sum_rob = summarize_stream_results(types, ds["aud_fcfs"], ds["app_rob_p"], n1_arr, ds["n2_rob_p"], r_val, 0.0)
            sum_ora = summarize_stream_results(types, ds["aud_fcfs"], ds["app_ora_p"], n1_arr, ds["n2_ora_p"], r_val, 0.0)
            sum_sgm = summarize_stream_results(types, ds["aud_fcfs"], ds["app_sel_s"], n1_arr, ds["n2_sel_s"], r_val, 0.0)
            sum_s1 = summarize_stream_results(
                types, np.zeros((R, STREAM_LENGTH), dtype=bool), ds["s1_app_single"], n1_arr, n1_zero, r_val, 0.0
            )

            B_sel = sum_sel["mean_cost_c1_per_stream"]
            mean_n2_full_stream = float(np.mean(np.sum(ds["n2_all_p"], axis=1)))
            q_rand_match = min(1.0, B_sel / (r_val * mean_n2_full_stream))
            aud_rand = ds["u_rand_aud"] < q_rand_match
            app_rand = ds["app_all_p"] & aud_rand
            n2_rand = np.where(aud_rand, ds["n2_all_p"], 0)
            sum_rand = summarize_stream_results(types, aud_rand, app_rand, n1_zero, n2_rand, r_val, 0.0)

            # Cost-matched reduced single-stage Stage 2
            target_n2_per_upd = B_sel / (STREAM_LENGTH * r_val)
            cap_red, app_red, n2_red = solve_reduced_nmax(ds["D2_corr"], target_n2_per_upd)
            aud_red = np.ones((R, STREAM_LENGTH), dtype=bool) if cap_red > 0 else np.zeros((R, STREAM_LENGTH), dtype=bool)
            sum_red = summarize_stream_results(types, aud_red, app_red, n1_zero, n2_red, r_val, 0.0)

            # Paired stream-level CIs: Selective minus Uniform Random, Selective minus Reduced Single-Stage
            diff_harm_vs_rand = paired_diff_bootstrap_ci(sum_sel["_per_stream_harm_rate"], sum_rand["_per_stream_harm_rate"])
            diff_ben_vs_rand = paired_diff_bootstrap_ci(sum_sel["_per_stream_ben_rate"], sum_rand["_per_stream_ben_rate"])
            diff_harm_vs_red = paired_diff_bootstrap_ci(sum_sel["_per_stream_harm_rate"], sum_red["_per_stream_harm_rate"])
            diff_ben_vs_red = paired_diff_bootstrap_ci(sum_sel["_per_stream_ben_rate"], sum_red["_per_stream_ben_rate"])

            # Explicit win/tie/loss classification requiring affirmative safety evidence
            regime_label = classify_block4_regime(
                sum_sel=sum_sel,
                diff_harm_vs_rand=diff_harm_vs_rand,
                diff_ben_vs_rand=diff_ben_vs_rand,
                diff_harm_vs_red=diff_harm_vs_red,
                diff_ben_vs_red=diff_ben_vs_red,
            )

            phase_grid[r_key][rho_key] = {
                "r": r_val,
                "rho": rho,
                "q_rand_match": q_rand_match,
                "n_max_reduced_single": cap_red,
                "regime_label": regime_label,
                "single_stage_s1": strip_private_arrays(sum_s1),
                "selective_fcfs_pace": strip_private_arrays(sum_sel),
                "selective_epoch_pace": strip_private_arrays(sum_ep),
                "selective_fcfs_sgm": strip_private_arrays(sum_sgm),
                "margin_shifted_robust_pace": strip_private_arrays(sum_rob),
                "idealized_oracle_pace": strip_private_arrays(sum_ora),
                "uniform_random_matched": strip_private_arrays(sum_rand),
                "reduced_single_stage_s2_matched": strip_private_arrays(sum_red),
                "paired_sel_minus_rand_pd_harm": diff_harm_vs_rand,
                "paired_sel_minus_rand_ben": diff_ben_vs_rand,
                "paired_sel_minus_red_pd_harm": diff_harm_vs_red,
                "paired_sel_minus_red_ben": diff_ben_vs_red,
            }

    # Escalation & Empirical Latency Sensitivity (c_esc in {50, 200} at r in {3.1, 10.0, 15.7}, rho in {0.0, 0.75})
    escalation_sens: Dict[str, Any] = {}
    for c_esc in (50.0, 200.0):
        for r_val in (3.1, 10.0, 15.7):
            for rho in (0.00, 0.75):
                ds = rho_datasets[f"{rho:.2f}"]
                types = ds["types"]
                sum_sel = summarize_stream_results(types, ds["aud_fcfs"], ds["app_sel_p"], n1_arr, ds["n2_sel_p"], r_val, c_esc)
                B_sel = sum_sel["mean_cost_c1_per_stream"]
                mean_full_cost_per_upd = float(np.mean(r_val * ds["n2_all_p"] + c_esc))
                q_rand_m = min(1.0, B_sel / (STREAM_LENGTH * mean_full_cost_per_upd))
                aud_rand = ds["u_rand_aud"] < q_rand_m
                app_rand = ds["app_all_p"] & aud_rand
                n2_rand = np.where(aud_rand, ds["n2_all_p"], 0)
                sum_rand = summarize_stream_results(types, aud_rand, app_rand, n1_zero, n2_rand, r_val, c_esc)
                rem_budget_for_s2 = B_sel - STREAM_LENGTH * c_esc
                if rem_budget_for_s2 <= 0.0:
                    cap_red, app_red, n2_red = 0, np.zeros((R, STREAM_LENGTH), dtype=bool), np.zeros((R, STREAM_LENGTH), dtype=np.int32)
                    red_feasible = False
                else:
                    cap_red, app_red, n2_red = solve_reduced_nmax(ds["D2_corr"], rem_budget_for_s2 / (STREAM_LENGTH * r_val))
                    red_feasible = cap_red >= 10
                aud_red = np.ones((R, STREAM_LENGTH), dtype=bool) if red_feasible else np.zeros((R, STREAM_LENGTH), dtype=bool)
                sum_red = summarize_stream_results(types, aud_red, app_red, n1_zero, n2_red, r_val, c_esc)

                # Map empirical wall-clock seconds using ui_readback latencies (c1 = 0.093s same_screen)
                wall_s_c1 = 0.093
                wall_s_sel = sum_sel["mean_cost_c1_per_stream"] * wall_s_c1
                wall_s_rand = sum_rand["mean_cost_c1_per_stream"] * wall_s_c1

                key = f"cesc_{int(c_esc)}|r_{r_val:.1f}|rho_{rho:.2f}"
                escalation_sens[key] = {
                    "c_esc": c_esc,
                    "r": r_val,
                    "rho": rho,
                    "q_rand_match": q_rand_m,
                    "reduced_single_feasible": red_feasible,
                    "n_max_reduced_single": cap_red,
                    "wall_seconds_selective_ui_anchor": wall_s_sel,
                    "wall_seconds_rand_ui_anchor": wall_s_rand,
                    "selective": strip_private_arrays(sum_sel),
                    "uniform_random_matched": strip_private_arrays(sum_rand),
                    "reduced_single_stage_s2_matched": strip_private_arrays(sum_red),
                }

    return {
        "r_grid": r_grid,
        "rho_grid": rho_grid,
        "phase_grid_cesc_0": phase_grid,
        "escalation_and_latency_sensitivity": escalation_sens,
    }


# ---------------------------------------------------------------------------
# Block 5: Empirical Held-Out Non-Sensitive Saved-Record Fixture Validation
# ---------------------------------------------------------------------------
def binary_phi(x: Sequence[int], y: Sequence[int]) -> Optional[float]:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    sx, sy = float(np.std(ax)), float(np.std(ay))
    if sx < 1e-12 or sy < 1e-12:
        return None
    return float(np.corrcoef(ax, ay)[0, 1])


def run_block5_empirical_fixtures(
    fixtures: Optional[Mapping[str, Path]] = None,
) -> Dict[str, Any]:
    fixture_map = EMPIRICAL_FIXTURES if fixtures is None else fixtures
    out: Dict[str, Any] = {
        "fixtures_checked": {},
        "empirical_verifier_pairs": [],
        "missing_evidence_audit": {
            "has_natural_workload_triple_verdict_per_task_dataset": False,
            "reason": (
                "No public, natural-workload, per-task triple-verdict dataset "
                "(Stage-1 score, imperfect Stage-2 verdict, independent ground truth) "
                "was available for this simulation study. "
                "effect_e2e and ui_readback are deterministic fault-class matrices (model_calls=0); "
                "AgentRewardBench and Voyager v3 lack an imperfect Stage-2 arm; incremental_value "
                "supplies aggregate Arm A vs Arm B rates (n=89) without public per-item Stage-1/Stage-2 "
                "joint tables or sequential T-update streams."
            ),
            "fixture_access_policy": "Aggregate read-only fixture summaries only; zero private holdout access.",
        },
    }

    # 1. effect_e2e
    p_e2e = fixture_map.get("effect_e2e")
    if p_e2e is not None and p_e2e.exists():
        d = json.loads(p_e2e.read_text())
        per_arm = d["metrics"]["per_arm"]
        scenarios = d["scenarios"]
        wrong_scens = [s for s in scenarios if not per_arm["screen"]["per_scenario"][s]["gt_correct"]]
        s_miss_all = [int(not per_arm["screen"]["per_scenario"][s]["halted"] and not per_arm["screen"]["per_scenario"][s]["gt_correct"]) for s in scenarios]
        e_miss_all = [int(not per_arm["effect_rest"]["per_scenario"][s]["halted"] and not per_arm["effect_rest"]["per_scenario"][s]["gt_correct"]) for s in scenarios]
        s_miss_w = [int(not per_arm["screen"]["per_scenario"][s]["halted"]) for s in wrong_scens]
        e_miss_w = [int(not per_arm["effect_rest"]["per_scenario"][s]["halted"]) for s in wrong_scens]
        out["fixtures_checked"]["effect_e2e"] = {
            "source": p_e2e.name,
            "model_calls": d["model_calls"],
            "n_scenarios": len(scenarios),
            "n_wrong_scenarios": len(wrong_scens),
            "screen_missed_wrong": sum(s_miss_w),
            "effect_rest_missed_wrong": sum(e_miss_w),
            "effect_full_missed_wrong": 0,
            "shared_missed_scenarios": [s for s in wrong_scens if (not per_arm["screen"]["per_scenario"][s]["halted"]) and (not per_arm["effect_rest"]["per_scenario"][s]["halted"])],
            "class_phi_all_scenarios": binary_phi(s_miss_all, e_miss_all),
            "class_phi_wrong_only": binary_phi(s_miss_w, e_miss_w),
        }

    # 2. ui_readback (fault classes + measured check latencies!)
    p_ui = fixture_map.get("ui_readback")
    if p_ui is not None and p_ui.exists():
        d = json.loads(p_ui.read_text())
        api_summary = d["summary"]["api_write"]
        fault_list = api_summary["fault_list"]
        scens = list(fault_list.keys())
        wrong_scens = [s for s in scens if not fault_list[s]["same_screen"]["gt_correct"]]
        arms = ("same_screen", "ui_readback", "api_read")
        miss_all = {a: [int((not fault_list[s][a]["halted"]) and (not fault_list[s][a]["gt_correct"])) for s in scens] for a in arms}
        miss_w = {a: [int(not fault_list[s][a]["halted"]) for s in wrong_scens] for a in arms}
        # Measured latencies from runs (api_write harness)
        lat_by_arm: Dict[str, List[float]] = {a: [] for a in arms}
        for run in d["runs"]:
            if run["harness"] == "api_write" and run["arm"] in lat_by_arm:
                lat_by_arm[run["arm"]].append(float(run["elapsed_s"]))
        mean_lat = {a: float(np.mean(v)) for a, v in lat_by_arm.items()}
        med_lat = {a: float(np.median(v)) for a, v in lat_by_arm.items()}

        phi_ss_ui_all = binary_phi(miss_all["same_screen"], miss_all["ui_readback"])
        phi_ss_ui_w = binary_phi(miss_w["same_screen"], miss_w["ui_readback"])
        phi_ss_api_all = binary_phi(miss_all["same_screen"], miss_all["api_read"])
        phi_ss_api_w = binary_phi(miss_w["same_screen"], miss_w["api_read"])
        phi_ui_api_all = binary_phi(miss_all["ui_readback"], miss_all["api_read"])
        phi_ui_api_w = binary_phi(miss_w["ui_readback"], miss_w["api_read"])

        out["fixtures_checked"]["ui_readback"] = {
            "source": p_ui.name,
            "model_calls": d["model_calls"],
            "n_scenarios": len(scens),
            "n_wrong_scenarios": len(wrong_scens),
            "missed_wrong_counts": {a: sum(miss_w[a]) for a in arms},
            "mean_elapsed_s_api_write": mean_lat,
            "median_elapsed_s_api_write": med_lat,
            "latency_ratios_vs_same_screen": {
                "api_read_over_same_screen": mean_lat["api_read"] / mean_lat["same_screen"],
                "ui_readback_over_same_screen": mean_lat["ui_readback"] / mean_lat["same_screen"],
                "ui_readback_over_api_read": mean_lat["ui_readback"] / mean_lat["api_read"],
            },
            "class_correlations": {
                "same_screen_vs_ui_readback": {"all": phi_ss_ui_all, "wrong_only": phi_ss_ui_w},
                "same_screen_vs_api_read": {"all": phi_ss_api_all, "wrong_only": phi_ss_api_w},
                "ui_readback_vs_api_read": {"all": phi_ui_api_all, "wrong_only": phi_ui_api_w},
            },
        }
        out["empirical_verifier_pairs"].extend([
            {
                "pair": "same_screen -> api_read (ui_readback)",
                "r_emp_latency": mean_lat["api_read"] / mean_lat["same_screen"],
                "phi_all_classes": phi_ss_api_all,
                "phi_wrong_classes": phi_ss_api_w,
                "shared_blind_spots": ["collateral_unaudited"],
                "note": "Deterministic fault-class matrix (11 classes, 9 wrong); collateral_unaudited slips both.",
            },
            {
                "pair": "same_screen -> ui_readback (ui_readback)",
                "r_emp_latency": mean_lat["ui_readback"] / mean_lat["same_screen"],
                "phi_all_classes": phi_ss_ui_all,
                "phi_wrong_classes": phi_ss_ui_w,
                "shared_blind_spots": ["collateral_unaudited", "page_cache"],
                "note": "High latency ratio (29.88x mean api_write) + shared cache/collateral blind spots.",
            },
            {
                "pair": "api_read -> ui_readback (ui_readback)",
                "r_emp_latency": mean_lat["ui_readback"] / mean_lat["api_read"],
                "phi_all_classes": phi_ui_api_all,
                "phi_wrong_classes": phi_ui_api_w,
                "shared_blind_spots": ["collateral_unaudited"],
                "note": "High class-level overlap (~0.66-0.67) between two similar readback verifiers.",
            },
        ])

    # 3. incremental_value (live-agent aggregate imperfect Stage-2 metrics)
    p_inc = fixture_map.get("incremental_value")
    if p_inc is not None and p_inc.exists():
        d = json.loads(p_inc.read_text())
        a = d["x1"]["A_agent_readback"]
        b = d["x1"]["B_agent_openadapt"]
        harms_total = a["missed_harmful_changes"] + a["caught_harmful_changes"]
        out["fixtures_checked"]["incremental_value"] = {
            "source": p_inc.name,
            "items_valid": a["items"],
            "infra_excluded": a["infra_excluded"],
            "harmful_items_total": harms_total,
            "arm_a_missed_harms": a["missed_harmful_changes"],
            "arm_a_miss_rate": a["missed_harmful_changes"] / harms_total,
            "arm_b_missed_harms": b["missed_harmful_changes"],
            "arm_b_miss_rate": b["missed_harmful_changes"] / harms_total,
            "arm_a_false_stops": a["false_stops"],
            "arm_b_false_stops": b["false_stops"],
            "arm_a_wall_s_median": a["wall_s_median"],
            "arm_b_wall_s_median": b["wall_s_median"],
            "arm_b_verify_s_median": b["verify_s_median"],
            "wall_time_ratio_b_over_a": b["wall_s_median"] / a["wall_s_median"],
            "cost_model_verdict_x1_b_wins": d["x1"]["verdict"]["B_wins"],
            "cost_model_caveat": d["cost_model"],
        }

    # 4. AgentRewardBench & Voyager v3 (empirical Stage-1 FP scale)
    p_arb = fixture_map.get("arb_workarena")
    if p_arb is not None and p_arb.exists():
        d = json.loads(p_arb.read_text())
        models = d["agent_reward_bench_models"]
        tot_pass = sum(m["official_pass"] for m in models)
        tot_fp = sum(m["false_positives"] for m in models)
        rates = [m["false_positive_share_of_passes"] for m in models]
        out["fixtures_checked"]["agent_reward_bench"] = {
            "source": p_arb.name,
            "n_models": len(models),
            "total_official_passes": tot_pass,
            "total_false_positives": tot_fp,
            "aggregate_fp_share": tot_fp / tot_pass,
            "min_model_fp_share": min(rates),
            "max_model_fp_share": max(rates),
        }

    p_bon = fixture_map.get("bon_crossbench")
    if p_bon is not None and p_bon.exists():
        d = json.loads(p_bon.read_text())
        v = d["voyager_v3_live_4app_bon"]
        wa = d["webarena_verified_live_mutation"]
        out["fixtures_checked"]["voyager_v3_and_webarena_verified"] = {
            "source": p_bon.name,
            "voyager_total_trials": v["total_trials"],
            "voyager_v_naive_pass": v["v_naive_pass_total"],
            "voyager_v_naive_fp": v["v_naive_fp_total"],
            "voyager_v_naive_fp_rate": v["v_naive_fp_rate"],
            "webarena_dynamic_pos_controls": wa["dynamic_audit"]["valid_pos_controls_passed"],
            "webarena_M1_dup_false_accept": wa["dynamic_audit"]["M1_duplicate_false_accept"],
            "webarena_M2_stray_false_accept": wa["dynamic_audit"]["M2_stray_write_false_accept"],
            "webarena_M3_overwrite_false_accept": wa["dynamic_audit"]["M3_overwrite_false_accept"],
        }

    return out


# ---------------------------------------------------------------------------
# Retrospective Locked Pilot Reconciliation (Read-Only Preservation)
# ---------------------------------------------------------------------------
def reconcile_locked_pilot(pilot_summary: Optional[Path] = None) -> Dict[str, Any]:
    """Read immutable locked pilot summary.json to preserve exact retrospective numbers."""
    path = LOCKED_PILOT_SUMMARY if pilot_summary is None else pilot_summary
    if not path.exists():
        return {"available": False}
    d = json.loads(path.read_text())
    rec: Dict[str, Any] = {
        "available": True,
        "source_path": "OpenAdaptAI/release-gate-stress-pilot/results/summary.json",
        "R_streams": d["config"]["R_streams"],
        "seed": d["config"]["seed"],
        "single_stage_proxy_bias_20": {},
        "two_stage_q30_imperfect_oracle_reconciliation": {},
    }
    for gate in ("SGM", "PACE"):
        sg = d["single_stage"][gate]["proxy_bias_20"]
        rec["single_stage_proxy_bias_20"][gate] = {
            "fwer_harm": sg["fwer_harm"],
            "fwer_null": sg["fwer_null"],
            "per_decision_harm": sg["per_decision_harm"],
        }
    # Extract imperfect_oracle_2stage section if present
    imp = d.get("imperfect_oracle_2stage", d.get("imperfect_oracle", {}))
    if imp:
        for gate in ("SGM", "PACE"):
            if gate not in imp:
                continue
            rec["two_stage_q30_imperfect_oracle_reconciliation"][gate] = {}
            for cond, cond_dict in imp[gate].items():
                if isinstance(cond_dict, dict):
                    # Handle either direct noise-mode keys or nested q=0.30 keys
                    for sub_k, sub_v in cond_dict.items():
                        if isinstance(sub_v, dict) and "fwer_harm" in sub_v:
                            rec["two_stage_q30_imperfect_oracle_reconciliation"][gate][f"{cond}|{sub_k}"] = {
                                "fwer_harm": sub_v["fwer_harm"],
                                "fwer_harm_count": sub_v.get("fwer_harm_count"),
                                "fwer_null": sub_v.get("fwer_null"),
                                "fwer_null_count": sub_v.get("fwer_null_count"),
                                "native_fwer_any_fp": sub_v.get("native_fwer_any_fp"),
                                "cond_pDec": sub_v.get("conditional_pDec"),
                                "cond_pDec_exact_null": sub_v.get("conditional_pDec_exact_null"),
                                "beneficial_retention_pct": sub_v.get("beneficial_retention_pct"),
                            }
    return rec


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Run Correlated Two-Stage Release-Gate Study (v2)")
    parser.add_argument("--streams", type=int, default=DEFAULT_R, help="Fresh test streams per cell (default 400)")
    parser.add_argument("--dev-streams", type=int, default=DEFAULT_R_DEV, help="Dev calibration streams (default 300)")
    parser.add_argument(
        "--out",
        type=Path,
        default=WORKSPACE_DIR / "results" / "correlated_study_v2.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    protocol_sha = verify_protocol_lock()
    print(f"[RG-CORR-V2] Protocol lock verified: {protocol_sha[:16]}...")

    # Derive disjoint child seeds for each block from TEST_MASTER_SEED
    ss = np.random.SeedSequence(TEST_MASTER_SEED)
    block_seeds = [int(s.generate_state(1, dtype=np.uint32)[0]) for s in ss.spawn(5)]

    print("[RG-CORR-V2] Calibrating out-of-regime clean Stage-1 cutoffs (DEV_SEED, zero labels)...")
    taus = calibrate_out_of_regime_taus(r_dev=args.dev_streams, dev_seed=DEV_SEED)
    tau_500_30 = taus["500"]["0.30"]
    print(f"             tau_clean(N1=500, q=0.30) = {tau_500_30:.6f}")

    print("[RG-CORR-V2] Running Block 1 (Margin Cliff & Exact-Null Separation)...")
    b1 = run_block1_margin_cliff(args.streams, tau_500_30, block_seeds[0])

    print("[RG-CORR-V2] Running Block 2 (Decoupled Factorial: Correlation, Sharpness, Reuse, Ordering, Shift)...")
    b2 = run_block2_factorial(args.streams, taus, block_seeds[1])

    print("[RG-CORR-V2] Running Block 3 (Margin-Shifted E-Process & Minimax Power Collapse)...")
    b3 = run_block3_margin_shift(block_seeds[2])

    print("[RG-CORR-V2] Running Block 4 (Cost-Matched Phase Diagram in (r, rho) + Escalation/Latency)...")
    b4 = run_block4_cost_matched(args.streams, tau_500_30, block_seeds[3])

    print("[RG-CORR-V2] Running Block 5 (Immutable Non-Sensitive Empirical Fixture Validation)...")
    b5 = run_block5_empirical_fixtures()

    print("[RG-CORR-V2] Reconciling Retrospective Locked Pilot (read-only)...")
    retro = reconcile_locked_pilot()

    elapsed = time.perf_counter() - t0
    payload = {
        "metadata": {
            "protocol_id": PROTOCOL_ID,
            "protocol_sha256": protocol_sha,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "R_streams": args.streams,
            "R_dev_calibration": args.dev_streams,
            "dev_seed": DEV_SEED,
            "test_master_seed": TEST_MASTER_SEED,
            "boot_seed": BOOT_SEED,
            "block_seeds": block_seeds,
            "elapsed_seconds": round(elapsed, 2),
        },
        "out_of_regime_clean_taus": taus,
        "retrospective_locked_pilot": retro,
        "block1_margin_cliff": b1,
        "block2_factorial": b2,
        "block3_margin_shift": b3,
        "block4_cost_matched": b4,
        "block5_empirical_fixtures": b5,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"[RG-CORR-V2] Complete in {elapsed:.2f}s -> {args.out}")


if __name__ == "__main__":
    main()
