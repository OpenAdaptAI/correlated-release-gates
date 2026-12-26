#!/usr/bin/env python3
"""Generate publication-quality, color-blind-accessible figures from results/correlated_study_v2.json."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
RESULTS_PATH = WORKSPACE_DIR / "results" / "correlated_study_v2.json"
FIG_DIR = WORKSPACE_DIR / "figures"

# Okabe-Ito color-blind-safe palette
OI_VERMILION = "#D55E00"
OI_BLUE = "#0072B2"
OI_GREEN = "#009E73"
OI_PURPLE = "#CC79A7"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_BLACK = "#111111"
OI_GRAY = "#666666"


def setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_fig1_main(d: dict) -> None:
    """Main figure answering one question: at matched total cost, when does a second check prevent vs. amplify harm?"""
    setup_rc()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 4.45), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.14, top=0.86, wspace=0.28)

    pg = d["block4_cost_matched"]["phase_grid_cesc_0"]
    rhos = [0.00, 0.25, 0.50, 0.75, 1.00]
    rho_keys = [f"{x:.2f}" for x in rhos]

    # ---- Panel A: Cost-matched harm vs rho at r = 10.0 ----
    r10 = pg["10.0"]
    def extract(policy_key: str):
        y = np.array([100.0 * r10[rk][policy_key]["per_decision_harm"] for rk in rho_keys])
        lo = np.array([100.0 * r10[rk][policy_key]["per_decision_harm_ci95"][0] for rk in rho_keys])
        hi = np.array([100.0 * r10[rk][policy_key]["per_decision_harm_ci95"][1] for rk in rho_keys])
        return y, lo, hi

    y_s1, lo_s1, hi_s1 = extract("single_stage_s1")
    y_sel, lo_sel, hi_sel = extract("selective_fcfs_pace")
    y_rnd, lo_rnd, hi_rnd = extract("uniform_random_matched")
    y_red, lo_red, hi_red = extract("reduced_single_stage_s2_matched")
    y_rob, lo_rob, hi_rob = extract("margin_shifted_robust_pace")
    y_ora, _, _ = extract("idealized_oracle_pace")

    ax_a.fill_between(rhos, lo_sel, hi_sel, color=OI_VERMILION, alpha=0.15)
    ax_a.fill_between(rhos, lo_rnd, hi_rnd, color=OI_BLUE, alpha=0.13)
    ax_a.fill_between(rhos, lo_red, hi_red, color=OI_GREEN, alpha=0.10)

    ax_a.plot(rhos, y_s1, color=OI_GRAY, linestyle=":", marker="x", markersize=5.5, linewidth=1.6)
    ax_a.plot(rhos, y_sel, color=OI_VERMILION, linestyle="-", marker="o", markersize=6.0, linewidth=2.3)
    ax_a.plot(rhos, y_red, color=OI_GREEN, linestyle="-.", marker="^", markersize=5.5, linewidth=1.7)
    ax_a.plot(rhos, y_rnd, color=OI_BLUE, linestyle="--", marker="s", markersize=5.2, linewidth=1.9)
    ax_a.plot(rhos, y_rob, color=OI_PURPLE, linestyle="-", marker="D", markersize=4.8, linewidth=1.6)
    ax_a.plot(rhos, y_ora, color=OI_BLACK, linestyle="-", linewidth=1.1, alpha=0.8)

    # Highlight inversion crossing near rho = 0.27
    ax_a.axvline(0.27, color="#999999", linestyle="--", linewidth=0.9, alpha=0.7)
    ax_a.text(0.285, 13.8, "Inversion\n(rho ~ 0.27)", fontsize=7.6, color="#444444", va="top")

    # Direct labels (zero legend hunting!)
    ax_a.text(0.02, 19.9, "Single-stage Stage 1 (proxy only)", color=OI_GRAY, fontsize=8.0, fontweight="bold")
    ax_a.text(0.54, 10.6, "Selective two-stage\n(3.1x uniform at rho=1)", color=OI_VERMILION, fontsize=8.1, fontweight="bold")
    ax_a.text(0.55, 5.2, "Reduced single-stage S2", color=OI_GREEN, fontsize=7.8, fontweight="bold")
    ax_a.text(0.55, 2.0, "Uniform random S2 (cost-matched)", color=OI_BLUE, fontsize=7.9, fontweight="bold")
    ax_a.text(0.02, 1.05, "Margin-shifted robust (m0=0.05; ben. 2.6%)", color=OI_PURPLE, fontsize=7.4, fontweight="bold")
    ax_a.text(0.72, -0.85, "Oracle S2 (0.0%)", color=OI_BLACK, fontsize=7.5)

    ax_a.set_xlim(-0.04, 1.04)
    ax_a.set_ylim(-1.4, 21.8)
    ax_a.set_xticks(rhos)
    ax_a.set_xlabel("Update-level shared blind-spot correlation (rho)")
    ax_a.set_ylabel("Per-decision harmful approval rate (%)")
    ax_a.set_title("A. Harm at Matched Total Cost (r = c2/c1 = 10, b2 = 0.02)")
    ax_a.grid(axis="y", linestyle=":", alpha=0.35)

    # ---- Panel B: Cost-Matched (r, rho) Operating Window + Empirical Verifier Pairs ----
    r_vals = [0.5, 1.0, 2.0, 3.1, 5.0, 10.0, 15.7, 50.0]
    r_keys = [f"{r:.1f}" for r in r_vals]

    # Plot shaded analytical background using Theorem 4 boundary curve
    r_dense = np.logspace(math.log10(0.45), math.log10(55.0), 300)
    # Empirical average parameters from r=10.0 rho=0.00 selective run for clean boundary overlay
    sel_ref = pg["10.0"]["0.00"]["selective_fcfs_pace"]
    q_bar = sel_ref["mean_audits_per_stream"] / 25.0  # ~0.27
    n2_sel = sel_ref["mean_n2_per_audited"]
    n2_rand = pg["10.0"]["0.00"]["uniform_random_matched"]["mean_n2_per_audited"]
    # s1 ~ 0.999, s0 ~ 0.002, pi1 = pi2 = 0.20, phi_slot ~ 0.87 (from empirical selective slots)
    phi_slot_emp = 0.865
    s1_emp, s0_emp = 0.999, 0.002
    pi1 = pi2 = 0.20
    q_rand_curve = np.minimum(1.0, (500.0 + q_bar * r_dense * n2_sel) / (r_dense * n2_rand))
    rho_star_curve = (q_rand_curve / phi_slot_emp - (pi1 * s1_emp + (1 - pi1) * s0_emp)) / (
        (s1_emp - s0_emp) * math.sqrt(pi1 * (1 - pi1) * (1 - pi2) / pi2)
    )
    rho_star_clipped = np.clip(rho_star_curve, 0.0, 1.05)

    # Background regime fills
    r_util_boundary = 1.25
    ax_b.axvspan(0.42, r_util_boundary, color="#E5E5E5", alpha=0.65, zorder=0)
    mask_right = r_dense >= r_util_boundary
    ax_b.fill_between(
        r_dense[mask_right], 0.0, rho_star_clipped[mask_right],
        color=OI_SKY, alpha=0.22, zorder=0
    )
    ax_b.fill_between(
        r_dense[mask_right], rho_star_clipped[mask_right], 1.16,
        color=OI_ORANGE, alpha=0.22, zorder=0
    )
    ax_b.axvline(r_util_boundary, color=OI_GRAY, linestyle="--", linewidth=1.2, zorder=2)
    ax_b.plot(
        r_dense[mask_right], rho_star_clipped[mask_right],
        color=OI_BLACK, linestyle="-", linewidth=2.0, zorder=3
    )

    # Overlay measured Block 4 simulation grid points with distinct markers per outcome class
    marker_map = {
        "simpler_baseline_wins_or_ties_utility": ("s", OI_GRAY, "Baseline wins/ties utility"),
        "selective_safe_and_cost_effective": ("o", OI_BLUE, "Selective safe & cost-effective"),
        "selective_inconclusive_safety": ("D", OI_ORANGE, "Within cap, inconclusive vs baseline"),
        "selective_wins_utility_but_loses_safety": ("^", OI_VERMILION, "Selective wins utility, loses safety"),
    }
    plotted_labels = set()
    for rv, rk in zip(r_vals, r_keys):
        for rho_v, rhok in zip(rhos, rho_keys):
            lbl = pg[rk][rhok]["regime_label"]
            mk, col, txt = marker_map[lbl]
            kw = {"label": txt} if lbl not in plotted_labels else {}
            plotted_labels.add(lbl)
            ax_b.scatter([rv], [rho_v], marker=mk, color=col, edgecolor="white", linewidth=0.5, s=42, zorder=4, **kw)

    # Overlay empirical ui_readback verifier pairs (deterministic fault-class anchors!)
    emp_pairs = d["block5_empirical_fixtures"]["empirical_verifier_pairs"]
    pair_annots = [
        ("same_screen -> api_read", (1.65, 0.11)),
        ("same_screen -> ui_readback", (15.5, 0.37)),
        ("api_read -> ui_readback", (13.8, 0.62)),
    ]
    pill = {"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.85}
    for idx, ep in enumerate(emp_pairs):
        rx = ep["r_emp_latency"]
        ry = ep["phi_wrong_classes"]
        ax_b.scatter([rx], [ry], marker="*", color=OI_BLACK, edgecolor="white", linewidth=0.5, s=140, zorder=6)
        short_lbl, (tx, ty) = pair_annots[idx]
        ax_b.annotate(
            short_lbl,
            xy=(rx, ry),
            xytext=(tx, ty),
            fontsize=7.0,
            fontweight="bold",
            color=OI_BLACK,
            bbox=pill,
            arrowprops={"arrowstyle": "->", "color": OI_BLACK, "lw": 0.85},
            zorder=7,
        )

    # Direct regime text labels in clear non-overlapping corridors
    ax_b.text(0.70, 0.87, "Simpler baselines\nwin/tie utility\n(r <= 1)", fontsize=7.5, color="#333333", ha="center", fontweight="bold", bbox=pill, zorder=5)
    ax_b.text(9.8, 1.09, "High-cost correlated zone: Selective wins utility, loses safety", fontsize=7.2, color="#8C2D04", ha="center", va="center", fontweight="bold", bbox=pill, zorder=5)
    ax_b.text(13.5, 0.055, "Safe selective window", fontsize=7.6, color="#004C77", ha="center", fontweight="bold", bbox=pill, zorder=5)
    ax_b.text(2.6, 0.57, "rho*(r) ceiling", fontsize=7.4, color=OI_BLACK, rotation=-27, fontweight="bold")

    ax_b.set_xscale("log")
    ax_b.set_xlim(0.42, 62.0)
    ax_b.set_ylim(-0.06, 1.16)
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_b.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
    ax_b.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_b.set_xlabel("Stage-2 / Stage-1 per-pair cost ratio (r = c2 / c1, log scale)")
    ax_b.set_ylabel("Shared-error correlation (rho) / fault-class phi")
    ax_b.set_title("B. Cost-Matched (r, rho) Phase Map & OpenAdapt Anchors (*)")
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.0, -0.28), ncol=2, frameon=False, fontsize=7.5)

    fig.suptitle(
        "Correlated Two-Stage Release Gates at Matched Total Audit Cost (R = 400 Fresh Streams, alpha = 0.05)",
        fontsize=10.8,
        fontweight="bold",
        y=0.96,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig1_main.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_main.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_diagnostics(d: dict) -> None:
    """Supporting figure: Margin-shift power collapse (Block 3), Task reuse (Mech A2), and Ordering x Epoch Rollover (Block 2B)."""
    setup_rc()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.65))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.17, top=0.84, wspace=0.30)

    # Panel A: Block 3 Margin-shift power collapse
    b3 = d["block3_margin_shift"]["sweep"]
    m0s = [float(k) for k in b3]
    p_pow = [100.0 * b3[k]["beneficial_power_pace"] for k in b3]
    s_pow = [100.0 * b3[k]["beneficial_power_sgm"] for k in b3]
    p_bnd = [100.0 * b3[k]["boundary_harm_fp_pace"] for k in b3]
    ax1.plot(m0s, s_pow, color=OI_BLUE, linestyle="-", marker="o", markersize=5, linewidth=2.0, label="SGM ben. power")
    ax1.plot(m0s, p_pow, color=OI_VERMILION, linestyle="--", marker="s", markersize=4.8, linewidth=1.9, label="PACE-ONS ben. power")
    ax1.plot(m0s, p_bnd, color=OI_GREEN, linestyle=":", marker="^", markersize=4.8, linewidth=1.7, label="Boundary harm FP")
    ax1.axhline(5.0, color=OI_BLACK, linestyle="--", linewidth=0.9, alpha=0.6)
    ax1.axvline(0.05, color="#888888", linestyle=":", linewidth=1.0)
    ax1.text(0.0485, 42.0, "m0 = delta_ben\n(minimax collapse)", fontsize=7.2, color="#444444", ha="right")
    ax1.set_xlabel("Margin shift m0")
    ax1.set_ylabel("Approval rate (%)")
    ax1.set_title("A. Robust Shift Power Collapse")
    ax1.legend(frameon=False, fontsize=7.4, loc="upper right")
    ax1.grid(axis="y", linestyle=":", alpha=0.35)

    # Panel B: Block 2A-iii Mechanism A2 Task Reuse
    a2 = d["block2_factorial"]["mechanism_a2_task_reuse"]
    gammas = [a2[k]["gamma"] for k in a2]
    p_fp = [100.0 * a2[k]["pace_fp_rate"] for k in a2]
    s_fp = [100.0 * a2[k]["sgm_fp_rate"] for k in a2]
    ax2.plot(gammas, s_fp, color=OI_BLUE, linestyle="-", marker="o", markersize=5.2, linewidth=2.0, label="SGM exact-null FP")
    ax2.plot(gammas, p_fp, color=OI_VERMILION, linestyle="--", marker="s", markersize=5.0, linewidth=1.9, label="PACE-ONS exact-null FP")
    ax2.axhline(5.0, color=OI_BLACK, linestyle="--", linewidth=0.9, alpha=0.6)
    ax2.text(0.98, 5.4, "alpha = 5%", fontsize=7.4, color=OI_BLACK, ha="right")
    ax2.set_xlabel("Stage-1 task reuse fraction (gamma)")
    ax2.set_ylabel("Selected exact-null FP rate (%)")
    ax2.set_title("B. Task-Reuse Post-Selection Leakage")
    ax2.legend(frameon=False, fontsize=7.4, loc="upper left")
    ax2.grid(axis="y", linestyle=":", alpha=0.35)

    # Panel C: Block 2B Ordering x Out-of-Regime Bias x Epoch Rollover tradeoff (PACE, oracle S2)
    f2b = d["block2_factorial"]["factorial_2b_ordering_bias"]
    cats = ["Random\n(0% S1 bias)", "Random\n(20% S1 bias)", "Front-load\n(0% S1 bias)", "Front-load\n(20% S1 bias)"]
    keys_fcfs = [
        "random|s1_0|s2_oracle_0|fcfs",
        "random|s1_20|s2_oracle_0|fcfs",
        "front_loaded_harmful|s1_0|s2_oracle_0|fcfs",
        "front_loaded_harmful|s1_20|s2_oracle_0|fcfs",
    ]
    keys_ep = [k.replace("|fcfs", "|epoch_rollover") for k in keys_fcfs]
    v_fcfs = [100.0 * f2b[k]["PACE"]["beneficial_rate"] for k in keys_fcfs]
    v_ep = [100.0 * f2b[k]["PACE"]["beneficial_rate"] for k in keys_ep]
    x = np.arange(len(cats))
    w = 0.36
    ax3.bar(x - w / 2, v_fcfs, width=w, color=OI_BLUE, label="FCFS")
    ax3.bar(x + w / 2, v_ep, width=w, color=OI_ORANGE, hatch="//", edgecolor="#333333", linewidth=0.5, label="Epoch rollover")
    for xi, vf, ve in zip(x, v_fcfs, v_ep):
        ax3.text(xi - w / 2, vf + 1.5, f"{vf:.1f}", ha="center", fontsize=7.2)
        ax3.text(xi + w / 2, ve + 1.5, f"{ve:.1f}", ha="center", fontsize=7.2)
    ax3.set_xticks(x)
    ax3.set_xticklabels(cats, fontsize=7.3)
    ax3.set_ylim(0, 80)
    ax3.set_ylabel("Beneficial approval rate (%)")
    ax3.set_title("C. Out-of-Regime Ordering Tradeoff")
    ax3.legend(frameon=False, fontsize=7.4, loc="upper right")
    ax3.grid(axis="y", linestyle=":", alpha=0.35)

    fig.suptitle("Diagnostic Mechanisms: Minimax Shift Cost, Task Reuse, and Out-of-Regime Slot Starvation", fontsize=10.3, fontweight="bold", y=0.97)
    fig.savefig(FIG_DIR / "fig2_diagnostics.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    d = json.loads(RESULTS_PATH.read_text())
    make_fig1_main(d)
    make_fig2_diagnostics(d)
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
