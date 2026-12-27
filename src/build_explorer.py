#!/usr/bin/env python3
"""Build the zero-dependency interactive GitHub Pages explorer (docs/index.html)
directly from verified results/correlated_study_v2.json.

Usage:
    python3 src/build_explorer.py          # Generate docs/index.html
    python3 src/build_explorer.py --check  # Verify docs/index.html matches results JSON
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Mapping

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
RESULTS_PATH = WORKSPACE_DIR / "results" / "correlated_study_v2.json"
DEFAULT_OUT_PATH = WORKSPACE_DIR / "docs" / "index.html"
REPO_URL = "https://github.com/OpenAdaptAI/correlated-release-gates"

POLICY_KEYS = (
    "selective_fcfs_pace",
    "selective_fcfs_sgm",
    "selective_epoch_pace",
    "uniform_random_matched",
    "reduced_single_stage_s2_matched",
    "margin_shifted_robust_pace",
    "single_stage_s1",
    "idealized_oracle_pace",
)

POLICY_FIELDS = (
    "per_decision_harm",
    "per_decision_harm_ci95",
    "per_decision_harm_ucb95",
    "fwer_harm",
    "fwer_harm_ci95",
    "fwer_harm_ucb95",
    "beneficial_rate",
    "beneficial_rate_ci95",
    "mean_audits_per_stream",
    "mean_n2_per_audited",
    "mean_cost_c1_per_stream",
    "harm_approved_count",
    "harm_total_count",
    "fwer_harm_count",
    "streams",
    "beneficial_approved_count",
    "beneficial_total_count",
)


def _pick_policy(policy: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: policy[k] for k in POLICY_FIELDS}


def extract_explorer_data(study: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract exact verified summary data needed by docs/index.html."""
    meta = study["metadata"]
    b4 = study["block4_cost_matched"]
    pg_in = b4["phase_grid_cesc_0"]

    phase_grid: Dict[str, Dict[str, Any]] = {}
    for r_val in b4["r_grid"]:
        rk = f"{r_val:.1f}"
        phase_grid[rk] = {}
        for rho_val in b4["rho_grid"]:
            rhok = f"{rho_val:.2f}"
            cell = pg_in[rk][rhok]
            phase_grid[rk][rhok] = {
                "r": cell["r"],
                "rho": cell["rho"],
                "regime_label": cell["regime_label"],
                "q_rand_match": cell["q_rand_match"],
                "n_max_reduced_single": cell["n_max_reduced_single"],
                "paired_sel_minus_rand_pd_harm": cell["paired_sel_minus_rand_pd_harm"],
                "paired_sel_minus_rand_ben": cell["paired_sel_minus_rand_ben"],
                "paired_sel_minus_red_pd_harm": cell["paired_sel_minus_red_pd_harm"],
                "paired_sel_minus_red_ben": cell["paired_sel_minus_red_ben"],
                "policies": {pk: _pick_policy(cell[pk]) for pk in POLICY_KEYS},
            }

    b2_corr_in = study["block2_factorial"]["correlation_sweep_mech_b"]
    block2_corr = []
    for k, v in b2_corr_in.items():
        block2_corr.append({
            "key": k,
            "rho": v["rho"],
            "enrichment_v2_given_s1": v["enrichment_v2_given_s1"],
            "cond_bias_given_s1": v["cond_bias_given_s1"],
            "marginal_v2_rate": v["marginal_v2_rate"],
            "pace_sel_pd_harm": v["PACE"]["selective"]["per_decision_harm"],
            "pace_sel_pd_harm_ci95": v["PACE"]["selective"]["per_decision_harm_ci95"],
            "pace_sel_fwer_harm": v["PACE"]["selective"]["fwer_harm"],
            "pace_sel_ben": v["PACE"]["selective"]["beneficial_rate"],
            "pace_unif_pd_harm": v["PACE"]["uniform_same_slots"]["per_decision_harm"],
            "pace_unif_pd_harm_ci95": v["PACE"]["uniform_same_slots"]["per_decision_harm_ci95"],
            "sgm_sel_pd_harm": v["SGM"]["selective"]["per_decision_harm"],
            "sgm_sel_fwer_harm": v["SGM"]["selective"]["fwer_harm"],
        })
    block2_corr.sort(key=lambda item: item["rho"])

    b3_in = study["block3_margin_shift"]
    block3_sweep = []
    for k, v in b3_in["sweep"].items():
        block3_sweep.append({
            "key": k,
            "m0": v["m0"],
            "kl_inflation_factor": v["kl_inflation_factor"],
            "beneficial_power_pace": v["beneficial_power_pace"],
            "beneficial_power_sgm": v["beneficial_power_sgm"],
            "boundary_harm_fp_pace": v["boundary_harm_fp_pace"],
            "boundary_harm_fp_sgm": v["boundary_harm_fp_sgm"],
            "boundary_null_fp_pace": v["boundary_null_fp_pace"],
            "beneficial_mean_n2_pace": v["beneficial_mean_n2_pace"],
        })
    block3_sweep.sort(key=lambda item: item["m0"])

    b5_pairs = []
    for ep in study["block5_empirical_fixtures"]["empirical_verifier_pairs"]:
        b5_pairs.append({
            "pair": ep["pair"],
            "r_emp_latency": ep["r_emp_latency"],
            "phi_all_classes": ep["phi_all_classes"],
            "phi_wrong_classes": ep["phi_wrong_classes"],
            "shared_blind_spots": ep["shared_blind_spots"],
        })

    return {
        "metadata": {
            "protocol_id": meta["protocol_id"],
            "protocol_sha256": meta["protocol_sha256"],
            "R_streams": meta["R_streams"],
            "R_dev_calibration": meta["R_dev_calibration"],
            "dev_seed": meta["dev_seed"],
            "test_master_seed": meta["test_master_seed"],
            "tau_clean_500_30": study["out_of_regime_clean_taus"]["500"]["0.30"],
            "alpha": 0.05,
            "n_harmful_per_stream": 5,
            "max_implied_fwer_harm": 1.0 - (1.0 - 0.05) ** 5,
        },
        "block4": {
            "r_grid": list(b4["r_grid"]),
            "rho_grid": list(b4["rho_grid"]),
            "phase_grid": phase_grid,
        },
        "block2_correlation_sweep": block2_corr,
        "block3_margin_shift": {
            "n_trials": b3_in["n_trials"],
            "n_max": b3_in["n_max"],
            "zero_tv_distance": b3_in["zero_tv_witness"]["tv_distance"],
            "sweep": block3_sweep,
        },
        "block5_empirical_pairs": b5_pairs,
    }


def extract_embedded_data(html_text: str) -> Dict[str, Any]:
    """Parse the embedded JSON data payload from generated docs/index.html."""
    match = re.search(
        r'<script id="study-data" type="application/json">\s*(.*?)\s*</script>',
        html_text,
        flags=re.DOTALL,
    )
    if not match:
        raise ValueError("Could not find <script id=\"study-data\"> block in HTML")
    return json.loads(match.group(1))


def build_html(study: Mapping[str, Any]) -> str:
    """Render the self-contained interactive explorer HTML from study results."""
    data = extract_explorer_data(study)
    meta = data["metadata"]
    embedded_json = json.dumps(data, sort_keys=True, separators=(",", ":")).replace("</", "<\\/")
    sha_short = meta["protocol_sha256"][:12]

    template = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Correlated Two-Stage Release Approval: Interactive Phase Diagram</title>
  <meta name="description" content="Interactive phase diagram and correlation curves for correlated two-stage sequential release-approval rules (Protocol RG-CORR-V2-2026-12-24).">
  <style>
    :root {
      --bg: #FAF9F6;
      --surface: #FFFFFF;
      --surface-subtle: #F4F5F7;
      --border: #E2E5EC;
      --border-strong: #C5CBD8;
      --ink: #171A1F;
      --ink-muted: #525866;
      --ink-faint: #7A8291;
      --accent: #0B6E99;

      --safe-bg: #E6F4FA;
      --safe-border: #3B97C2;
      --safe-ink: #084D6E;

      --inconc-bg: #FEF5DC;
      --inconc-border: #C48A00;
      --inconc-ink: #7A5200;

      --unsafe-bg: #FDECE7;
      --unsafe-border: #D55E00;
      --unsafe-ink: #9A2F0E;

      --base-bg: #F0F2F5;
      --base-border: #9CA3AF;
      --base-ink: #3E4652;

      --sans: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      --serif: ui-serif, Georgia, Cambria, "Times New Roman", Times, serif;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
      --radius: 8px;
    }

    * { box-sizing: border-box; }

    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 15px;
      line-height: 1.5;
      overflow-x: hidden;
      -webkit-font-smoothing: antialiased;
    }

    a {
      color: var(--accent);
      text-decoration: none;
    }
    a:hover {
      text-decoration: underline;
    }

    code, .mono {
      font-family: var(--mono);
      font-size: 0.9em;
    }

    .page {
      max-width: 1180px;
      margin: 0 auto;
      padding: 28px 20px 56px;
    }

    /* Header */
    header.site-header {
      border-bottom: 1px solid var(--border);
      padding-bottom: 20px;
      margin-bottom: 24px;
    }

    .header-meta {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px 16px;
      font-size: 12.5px;
      color: var(--ink-muted);
      margin-bottom: 10px;
    }

    .meta-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 2px 10px;
      font-family: var(--mono);
      font-size: 11.5px;
      color: var(--ink-muted);
    }

    h1 {
      margin: 0 0 10px;
      font-family: var(--serif);
      font-weight: 700;
      font-size: clamp(1.55rem, 2.6vw, 2.1rem);
      line-height: 1.2;
      letter-spacing: -0.015em;
      color: var(--ink);
    }

    .lead {
      margin: 0;
      max-width: 82ch;
      font-size: 15.5px;
      color: var(--ink-muted);
    }

    .lead strong {
      color: var(--ink);
      font-weight: 600;
    }

    /* Background & Glossary Card */
    .context-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.05fr) minmax(0, 1.15fr);
      gap: 16px 24px;
      align-items: start;
    }

    .context-prose p {
      margin: 0 0 10px;
      font-size: 14px;
      color: var(--ink-muted);
      line-height: 1.55;
    }

    .context-prose p:last-child {
      margin-bottom: 0;
    }

    .context-prose strong {
      color: var(--ink);
      font-weight: 600;
    }

    .glossary-list {
      display: grid;
      grid-template-columns: 1fr;
      gap: 7px;
      margin: 0;
      padding: 12px 14px;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 6px;
      font-size: 13px;
      color: var(--ink-muted);
    }

    .glossary-item {
      display: grid;
      grid-template-columns: 112px minmax(0, 1fr);
      gap: 4px 10px;
      align-items: baseline;
      line-height: 1.45;
    }

    .glossary-term {
      font-family: var(--mono);
      font-size: 12px;
      font-weight: 650;
      color: var(--ink);
    }

    /* Cards & Sections */
    .section-block {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px 22px;
      margin-bottom: 22px;
    }

    .section-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px 16px;
      margin-bottom: 14px;
    }

    h2 {
      margin: 0;
      font-size: 17px;
      font-weight: 650;
      letter-spacing: -0.01em;
      color: var(--ink);
    }

    .section-sub {
      margin: 4px 0 0;
      font-size: 13.5px;
      color: var(--ink-muted);
    }

    /* Controls bar */
    .controls-panel {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px 24px;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 14px 16px;
      margin-bottom: 16px;
    }

    .slider-group {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }

    .slider-label-row {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      font-size: 13px;
      color: var(--ink-muted);
    }

    .slider-value {
      font-family: var(--mono);
      font-weight: 600;
      color: var(--ink);
      font-size: 13.5px;
      white-space: nowrap;
      flex-shrink: 0;
    }

    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
      cursor: pointer;
      margin: 2px 0;
    }

    .slider-ticks {
      display: flex;
      justify-content: space-between;
      font-family: var(--mono);
      font-size: 11px;
      color: var(--ink-faint);
    }

    .presets-row {
      grid-column: 1 / -1;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      padding-top: 8px;
      border-top: 1px solid var(--border);
    }

    .presets-label {
      font-size: 12px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--ink-faint);
      margin-right: 4px;
    }

    .preset-btn {
      appearance: none;
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--ink);
      border-radius: 999px;
      padding: 5px 11px;
      font-size: 12.5px;
      font-family: var(--sans);
      cursor: pointer;
      transition: background 0.12s ease, border-color 0.12s ease, color 0.12s ease;
    }

    .preset-btn:hover {
      border-color: var(--accent);
      color: var(--accent);
    }

    .preset-btn.active {
      background: var(--ink);
      border-color: var(--ink);
      color: #FFFFFF;
    }

    /* Main Phase Workspace */
    .phase-workspace {
      display: grid;
      grid-template-columns: minmax(0, 1.18fr) minmax(0, 0.92fr);
      gap: 22px;
      align-items: start;
    }

    .phase-workspace > *,
    .charts-grid > *,
    .footer-grid > * {
      min-width: 0;
    }

    /* 2D Grid */
    .grid-wrap {
      overflow-x: auto;
      max-width: 100%;
      padding-bottom: 4px;
      -webkit-overflow-scrolling: touch;
    }

    .phase-grid-shell {
      display: grid;
      grid-template-columns: 24px minmax(0, 1fr);
      gap: 8px;
      min-width: 530px;
    }

    .y-axis-title {
      writing-mode: vertical-rl;
      transform: rotate(180deg);
      text-align: center;
      font-size: 12px;
      font-weight: 600;
      color: var(--ink-muted);
      letter-spacing: 0.01em;
      display: flex;
      align-items: center;
      justify-content: center;
    }

    .phase-table {
      width: 100%;
      border-collapse: separate;
      border-spacing: 4px;
      table-layout: fixed;
    }

    .phase-table th {
      font-size: 11.5px;
      font-family: var(--mono);
      font-weight: 600;
      color: var(--ink-muted);
      text-align: center;
      padding: 4px 2px;
    }

    .phase-table th.row-hdr {
      text-align: right;
      padding-right: 6px;
      width: 46px;
    }

    .phase-cell {
      position: relative;
      height: 54px;
      border-radius: 5px;
      border: 1.5px solid transparent;
      text-align: center;
      vertical-align: middle;
      cursor: pointer;
      padding: 4px 2px;
      user-select: none;
      transition: transform 0.08s ease, box-shadow 0.08s ease, border-color 0.08s ease;
    }

    .phase-cell:hover {
      transform: translateY(-1px);
      box-shadow: 0 2px 6px rgba(23, 26, 31, 0.12);
      z-index: 2;
    }

    .phase-cell:focus-visible {
      outline: 2px solid var(--ink);
      outline-offset: 2px;
      z-index: 3;
    }

    .phase-cell.selected {
      box-shadow: 0 0 0 2.5px var(--ink);
      z-index: 4;
    }

    .phase-cell .cell-pd {
      display: block;
      font-family: var(--mono);
      font-size: 12px;
      font-weight: 700;
      line-height: 1.15;
    }

    .phase-cell .cell-fwer {
      display: block;
      font-family: var(--mono);
      font-size: 10px;
      opacity: 0.85;
      margin-top: 2px;
      line-height: 1.1;
      white-space: nowrap;
    }

    .regime-safe {
      background: var(--safe-bg);
      border-color: var(--safe-border);
      color: var(--safe-ink);
    }
    .regime-inconc {
      background: var(--inconc-bg);
      border-color: var(--inconc-border);
      color: var(--inconc-ink);
    }
    .regime-unsafe {
      background: var(--unsafe-bg);
      border-color: var(--unsafe-border);
      color: var(--unsafe-ink);
    }
    .regime-base {
      background: var(--base-bg);
      border-color: var(--base-border);
      color: var(--base-ink);
    }

    .x-axis-caption {
      text-align: center;
      font-size: 12px;
      font-weight: 600;
      color: var(--ink-muted);
      margin-top: 6px;
      padding-left: 52px;
    }

    .grid-legend {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px 14px;
      margin-top: 14px;
      padding-top: 12px;
      border-top: 1px solid var(--border);
      font-size: 12px;
      color: var(--ink-muted);
    }

    .legend-item {
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .legend-swatch {
      width: 14px;
      height: 14px;
      border-radius: 3px;
      border: 1.5px solid transparent;
      flex-shrink: 0;
    }

    .grid-hover-hint {
      margin-top: 10px;
      font-size: 12px;
      color: var(--ink-faint);
    }

    /* Empirical Anchor Strip */
    .empirical-strip {
      margin-top: 14px;
      padding: 10px 12px;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 6px;
      font-size: 12px;
      color: var(--ink-muted);
    }

    .empirical-strip-title {
      font-weight: 650;
      color: var(--ink);
      margin-bottom: 6px;
      font-size: 12px;
    }

    .empirical-list {
      display: flex;
      flex-direction: column;
      gap: 4px;
      margin: 0;
      padding: 0;
      list-style: none;
    }

    .empirical-list li {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 4px 10px;
      font-family: var(--mono);
      font-size: 11.5px;
    }

    /* Readout Panel */
    .readout-panel {
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 16px 18px;
      background: var(--bg);
    }

    .readout-top {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 10px;
    }

    .coord-title {
      font-family: var(--mono);
      font-size: 15px;
      font-weight: 700;
      color: var(--ink);
    }

    .budget-meta {
      font-family: var(--mono);
      font-size: 11.5px;
      color: var(--ink-muted);
    }

    .verdict-badge {
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      gap: 2px;
      padding: 8px 12px;
      border-radius: 5px;
      border: 1.5px solid transparent;
      font-size: 13px;
      font-weight: 650;
      margin-bottom: 8px;
      width: 100%;
    }

    .verdict-code {
      font-family: var(--mono);
      font-size: 11px;
      font-weight: 500;
      opacity: 0.85;
      word-break: break-word;
    }

    .verdict-explain {
      margin: 0 0 14px;
      font-size: 13px;
      color: var(--ink-muted);
      line-height: 1.45;
    }

    /* Affirmative Safety Checklist */
    .checklist {
      display: grid;
      grid-template-columns: 1fr;
      gap: 6px;
      margin-bottom: 16px;
      padding: 10px 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
    }

    .check-row {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 8px;
      font-size: 12.5px;
    }

    .check-left {
      display: flex;
      align-items: baseline;
      gap: 7px;
      color: var(--ink);
    }

    .check-tag {
      display: inline-block;
      font-family: var(--mono);
      font-size: 10.5px;
      font-weight: 700;
      padding: 1px 6px;
      border-radius: 3px;
      flex-shrink: 0;
    }

    .check-tag.pass {
      background: var(--safe-bg);
      color: var(--safe-ink);
      border: 1px solid var(--safe-border);
    }

    .check-tag.fail {
      background: var(--unsafe-bg);
      color: var(--unsafe-ink);
      border: 1px solid var(--unsafe-border);
    }

    .check-tag.warn {
      background: var(--inconc-bg);
      color: var(--inconc-ink);
      border: 1px solid var(--inconc-border);
    }

    .check-val {
      font-family: var(--mono);
      font-size: 11.5px;
      color: var(--ink-muted);
      text-align: right;
      white-space: nowrap;
    }

    /* Gauges */
    .gauges-block {
      display: flex;
      flex-direction: column;
      gap: 12px;
      margin-bottom: 16px;
    }

    .gauge-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 10px 12px;
    }

    .gauge-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      margin-bottom: 6px;
    }

    .gauge-title {
      font-size: 12.5px;
      font-weight: 600;
      color: var(--ink);
    }

    .gauge-nums {
      font-family: var(--mono);
      font-size: 12px;
      color: var(--ink-muted);
    }

    .gauge-nums strong {
      color: var(--ink);
    }

    .gauge-track {
      position: relative;
      height: 14px;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 4px;
      overflow: visible;
    }

    .gauge-ucb-fill {
      position: absolute;
      left: 0;
      top: 0;
      bottom: 0;
      border-radius: 3px;
      opacity: 0.32;
      transition: width 0.16s ease;
    }

    .gauge-point-fill {
      position: absolute;
      left: 0;
      top: 0;
      bottom: 0;
      border-radius: 3px;
      transition: width 0.16s ease;
    }

    .gauge-cap-line {
      position: absolute;
      top: -4px;
      bottom: -4px;
      width: 2px;
      background: var(--ink);
      z-index: 3;
    }

    .gauge-foot {
      display: flex;
      justify-content: space-between;
      margin-top: 5px;
      font-family: var(--mono);
      font-size: 11px;
      color: var(--ink-faint);
    }

    /* Paired diffs & Comparison table */
    .sub-heading {
      font-size: 12px;
      font-weight: 650;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--ink-muted);
      margin: 14px 0 6px;
    }

    .paired-grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 8px;
      margin-bottom: 12px;
    }

    .paired-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 5px;
      padding: 8px 11px;
    }

    .paired-card-title {
      font-size: 11.5px;
      font-weight: 650;
      color: var(--ink-muted);
      margin-bottom: 4px;
    }

    .paired-line {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      font-family: var(--mono);
      font-size: 11.5px;
      line-height: 1.55;
    }

    .paired-pos-bad { color: var(--unsafe-ink); font-weight: 600; }
    .paired-pos-good { color: var(--safe-ink); font-weight: 600; }
    .paired-neutral { color: var(--ink); }

    .mini-table-wrap {
      overflow-x: auto;
    }

    .mini-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 5px;
    }

    .mini-table th,
    .mini-table td {
      padding: 6px 8px;
      border-bottom: 1px solid var(--border);
      text-align: right;
      white-space: nowrap;
    }

    .mini-table th:first-child,
    .mini-table td:first-child {
      text-align: left;
    }

    .mini-table th {
      font-size: 11px;
      font-weight: 650;
      color: var(--ink-muted);
      background: var(--surface-subtle);
    }

    .mini-table tr:last-child td {
      border-bottom: none;
    }

    .mini-table tr.row-highlight td {
      background: #F4F9FC;
      font-weight: 600;
    }

    .mini-table td.num {
      font-family: var(--mono);
      font-size: 11.5px;
    }

    /* Charts section */
    .charts-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.25fr) minmax(0, 0.95fr);
      gap: 22px;
      align-items: start;
    }

    .chart-card {
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 14px 16px;
      background: var(--surface);
    }

    .chart-controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 10px;
    }

    .chart-title {
      margin: 0;
      font-size: 14.5px;
      font-weight: 650;
      color: var(--ink);
    }

    .seg-group {
      display: inline-flex;
      border: 1px solid var(--border-strong);
      border-radius: 5px;
      overflow: hidden;
      background: var(--surface-subtle);
    }

    .seg-btn {
      appearance: none;
      border: none;
      background: transparent;
      padding: 4px 9px;
      font-size: 12px;
      font-family: var(--sans);
      color: var(--ink-muted);
      cursor: pointer;
    }

    .seg-btn.active {
      background: var(--ink);
      color: #FFFFFF;
      font-weight: 600;
    }

    .svg-host {
      position: relative;
      width: 100%;
    }

    .svg-host svg {
      display: block;
      width: 100%;
      height: auto;
    }

    .chart-tooltip {
      position: absolute;
      pointer-events: none;
      background: rgba(23, 26, 31, 0.94);
      color: #FFFFFF;
      padding: 8px 10px;
      border-radius: 5px;
      font-size: 11.5px;
      font-family: var(--mono);
      line-height: 1.45;
      min-width: 190px;
      box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
      opacity: 0;
      transition: opacity 0.1s ease;
      z-index: 10;
    }

    .chart-legend {
      display: flex;
      flex-wrap: wrap;
      gap: 8px 14px;
      margin-top: 10px;
      font-size: 12px;
      color: var(--ink-muted);
    }

    .chart-legend-item {
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }

    .legend-line {
      width: 18px;
      height: 0;
      border-top: 2.5px solid #000;
      display: inline-block;
    }

    .chart-note {
      margin: 8px 0 0;
      font-size: 12px;
      color: var(--ink-faint);
      line-height: 1.45;
    }

    /* Footer */
    footer.repro-footer {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px 22px;
      font-size: 13px;
      color: var(--ink-muted);
    }

    .footer-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.9fr);
      gap: 18px 28px;
      margin-top: 10px;
    }

    pre.cmd-block {
      margin: 8px 0 0;
      padding: 11px 13px;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 5px;
      font-family: var(--mono);
      font-size: 12px;
      line-height: 1.55;
      color: var(--ink);
      overflow-x: auto;
    }

    .footer-links {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 16px;
      margin-top: 10px;
      font-size: 12.5px;
    }

    /* Responsive */
    @media (max-width: 960px) {
      .context-grid,
      .phase-workspace,
      .charts-grid,
      .footer-grid {
        grid-template-columns: 1fr;
      }
    }

    @media (max-width: 640px) {
      .page {
        padding: 16px 12px 40px;
      }
      .glossary-item {
        grid-template-columns: 1fr;
        gap: 1px;
      }
      .section-block,
      footer.repro-footer {
        padding: 14px 14px;
      }
      .controls-panel {
        grid-template-columns: 1fr;
        padding: 12px;
      }
      .grid-legend {
        grid-template-columns: 1fr;
      }
      .y-axis-title {
        display: none;
      }
      .phase-grid-shell {
        grid-template-columns: 1fr;
        min-width: 520px;
      }
      .x-axis-caption {
        padding-left: 0;
      }
      .phase-cell {
        height: 48px;
      }
      .paired-line {
        flex-wrap: wrap;
      }
      .check-row {
        flex-wrap: wrap;
      }
      .preset-btn {
        font-size: 12px;
        text-align: left;
      }
    }
  </style>
</head>
<body>
  <div class="page">
    <header class="site-header">
      <div class="header-meta">
        <span class="meta-pill">Protocol __PROTOCOL_ID__</span>
        <span class="meta-pill">SHA-256 __SHA_SHORT__</span>
        <span class="meta-pill">R = __R_STREAMS__ streams / cell</span>
        <a href="__REPO_URL__" target="_blank" rel="noopener">OpenAdaptAI/correlated-release-gates</a>
      </div>
      <h1>Correlated Two-Stage Release Approval: Interactive Phase Diagram</h1>
      <p class="lead">
        Teams updating software agents often screen candidate changes with a fast proxy evaluator before running a slower automated verifier. In this simulation study, average Stage-2 verifier bias stays low at <strong>2%</strong> (<code>b_2 = 0.02</code>), yet shared blind spots between both stages raise selective per-decision harmful approvals from <strong>2.50% to 9.85%</strong> (at cost ratio <strong>r = 10</strong>) and raise stream-level harmful family-wise error rate to <strong>31.75%</strong> at <strong>r = 2.0, rho = 0.75</strong>.
      </p>
    </header>

    <main>
      <!-- Plain-English Background & Glossary -->
      <section class="section-block" aria-labelledby="background-heading">
        <div class="section-head">
          <div>
            <h2 id="background-heading">Background and How to Read This Page</h2>
            <p class="section-sub">
              Plain-English context on two-stage release-approval rules, shared blind spots, and the metrics shown below.
            </p>
          </div>
        </div>
        <div class="context-grid">
          <div class="context-prose">
            <p>
              <strong>What is a two-stage evaluation pipeline?</strong> When a team updates an AI agent (its prompt, tool policy, or model weights), running a thorough automated evaluation on every candidate is slow and expensive. Instead, a two-stage pipeline runs a cheap Stage-1 proxy screen on every candidate update and sends only candidates that pass screening to a slower Stage-2 sequential statistical test (such as PACE-ONS or SGM-CTHS) to decide whether to ship the update.
            </p>
            <p>
              <strong>Why shared blind spots matter:</strong> A blind spot is a failure class that an automated verifier misses. Here, 80% of harmful updates are rejected cleanly by Stage 2, while a 20% blind-spot subgroup fools it (conditional bias <code>b_bar_2 = 0.10</code>, keeping average Stage-2 bias across all harmful updates at <code>b_2 = 0.02</code>). When Stage 1 and Stage 2 miss the same failures (<code>rho &gt; 0</code>), Stage 1 filters out easy-to-catch bad updates and routes mostly blind-spot updates into Stage 2, even when Stage 2 tests 100% fresh tasks.
            </p>
          </div>
          <div class="glossary-list" aria-label="Key terms and parameters">
            <div class="glossary-item">
              <span class="glossary-term">rho (0 to 1)</span>
              <span>Shared blind-spot correlation between Stage 1 and Stage 2 across candidate updates (<code>0.00</code> = independent misses; <code>1.00</code> = identical blind spots).</span>
            </div>
            <div class="glossary-item">
              <span class="glossary-term">r = c_2 / c_1</span>
              <span>Cost ratio: how many times more expensive one Stage-2 task evaluation is than one Stage-1 task evaluation (<code>0.5x</code> to <code>50x</code>).</span>
            </div>
            <div class="glossary-item">
              <span class="glossary-term">FWER</span>
              <span>Family-Wise Error Rate: fraction of 25-update streams that approve at least one harmful update (capped at <code>22.62%</code>, implied by a <code>5%</code> per-decision limit over 5 harmful updates).</span>
            </div>
            <div class="glossary-item">
              <span class="glossary-term">UCB95</span>
              <span>95% Upper Confidence Bound: conservative upper limit on the true error rate across 400 simulated streams (<code>R = 400</code>).</span>
            </div>
            <div class="glossary-item">
              <span class="glossary-term">CI</span>
              <span>95% Confidence Interval: bootstrap uncertainty range around paired differences between selective screening and matched-budget baselines.</span>
            </div>
            <div class="glossary-item">
              <span class="glossary-term">PACE-ONS / SGM</span>
              <span>Two sequential statistical tests: adaptive Online Newton Step paired betting (PACE-ONS) and Statistical G&ouml;del Machine with Confirm-Triggered Harmonic Spending (SGM-CTHS).</span>
            </div>
          </div>
        </div>
      </section>

      <!-- Block 4 Interactive Phase Diagram -->
      <section class="section-block" aria-labelledby="phase-diagram-heading">
        <div class="section-head">
          <div>
            <h2 id="phase-diagram-heading">1. Cost-Matched Operating Phase Diagram (Block 4)</h2>
            <p class="section-sub">
              Click any <code>(r, rho)</code> cell or move the sliders to compare safety ceilings, matched-budget baselines, and paired bootstrap confidence intervals.
            </p>
          </div>
        </div>

        <div class="controls-panel">
          <div class="slider-group">
            <div class="slider-label-row">
              <label for="rho-slider">Blind-spot correlation (<code>rho</code>)</label>
              <span class="slider-value" id="rho-slider-val">rho = 0.75</span>
            </div>
            <input id="rho-slider" type="range" min="0" max="4" step="1" value="3" aria-label="Blind-spot correlation rho">
            <div class="slider-ticks" id="rho-ticks"></div>
          </div>

          <div class="slider-group">
            <div class="slider-label-row">
              <label for="r-slider">Stage-2 / Stage-1 cost ratio (<code>r = c_2 / c_1</code>)</label>
              <span class="slider-value" id="r-slider-val">r = 10.0x</span>
            </div>
            <input id="r-slider" type="range" min="0" max="7" step="1" value="5" aria-label="Stage-2 to Stage-1 cost ratio r">
            <div class="slider-ticks" id="r-ticks"></div>
          </div>

          <div class="presets-row" role="group" aria-label="Regime presets">
            <span class="presets-label">Presets:</span>
            <button type="button" class="preset-btn" data-r="10.0" data-rho="0.00">Uncorrelated safe (r=10, rho=0.00)</button>
            <button type="button" class="preset-btn" data-r="10.0" data-rho="0.25">Inconclusive margin (r=10, rho=0.25)</button>
            <button type="button" class="preset-btn" data-r="2.0" data-rho="0.50">Moderate correlation failure (r=2, rho=0.50, 25.25% FWER)</button>
            <button type="button" class="preset-btn" data-r="2.0" data-rho="0.75">High correlation failure (r=2, rho=0.75, 31.75% FWER)</button>
            <button type="button" class="preset-btn" data-r="10.0" data-rho="1.00">Worst-case blind spot (r=10, rho=1.00, 9.85% harm)</button>
          </div>
        </div>

        <div class="phase-workspace">
          <div>
            <div class="grid-wrap">
              <div class="phase-grid-shell">
                <div class="y-axis-title">Shared blind-spot correlation (rho)</div>
                <div>
                  <table class="phase-table" id="phase-grid-table" role="grid" aria-label="Block 4 phase diagram grid"></table>
                  <div class="x-axis-caption">Stage-2 / Stage-1 per-pair cost ratio (r = c_2 / c_1)</div>
                </div>
              </div>
            </div>

            <div class="grid-legend" id="phase-legend"></div>
            <div class="grid-hover-hint">
              Top: Selective PACE-ONS per-decision harm (%). Bottom: stream harmful FWER (<code>F</code>, %). Use arrow keys to move selection.
            </div>

            <div class="empirical-strip" id="empirical-anchors"></div>
          </div>

          <div class="readout-panel" id="readout-panel" aria-live="polite"></div>
        </div>
      </section>

      <!-- Block 1-3 & Block 4 Curves -->
      <section class="section-block" aria-labelledby="curves-heading">
        <div class="section-head">
          <div>
            <h2 id="curves-heading">2. Correlation Curves and Diagnostic Mechanisms (Blocks 2, 3, and 4)</h2>
            <p class="section-sub">
              Hover over any data point to inspect exact harm rates, stream FWER, Stage-1 blind-spot enrichment, and margin-shift power loss.
            </p>
          </div>
        </div>

        <div class="charts-grid">
          <div class="chart-card">
            <div class="chart-controls">
              <h3 class="chart-title" id="corr-chart-title">Harm vs. Correlation at Matched Cost (r = 10.0)</h3>
              <div class="seg-group" role="group" aria-label="Correlation chart metric">
                <button type="button" class="seg-btn active" data-metric="per_decision_harm">Per-Decision Harm</button>
                <button type="button" class="seg-btn" data-metric="fwer_harm">Stream FWER</button>
              </div>
            </div>
            <div class="svg-host" id="corr-chart-host">
              <div class="chart-tooltip" id="corr-tooltip"></div>
            </div>
            <div class="chart-legend" id="corr-chart-legend"></div>
            <p class="chart-note" id="corr-chart-note"></p>
          </div>

          <div class="chart-card">
            <div class="chart-controls">
              <h3 class="chart-title" id="diag-chart-title">Block 2A: Conditional Blind-Spot Enrichment</h3>
              <div class="seg-group" role="group" aria-label="Diagnostic chart view">
                <button type="button" class="seg-btn active" data-diag="block2a">Block 2A Enrichment</button>
                <button type="button" class="seg-btn" data-diag="block3">Block 3 Margin Shift</button>
              </div>
            </div>
            <div class="svg-host" id="diag-chart-host">
              <div class="chart-tooltip" id="diag-tooltip"></div>
            </div>
            <div class="chart-legend" id="diag-chart-legend"></div>
            <p class="chart-note" id="diag-chart-note"></p>
          </div>
        </div>
      </section>
    </main>

    <footer class="repro-footer">
      <strong>Methodology and Reproducibility</strong>
      <div class="footer-grid">
        <div>
          <p style="margin: 4px 0 8px;">
            All numbers on this page are embedded directly at build time from <code>results/correlated_study_v2.json</code> (Protocol <code>__PROTOCOL_ID__</code>, <code>R = __R_STREAMS__</code> independent streams of 25 updates per cell, out-of-regime cutoff <code>tau_clean = 0.0180</code>, <code>alpha = 0.05</code>). Block 4 matches comparator budgets using realized Selective FCFS PACE stopping times, as disclosed in the repository README.
          </p>
          <div class="footer-links">
            <a href="__REPO_URL__" target="_blank" rel="noopener">GitHub Repository</a>
            <a href="__REPO_URL__/blob/main/protocol/PROTOCOL_LOCK.sha256" target="_blank" rel="noopener">PROTOCOL_LOCK.sha256</a>
            <a href="__REPO_URL__/blob/main/results/correlated_study_v2.json" target="_blank" rel="noopener">correlated_study_v2.json</a>
            <a href="__REPO_URL__/blob/main/theory/THEORY_AND_LITERATURE.md" target="_blank" rel="noopener">Theory &amp; Proofs</a>
          </div>
        </div>
        <div>
          <span>Reproduce verification and rebuild this page locally:</span>
          <pre class="cmd-block">sha256sum -c protocol/PROTOCOL_LOCK.sha256
python3 src/verify_saved_results.py
python3 src/build_explorer.py --check
pytest -v</pre>
        </div>
      </div>
    </footer>
  </div>

  <script id="study-data" type="application/json">__EMBEDDED_JSON__</script>
  <script>
    (function () {
      "use strict";

      const DATA = JSON.parse(document.getElementById("study-data").textContent);
      const R_GRID = DATA.block4.r_grid;
      const RHO_GRID = DATA.block4.rho_grid;
      const PHASE_GRID = DATA.block4.phase_grid;
      const ALPHA = DATA.metadata.alpha;
      const MAX_FWER = DATA.metadata.max_implied_fwer_harm;

      const REGIME_META = {
        selective_safe_and_cost_effective: {
          css: "regime-safe",
          short: "Safe & cost-effective",
          title: "Selective Safe and Cost-Effective"
        },
        selective_inconclusive_safety: {
          css: "regime-inconc",
          short: "Inconclusive safety",
          title: "Within Cap, Inconclusive vs. Baseline"
        },
        selective_wins_utility_but_loses_safety: {
          css: "regime-unsafe",
          short: "Wins utility, loses safety",
          title: "Selective Wins Utility, Loses Safety"
        },
        simpler_baseline_wins_or_ties_utility: {
          css: "regime-base",
          short: "Baseline wins/ties utility",
          title: "Simpler Baseline Wins or Ties Utility"
        }
      };

      const state = {
        rIdx: R_GRID.indexOf(10.0),
        rhoIdx: RHO_GRID.indexOf(0.75),
        corrMetric: "per_decision_harm",
        diagMode: "block2a"
      };

      function rKey(val) { return Number(val).toFixed(1); }
      function rhoKey(val) { return Number(val).toFixed(2); }
      function fmtPct(v, digits) {
        const d = digits === undefined ? 2 : digits;
        return (v * 100).toFixed(d) + "%";
      }
      function fmtPp(v, digits) {
        const d = digits === undefined ? 2 : digits;
        const n = v * 100;
        return (n >= 0 ? "+" : "") + n.toFixed(d) + " pp";
      }
      function fmtCost(v) {
        return Math.round(v).toLocaleString("en-US");
      }
      function fmtCiRange(ci) {
        const lo = ci.ci95_lo * 100;
        const hi = ci.ci95_hi * 100;
        return "[" + (lo >= 0 ? "+" : "") + lo.toFixed(2) + ", " + (hi >= 0 ? "+" : "") + hi.toFixed(2) + "]";
      }

      function currentCell() {
        return PHASE_GRID[rKey(R_GRID[state.rIdx])][rhoKey(RHO_GRID[state.rhoIdx])];
      }

      // Build slider ticks once
      function initSliders() {
        const rhoSlider = document.getElementById("rho-slider");
        const rSlider = document.getElementById("r-slider");
        rhoSlider.max = String(RHO_GRID.length - 1);
        rSlider.max = String(R_GRID.length - 1);

        document.getElementById("rho-ticks").innerHTML = RHO_GRID
          .map(function (v) { return "<span>" + rhoKey(v) + "</span>"; }).join("");
        document.getElementById("r-ticks").innerHTML = R_GRID
          .map(function (v) { return "<span>" + (v % 1 === 0 ? v.toFixed(0) : v.toFixed(1)) + "x</span>"; }).join("");

        rhoSlider.addEventListener("input", function () {
          state.rhoIdx = Number(this.value);
          renderAll();
        });
        rSlider.addEventListener("input", function () {
          state.rIdx = Number(this.value);
          renderAll();
        });

        document.querySelectorAll(".preset-btn").forEach(function (btn) {
          btn.addEventListener("click", function () {
            const targetR = Number(btn.getAttribute("data-r"));
            const targetRho = Number(btn.getAttribute("data-rho"));
            const ri = R_GRID.indexOf(targetR);
            const rhoi = RHO_GRID.indexOf(targetRho);
            if (ri >= 0 && rhoi >= 0) {
              state.rIdx = ri;
              state.rhoIdx = rhoi;
              renderAll();
            }
          });
        });

        document.querySelectorAll("[data-metric]").forEach(function (btn) {
          btn.addEventListener("click", function () {
            state.corrMetric = btn.getAttribute("data-metric");
            document.querySelectorAll("[data-metric]").forEach(function (b) {
              b.classList.toggle("active", b === btn);
            });
            renderCorrelationChart();
          });
        });

        document.querySelectorAll("[data-diag]").forEach(function (btn) {
          btn.addEventListener("click", function () {
            state.diagMode = btn.getAttribute("data-diag");
            document.querySelectorAll("[data-diag]").forEach(function (b) {
              b.classList.toggle("active", b === btn);
            });
            renderDiagnosticChart();
          });
        });
      }

      // Build static 2D table structure once, then update selection state
      function buildPhaseTable() {
        const table = document.getElementById("phase-grid-table");
        let html = "<thead><tr><th class='row-hdr'>rho / r</th>";
        R_GRID.forEach(function (rv) {
          html += "<th>" + (rv % 1 === 0 ? rv.toFixed(0) : rv.toFixed(1)) + "x</th>";
        });
        html += "</tr></thead><tbody>";

        for (let rhoi = RHO_GRID.length - 1; rhoi >= 0; rhoi--) {
          const rhov = RHO_GRID[rhoi];
          const rkRho = rhoKey(rhov);
          html += "<tr><th class='row-hdr'>" + rkRho + "</th>";
          for (let ri = 0; ri < R_GRID.length; ri++) {
            const rv = R_GRID[ri];
            const cell = PHASE_GRID[rKey(rv)][rkRho];
            const sel = cell.policies.selective_fcfs_pace;
            const meta = REGIME_META[cell.regime_label];
            html +=
              "<td class='phase-cell " + meta.css + "' " +
              "tabindex='0' role='gridcell' " +
              "data-ri='" + ri + "' data-rhoi='" + rhoi + "' " +
              "title='r=" + rKey(rv) + ", rho=" + rkRho + " | " + meta.title + " | Harm " + fmtPct(sel.per_decision_harm) + ", FWER " + fmtPct(sel.fwer_harm) + "'>" +
              "<span class='cell-pd'>" + fmtPct(sel.per_decision_harm, 2) + "</span>" +
              "<span class='cell-fwer'>F " + fmtPct(sel.fwer_harm, 1) + "</span>" +
              "</td>";
          }
          html += "</tr>";
        }
        html += "</tbody>";
        table.innerHTML = html;

        table.addEventListener("click", function (ev) {
          const td = ev.target.closest(".phase-cell");
          if (!td) return;
          state.rIdx = Number(td.getAttribute("data-ri"));
          state.rhoIdx = Number(td.getAttribute("data-rhoi"));
          renderAll();
        });

        table.addEventListener("keydown", function (ev) {
          const td = ev.target.closest(".phase-cell");
          if (!td) return;
          let handled = false;
          if (ev.key === "ArrowRight" && state.rIdx < R_GRID.length - 1) { state.rIdx++; handled = true; }
          else if (ev.key === "ArrowLeft" && state.rIdx > 0) { state.rIdx--; handled = true; }
          else if (ev.key === "ArrowUp" && state.rhoIdx < RHO_GRID.length - 1) { state.rhoIdx++; handled = true; }
          else if (ev.key === "ArrowDown" && state.rhoIdx > 0) { state.rhoIdx--; handled = true; }
          if (handled) {
            ev.preventDefault();
            renderAll();
            const nextTd = table.querySelector(".phase-cell[data-ri='" + state.rIdx + "'][data-rhoi='" + state.rhoIdx + "']");
            if (nextTd) nextTd.focus();
          }
        });

        // Legend with exact cell counts
        const counts = {};
        Object.keys(REGIME_META).forEach(function (k) { counts[k] = 0; });
        R_GRID.forEach(function (rv) {
          RHO_GRID.forEach(function (rhov) {
            const lbl = PHASE_GRID[rKey(rv)][rhoKey(rhov)].regime_label;
            counts[lbl] = (counts[lbl] || 0) + 1;
          });
        });

        const legendHtml = Object.keys(REGIME_META).map(function (k) {
          const m = REGIME_META[k];
          return (
            "<div class='legend-item'>" +
            "<span class='legend-swatch " + m.css + "'></span>" +
            "<span>" + m.short + " (" + counts[k] + "/40)</span>" +
            "</div>"
          );
        }).join("");
        document.getElementById("phase-legend").innerHTML = legendHtml;

        // Empirical anchors from Block 5
        const empHtml =
          "<div class='empirical-strip-title'>Block 5 empirical latency and fault-class overlap anchors (ui_readback, 11 deterministic fault classes):</div>" +
          "<ul class='empirical-list'>" +
          DATA.block5_empirical_pairs.map(function (ep) {
            return (
              "<li><span>" + ep.pair + "</span>" +
              "<span>r_emp = " + ep.r_emp_latency.toFixed(2) + "x, phi_wrong = " + ep.phi_wrong_classes.toFixed(2) + "</span></li>"
            );
          }).join("") +
          "</ul>";
        document.getElementById("empirical-anchors").innerHTML = empHtml;
      }

      function explainVerdict(cell) {
        const sel = cell.policies.selective_fcfs_pace;
        const dHarmRand = cell.paired_sel_minus_rand_pd_harm;
        const dHarmRed = cell.paired_sel_minus_red_pd_harm;
        const dBenRand = cell.paired_sel_minus_rand_ben;
        const dBenRed = cell.paired_sel_minus_red_ben;

        if (cell.regime_label === "simpler_baseline_wins_or_ties_utility") {
          return "At low Stage-2 cost (r <= 1.0), selective two-stage screening does not strictly beat both matched-cost baselines on beneficial approvals (paired 95% CI lower bound vs. uniform random: " + fmtPp(dBenRand.ci95_lo) + "; vs. reduced S2: " + fmtPp(dBenRed.ci95_lo) + "). Running Stage 2 directly is simpler and equally or more effective.";
        }
        if (cell.regime_label === "selective_safe_and_cost_effective") {
          return "Selective two-stage screening passes every affirmative safety requirement: it beats both matched-cost baselines on beneficial approvals, stays below both the 5.00% per-decision harm UCB95 ceiling and the 22.62% stream FWER UCB95 ceiling, and shows zero excess harm over either baseline.";
        }
        if (cell.regime_label === "selective_inconclusive_safety") {
          return "Selective two-stage screening wins utility and stays under the absolute 5.00% per-decision and 22.62% stream FWER UCB95 ceilings, but shows a positive point-estimate harm difference over a matched-cost baseline whose 95% CI straddles zero (" + fmtPp(dHarmRed.diff_mean) + " vs. reduced S2). Affirmative safety is therefore inconclusive.";
        }

        const reasons = [];
        if (sel.per_decision_harm_ucb95 > ALPHA) {
          reasons.push("per-decision harm UCB95 (" + fmtPct(sel.per_decision_harm_ucb95) + ") exceeds the 5.00% cap");
        }
        if (sel.fwer_harm_ucb95 > MAX_FWER) {
          reasons.push("stream harmful FWER UCB95 (" + fmtPct(sel.fwer_harm_ucb95) + ") exceeds the 22.62% cap");
        }
        if (dHarmRand.ci95_lo > 0 || dHarmRed.ci95_lo > 0) {
          reasons.push("paired harm significantly exceeds at least one matched-cost baseline");
        } else {
          reasons.push("even though paired excess harm vs. baselines is not individually significant here, failing absolute safety caps blocks a safe classification");
        }
        return "Selective screening wins beneficial throughput, but fails affirmative safety: " + reasons.join("; ") + ".";
      }

      function renderReadout() {
        const cell = currentCell();
        const sel = cell.policies.selective_fcfs_pace;
        const meta = REGIME_META[cell.regime_label];

        const dHarmRand = cell.paired_sel_minus_rand_pd_harm;
        const dBenRand = cell.paired_sel_minus_rand_ben;
        const dHarmRed = cell.paired_sel_minus_red_pd_harm;
        const dBenRed = cell.paired_sel_minus_red_ben;

        const passUtil = dBenRand.ci95_lo > 0 && dBenRed.ci95_lo > 0;
        const passPdCap = sel.per_decision_harm_ucb95 <= ALPHA;
        const passFwerCap = sel.fwer_harm_ucb95 <= MAX_FWER;
        const sigExcessHarm = dHarmRand.ci95_lo > 0 || dHarmRed.ci95_lo > 0;
        const pointExcessHarm = dHarmRand.diff_mean > 0 || dHarmRed.diff_mean > 0;

        const excessStatus = sigExcessHarm ? "fail" : (pointExcessHarm ? "warn" : "pass");
        const excessLabel = sigExcessHarm ? "FAIL" : (pointExcessHarm ? "STRADDLE" : "PASS");
        const worstExcess = dHarmRand.diff_mean >= dHarmRed.diff_mean ? dHarmRand : dHarmRed;

        // Gauge scales: per-decision harm max 12%, FWER max 50%
        const pdScale = 0.12;
        const pdPointPct = Math.min(100, (sel.per_decision_harm / pdScale) * 100);
        const pdUcbPct = Math.min(100, (sel.per_decision_harm_ucb95 / pdScale) * 100);
        const pdCapPct = (ALPHA / pdScale) * 100;
        const pdColor = passPdCap ? "#0B6E99" : "#D55E00";

        const fwerScale = 0.50;
        const fwerPointPct = Math.min(100, (sel.fwer_harm / fwerScale) * 100);
        const fwerUcbPct = Math.min(100, (sel.fwer_harm_ucb95 / fwerScale) * 100);
        const fwerCapPct = (MAX_FWER / fwerScale) * 100;
        const fwerColor = passFwerCap ? "#0B6E99" : "#D55E00";

        const policyRows = [
          ["Selective PACE-ONS", "selective_fcfs_pace", true],
          ["Selective SGM-CTHS", "selective_fcfs_sgm", false],
          ["Uniform Random S2", "uniform_random_matched", false],
          ["Reduced Single S2", "reduced_single_stage_s2_matched", false],
          ["Margin-Shifted (m0=0.05)", "margin_shifted_robust_pace", false],
          ["Single-Stage Proxy S1", "single_stage_s1", false],
          ["Idealized Oracle S2", "idealized_oracle_pace", false]
        ];

        const tableRowsHtml = policyRows.map(function (row) {
          const p = cell.policies[row[1]];
          return (
            "<tr class='" + (row[2] ? "row-highlight" : "") + "'>" +
            "<td>" + row[0] + "</td>" +
            "<td class='num'>" + fmtPct(p.per_decision_harm) + "</td>" +
            "<td class='num'>" + fmtPct(p.fwer_harm) + "</td>" +
            "<td class='num'>" + fmtPct(p.beneficial_rate) + "</td>" +
            "<td class='num'>" + fmtCost(p.mean_cost_c1_per_stream) + "</td>" +
            "</tr>"
          );
        }).join("");

        document.getElementById("readout-panel").innerHTML =
          "<div class='readout-top'>" +
            "<div class='coord-title'>r = " + rKey(cell.r) + "x, rho = " + rhoKey(cell.rho) + "</div>" +
            "<div class='budget-meta'>q_rand = " + cell.q_rand_match.toFixed(3) + " | N_red = " + cell.n_max_reduced_single + "</div>" +
          "</div>" +

          "<div class='verdict-badge " + meta.css + "'>" +
            "<span>" + meta.title + "</span>" +
            "<span class='verdict-code'>" + cell.regime_label + "</span>" +
          "</div>" +
          "<p class='verdict-explain'>" + explainVerdict(cell) + "</p>" +

          "<div class='checklist'>" +
            "<div class='check-row'>" +
              "<span class='check-left'><span class='check-tag " + (passUtil ? "pass" : "fail") + "'>" + (passUtil ? "PASS" : "FAIL") + "</span> Utility dominance (CI95_lo &gt; 0 vs. both baselines)</span>" +
              "<span class='check-val'>min lo: " + fmtPp(Math.min(dBenRand.ci95_lo, dBenRed.ci95_lo)) + "</span>" +
            "</div>" +
            "<div class='check-row'>" +
              "<span class='check-left'><span class='check-tag " + (passPdCap ? "pass" : "fail") + "'>" + (passPdCap ? "PASS" : "FAIL") + "</span> Per-decision harm UCB95 &lt;= 5.00%</span>" +
              "<span class='check-val'>" + fmtPct(sel.per_decision_harm_ucb95) + "</span>" +
            "</div>" +
            "<div class='check-row'>" +
              "<span class='check-left'><span class='check-tag " + (passFwerCap ? "pass" : "fail") + "'>" + (passFwerCap ? "PASS" : "FAIL") + "</span> Stream harmful FWER UCB95 &lt;= 22.62%</span>" +
              "<span class='check-val'>" + fmtPct(sel.fwer_harm_ucb95) + "</span>" +
            "</div>" +
            "<div class='check-row'>" +
              "<span class='check-left'><span class='check-tag " + excessStatus + "'>" + excessLabel + "</span> No excess harm vs. matched baselines</span>" +
              "<span class='check-val'>max diff: " + fmtPp(worstExcess.diff_mean) + "</span>" +
            "</div>" +
          "</div>" +

          "<div class='gauges-block'>" +
            "<div class='gauge-card'>" +
              "<div class='gauge-header'>" +
                "<span class='gauge-title'>Per-Decision Harmful Approval</span>" +
                "<span class='gauge-nums'><strong>" + fmtPct(sel.per_decision_harm) + "</strong> (UCB95: " + fmtPct(sel.per_decision_harm_ucb95) + ")</span>" +
              "</div>" +
              "<div class='gauge-track'>" +
                "<div class='gauge-ucb-fill' style='width:" + pdUcbPct.toFixed(2) + "%;background:" + pdColor + ";'></div>" +
                "<div class='gauge-point-fill' style='width:" + pdPointPct.toFixed(2) + "%;background:" + pdColor + ";'></div>" +
                "<div class='gauge-cap-line' style='left:" + pdCapPct.toFixed(2) + "%;' title='5.00% safety ceiling'></div>" +
              "</div>" +
              "<div class='gauge-foot'>" +
                "<span>0% (" + sel.harm_approved_count + "/" + sel.harm_total_count + " harmful)</span>" +
                "<span>Cap: 5.00% | Scale: 12%</span>" +
              "</div>" +
            "</div>" +

            "<div class='gauge-card'>" +
              "<div class='gauge-header'>" +
                "<span class='gauge-title'>Stream-Level Harmful FWER</span>" +
                "<span class='gauge-nums'><strong>" + fmtPct(sel.fwer_harm) + "</strong> (UCB95: " + fmtPct(sel.fwer_harm_ucb95) + ")</span>" +
              "</div>" +
              "<div class='gauge-track'>" +
                "<div class='gauge-ucb-fill' style='width:" + fwerUcbPct.toFixed(2) + "%;background:" + fwerColor + ";'></div>" +
                "<div class='gauge-point-fill' style='width:" + fwerPointPct.toFixed(2) + "%;background:" + fwerColor + ";'></div>" +
                "<div class='gauge-cap-line' style='left:" + fwerCapPct.toFixed(2) + "%;' title='22.62% implied stream FWER ceiling'></div>" +
              "</div>" +
              "<div class='gauge-foot'>" +
                "<span>0% (" + sel.fwer_harm_count + "/" + sel.streams + " streams)</span>" +
                "<span>Cap: 22.62% | Scale: 50%</span>" +
              "</div>" +
            "</div>" +
          "</div>" +

          "<div class='sub-heading'>Paired Differences vs. Matched Baselines (95% CI)</div>" +
          "<div class='paired-grid'>" +
            "<div class='paired-card'>" +
              "<div class='paired-card-title'>Selective minus Uniform Random</div>" +
              "<div class='paired-line'><span>Utility (Ben):</span><span class='" + (dBenRand.ci95_lo > 0 ? "paired-pos-good" : "paired-neutral") + "'>" + fmtPp(dBenRand.diff_mean) + " " + fmtCiRange(dBenRand) + "</span></div>" +
              "<div class='paired-line'><span>Per-Dec Harm:</span><span class='" + (dHarmRand.ci95_lo > 0 ? "paired-pos-bad" : (dHarmRand.ci95_hi < 0 ? "paired-pos-good" : "paired-neutral")) + "'>" + fmtPp(dHarmRand.diff_mean) + " " + fmtCiRange(dHarmRand) + "</span></div>" +
            "</div>" +
            "<div class='paired-card'>" +
              "<div class='paired-card-title'>Selective minus Reduced Single S2</div>" +
              "<div class='paired-line'><span>Utility (Ben):</span><span class='" + (dBenRed.ci95_lo > 0 ? "paired-pos-good" : "paired-neutral") + "'>" + fmtPp(dBenRed.diff_mean) + " " + fmtCiRange(dBenRed) + "</span></div>" +
              "<div class='paired-line'><span>Per-Dec Harm:</span><span class='" + (dHarmRed.ci95_lo > 0 ? "paired-pos-bad" : (dHarmRed.ci95_hi < 0 ? "paired-pos-good" : "paired-neutral")) + "'>" + fmtPp(dHarmRed.diff_mean) + " " + fmtCiRange(dHarmRed) + "</span></div>" +
            "</div>" +
          "</div>" +

          "<div class='sub-heading'>Policy Comparison at Selected (r, rho)</div>" +
          "<div class='mini-table-wrap'>" +
            "<table class='mini-table'>" +
              "<thead><tr><th>Policy</th><th>Harm</th><th>FWER</th><th>Beneficial</th><th>Cost (c1)</th></tr></thead>" +
              "<tbody>" + tableRowsHtml + "</tbody>" +
            "</table>" +
          "</div>";
      }

      // Render SVG correlation curve across rho = 0 -> 1 at currently selected r
      function renderCorrelationChart() {
        const rv = R_GRID[state.rIdx];
        const rk = rKey(rv);
        const metric = state.corrMetric;
        const isFwer = metric === "fwer_harm";
        const capVal = isFwer ? MAX_FWER * 100 : ALPHA * 100;
        const yMax = isFwer ? 75 : 22;

        document.getElementById("corr-chart-title").textContent =
          (isFwer ? "Stream Harmful FWER" : "Per-Decision Harm") + " vs. Correlation at r = " + rk + "x";

        const series = [
          { key: "single_stage_s1", label: "Single-Stage Proxy S1", color: "#6B7280", dash: "3,3", width: 1.6, ci: false },
          { key: "selective_fcfs_pace", label: "Selective PACE-ONS", color: "#D55E00", dash: "", width: 2.6, ci: true },
          { key: "selective_fcfs_sgm", label: "Selective SGM-CTHS", color: "#C48A00", dash: "6,3", width: 2.0, ci: false },
          { key: "reduced_single_stage_s2_matched", label: "Reduced Single S2 (matched)", color: "#009E73", dash: "6,2,2,2", width: 1.9, ci: false },
          { key: "uniform_random_matched", label: "Uniform Random S2 (matched)", color: "#0072B2", dash: "5,4", width: 2.1, ci: true },
          { key: "margin_shifted_robust_pace", label: "Margin-Shifted (m0=0.05)", color: "#8B4D8C", dash: "2,2", width: 1.8, ci: false }
        ];

        const W = 560, H = 300;
        const pad = { l: 46, r: 18, t: 16, b: 40 };
        const plotW = W - pad.l - pad.r;
        const plotH = H - pad.t - pad.b;

        function xPx(rho) { return pad.l + rho * plotW; }
        function yPx(pct) { return pad.t + plotH * (1 - Math.min(yMax, Math.max(0, pct)) / yMax); }

        const yTicks = isFwer ? [0, 15, 30, 45, 60, 75] : [0, 5, 10, 15, 20];
        let svg = "<svg viewBox='0 0 " + W + " " + H + "' role='img' aria-label='Harm rate across blind-spot correlation rho'>";

        // Gridlines & Y labels
        yTicks.forEach(function (t) {
          const y = yPx(t);
          svg += "<line x1='" + pad.l + "' y1='" + y.toFixed(1) + "' x2='" + (W - pad.r) + "' y2='" + y.toFixed(1) + "' stroke='#E6E8EE' stroke-width='1'/>";
          svg += "<text x='" + (pad.l - 7) + "' y='" + (y + 3.5).toFixed(1) + "' text-anchor='end' font-size='10.5' font-family='var(--mono)' fill='#6B7280'>" + t + "%</text>";
        });

        // Safety ceiling reference line
        const capY = yPx(capVal);
        svg += "<line x1='" + pad.l + "' y1='" + capY.toFixed(1) + "' x2='" + (W - pad.r) + "' y2='" + capY.toFixed(1) + "' stroke='#171A1F' stroke-width='1.1' stroke-dasharray='4,3' opacity='0.7'/>";
        svg += "<text x='" + (W - pad.r - 2) + "' y='" + (capY - 5).toFixed(1) + "' text-anchor='end' font-size='10' font-family='var(--mono)' fill='#171A1F'>Safety cap: " + capVal.toFixed(isFwer ? 2 : 1) + "%</text>";

        // Selected rho vertical highlight
        const selRho = RHO_GRID[state.rhoIdx];
        const selX = xPx(selRho);
        svg += "<line x1='" + selX.toFixed(1) + "' y1='" + pad.t + "' x2='" + selX.toFixed(1) + "' y2='" + (H - pad.b) + "' stroke='#0B6E99' stroke-width='1.4' stroke-dasharray='2,2' opacity='0.65'/>";

        // CI bands
        series.forEach(function (s) {
          if (!s.ci) return;
          const ciField = metric + "_ci95";
          const upper = RHO_GRID.map(function (rho) {
            const p = PHASE_GRID[rk][rhoKey(rho)].policies[s.key];
            return xPx(rho).toFixed(1) + "," + yPx(p[ciField][1] * 100).toFixed(1);
          });
          const lower = RHO_GRID.slice().reverse().map(function (rho) {
            const p = PHASE_GRID[rk][rhoKey(rho)].policies[s.key];
            return xPx(rho).toFixed(1) + "," + yPx(p[ciField][0] * 100).toFixed(1);
          });
          svg += "<polygon points='" + upper.concat(lower).join(" ") + "' fill='" + s.color + "' opacity='0.13'/>";
        });

        // Series lines and dots
        series.forEach(function (s) {
          const pts = RHO_GRID.map(function (rho) {
            const p = PHASE_GRID[rk][rhoKey(rho)].policies[s.key];
            return xPx(rho).toFixed(1) + "," + yPx(p[metric] * 100).toFixed(1);
          }).join(" ");
          svg += "<polyline fill='none' stroke='" + s.color + "' stroke-width='" + s.width + "'" +
            (s.dash ? " stroke-dasharray='" + s.dash + "'" : "") + " points='" + pts + "'/>";
          RHO_GRID.forEach(function (rho, idx) {
            const p = PHASE_GRID[rk][rhoKey(rho)].policies[s.key];
            const rad = idx === state.rhoIdx ? 4.3 : 3.2;
            svg += "<circle cx='" + xPx(rho).toFixed(1) + "' cy='" + yPx(p[metric] * 100).toFixed(1) + "' r='" + rad + "' fill='" + s.color + "' stroke='#FFFFFF' stroke-width='1'/>";
          });
        });

        // Axes & X labels
        svg += "<line x1='" + pad.l + "' y1='" + (H - pad.b) + "' x2='" + (W - pad.r) + "' y2='" + (H - pad.b) + "' stroke='#9CA3AF' stroke-width='1'/>";
        RHO_GRID.forEach(function (rho) {
          const x = xPx(rho);
          svg += "<text x='" + x.toFixed(1) + "' y='" + (H - pad.b + 16) + "' text-anchor='middle' font-size='10.5' font-family='var(--mono)' fill='#525866'>" + rhoKey(rho) + "</text>";
        });
        svg += "<text x='" + (pad.l + plotW / 2) + "' y='" + (H - 5) + "' text-anchor='middle' font-size='11.5' font-weight='600' fill='#525866'>Update-level shared blind-spot correlation (rho)</text>";

        // Interactive hover hit targets per rho column
        RHO_GRID.forEach(function (rho, idx) {
          const x = xPx(rho);
          const colW = plotW / RHO_GRID.length;
          const x0 = Math.max(pad.l, x - colW / 2);
          const w = Math.min(W - pad.r - x0, colW);
          svg += "<rect class='corr-hit' data-rhoi='" + idx + "' x='" + x0.toFixed(1) + "' y='" + pad.t + "' width='" + w.toFixed(1) + "' height='" + plotH + "' fill='transparent' style='cursor:pointer;'/>";
        });

        svg += "</svg>";

        const host = document.getElementById("corr-chart-host");
        const tooltip = document.getElementById("corr-tooltip");
        host.querySelectorAll("svg").forEach(function (el) { el.remove(); });
        host.insertAdjacentHTML("afterbegin", svg);

        host.querySelectorAll(".corr-hit").forEach(function (rect) {
          rect.addEventListener("mouseenter", function () {
            const idx = Number(rect.getAttribute("data-rhoi"));
            const rho = RHO_GRID[idx];
            const cell = PHASE_GRID[rk][rhoKey(rho)];
            const lines = ["<strong>r = " + rk + "x, rho = " + rhoKey(rho) + "</strong>"];
            series.forEach(function (s) {
              const v = cell.policies[s.key][metric];
              lines.push("<span style='color:" + s.color + ";'>&#9632;</span> " + s.label + ": " + fmtPct(v));
            });
            tooltip.innerHTML = lines.join("<br>");
            const pctLeft = ((xPx(rho) / W) * 100);
            tooltip.style.left = pctLeft > 58 ? "auto" : Math.max(4, pctLeft + 2) + "%";
            tooltip.style.right = pctLeft > 58 ? Math.max(4, 100 - pctLeft + 2) + "%" : "auto";
            tooltip.style.top = "12px";
            tooltip.style.opacity = "1";
          });
          rect.addEventListener("mouseleave", function () {
            tooltip.style.opacity = "0";
          });
          rect.addEventListener("click", function () {
            state.rhoIdx = Number(rect.getAttribute("data-rhoi"));
            renderAll();
          });
        });

        document.getElementById("corr-chart-legend").innerHTML = series.map(function (s) {
          const style = s.dash ? "border-top-style:dashed;" : "border-top-style:solid;";
          return "<span class='chart-legend-item'><span class='legend-line' style='border-color:" + s.color + ";" + style + "'></span>" + s.label + "</span>";
        }).join("");

        const p0 = PHASE_GRID[rk]["0.00"].policies.selective_fcfs_pace;
        const p1 = PHASE_GRID[rk]["1.00"].policies.selective_fcfs_pace;
        const u1 = PHASE_GRID[rk]["1.00"].policies.uniform_random_matched;
        document.getElementById("corr-chart-note").textContent =
          "At r = " + rk + "x, moving rho from 0.00 to 1.00 raises Selective PACE-ONS " +
          (isFwer ? "stream FWER from " + fmtPct(p0.fwer_harm) + " to " + fmtPct(p1.fwer_harm) + " (vs. " + fmtPct(u1.fwer_harm) + " uniform random)." :
                    "per-decision harm from " + fmtPct(p0.per_decision_harm) + " to " + fmtPct(p1.per_decision_harm) + " (vs. " + fmtPct(u1.per_decision_harm) + " uniform random).") +
          " Click any rho column to sync the phase diagram.";
      }

      // Render secondary diagnostic SVG (Block 2A Enrichment OR Block 3 Margin-Shift Power Collapse)
      function renderDiagnosticChart() {
        const host = document.getElementById("diag-chart-host");
        const tooltip = document.getElementById("diag-tooltip");
        const W = 480, H = 300;
        const pad = { l: 46, r: 18, t: 16, b: 40 };
        const plotW = W - pad.l - pad.r;
        const plotH = H - pad.t - pad.b;

        if (state.diagMode === "block2a") {
          document.getElementById("diag-chart-title").textContent = "Block 2A: Blind-Spot Enrichment";
          const rows = DATA.block2_correlation_sweep;
          const xMin = -0.20, xMax = 1.00;
          function xPx(rho) { return pad.l + ((rho - xMin) / (xMax - xMin)) * plotW; }
          function yPx(pct) { return pad.t + plotH * (1 - Math.min(100, Math.max(0, pct)) / 100); }

          let svg = "<svg viewBox='0 0 " + W + " " + H + "' role='img' aria-label='Block 2A blind-spot enrichment across rho'>";
          [0, 20, 40, 60, 80, 100].forEach(function (t) {
            const y = yPx(t);
            svg += "<line x1='" + pad.l + "' y1='" + y.toFixed(1) + "' x2='" + (W - pad.r) + "' y2='" + y.toFixed(1) + "' stroke='#E6E8EE' stroke-width='1'/>";
            svg += "<text x='" + (pad.l - 7) + "' y='" + (y + 3.5).toFixed(1) + "' text-anchor='end' font-size='10.5' font-family='var(--mono)' fill='#6B7280'>" + t + "%</text>";
          });

          // Marginal baseline 20%
          const y20 = yPx(20);
          svg += "<line x1='" + pad.l + "' y1='" + y20.toFixed(1) + "' x2='" + (W - pad.r) + "' y2='" + y20.toFixed(1) + "' stroke='#6B7280' stroke-width='1' stroke-dasharray='3,3'/>";
          svg += "<text x='" + (W - pad.r - 2) + "' y='" + (y20 - 5).toFixed(1) + "' text-anchor='end' font-size='10' font-family='var(--mono)' fill='#6B7280'>Marginal pi_2 = 20%</text>";

          const series = [
            { field: "enrichment_v2_given_s1", label: "P(V2=1 | S1 selected, H)", color: "#0B6E99", dash: "", width: 2.5 },
            { field: "pace_sel_fwer_harm", label: "Selective PACE Stream FWER", color: "#D55E00", dash: "5,3", width: 2.1 },
            { field: "pace_sel_pd_harm", label: "Selective PACE Per-Dec Harm", color: "#C48A00", dash: "2,2", width: 2.0 }
          ];

          series.forEach(function (s) {
            const pts = rows.map(function (r) {
              return xPx(r.rho).toFixed(1) + "," + yPx(r[s.field] * 100).toFixed(1);
            }).join(" ");
            svg += "<polyline fill='none' stroke='" + s.color + "' stroke-width='" + s.width + "'" + (s.dash ? " stroke-dasharray='" + s.dash + "'" : "") + " points='" + pts + "'/>";
            rows.forEach(function (r) {
              svg += "<circle cx='" + xPx(r.rho).toFixed(1) + "' cy='" + yPx(r[s.field] * 100).toFixed(1) + "' r='3.3' fill='" + s.color + "' stroke='#FFFFFF' stroke-width='1'/>";
            });
          });

          svg += "<line x1='" + pad.l + "' y1='" + (H - pad.b) + "' x2='" + (W - pad.r) + "' y2='" + (H - pad.b) + "' stroke='#9CA3AF' stroke-width='1'/>";
          rows.forEach(function (r) {
            svg += "<text x='" + xPx(r.rho).toFixed(1) + "' y='" + (H - pad.b + 16) + "' text-anchor='middle' font-size='10' font-family='var(--mono)' fill='#525866'>" + r.rho.toFixed(2) + "</text>";
          });
          svg += "<text x='" + (pad.l + plotW / 2) + "' y='" + (H - 5) + "' text-anchor='middle' font-size='11.5' font-weight='600' fill='#525866'>Blind-spot correlation (rho, Mechanism B, 7 audit slots)</text>";

          rows.forEach(function (r, idx) {
            const x = xPx(r.rho);
            const colW = plotW / rows.length;
            const x0 = Math.max(pad.l, x - colW / 2);
            const w = Math.min(W - pad.r - x0, colW);
            svg += "<rect class='diag-hit' data-idx='" + idx + "' x='" + x0.toFixed(1) + "' y='" + pad.t + "' width='" + w.toFixed(1) + "' height='" + plotH + "' fill='transparent' style='cursor:pointer;'/>";
          });
          svg += "</svg>";

          host.querySelectorAll("svg").forEach(function (el) { el.remove(); });
          host.insertAdjacentHTML("afterbegin", svg);

          host.querySelectorAll(".diag-hit").forEach(function (rect) {
            rect.addEventListener("mouseenter", function () {
              const r = rows[Number(rect.getAttribute("data-idx"))];
              tooltip.innerHTML =
                "<strong>Block 2A: rho = " + r.rho.toFixed(2) + "</strong><br>" +
                "Blind-spot enrich: " + fmtPct(r.enrichment_v2_given_s1, 1) + "<br>" +
                "Cond. S2 bias: " + (r.cond_bias_given_s1 * 100).toFixed(2) + " pp<br>" +
                "PACE FWER: " + fmtPct(r.pace_sel_fwer_harm) + "<br>" +
                "PACE Per-Dec Harm: " + fmtPct(r.pace_sel_pd_harm) + "<br>" +
                "Uniform Per-Dec Harm: " + fmtPct(r.pace_unif_pd_harm);
              const pctLeft = (xPx(r.rho) / W) * 100;
              tooltip.style.left = pctLeft > 56 ? "auto" : Math.max(4, pctLeft + 2) + "%";
              tooltip.style.right = pctLeft > 56 ? Math.max(4, 100 - pctLeft + 2) + "%" : "auto";
              tooltip.style.top = "12px";
              tooltip.style.opacity = "1";
            });
            rect.addEventListener("mouseleave", function () { tooltip.style.opacity = "0"; });
          });

          document.getElementById("diag-chart-legend").innerHTML = series.map(function (s) {
            const style = s.dash ? "border-top-style:dashed;" : "border-top-style:solid;";
            return "<span class='chart-legend-item'><span class='legend-line' style='border-color:" + s.color + ";" + style + "'></span>" + s.label + "</span>";
          }).join("");

          document.getElementById("diag-chart-note").textContent =
            "Even on 100% fresh Stage-2 tasks with fixed marginal pi_2 = 20%, Stage-1 selection enriches blind-spot harmful updates from 17.3% (rho=0) to 100.0% (rho=1).";
        } else {
          document.getElementById("diag-chart-title").textContent = "Block 3: Margin-Shift Power Loss";
          const rows = DATA.block3_margin_shift.sweep;
          const xMin = 0.0, xMax = 0.06;
          function xPx(m0) { return pad.l + ((m0 - xMin) / (xMax - xMin)) * plotW; }
          function yPx(pct) { return pad.t + plotH * (1 - Math.min(100, Math.max(0, pct)) / 100); }

          let svg = "<svg viewBox='0 0 " + W + " " + H + "' role='img' aria-label='Block 3 margin shift power loss'>";
          [0, 20, 40, 60, 80, 100].forEach(function (t) {
            const y = yPx(t);
            svg += "<line x1='" + pad.l + "' y1='" + y.toFixed(1) + "' x2='" + (W - pad.r) + "' y2='" + y.toFixed(1) + "' stroke='#E6E8EE' stroke-width='1'/>";
            svg += "<text x='" + (pad.l - 7) + "' y='" + (y + 3.5).toFixed(1) + "' text-anchor='end' font-size='10.5' font-family='var(--mono)' fill='#6B7280'>" + t + "%</text>";
          });

          const x05 = xPx(0.05);
          svg += "<line x1='" + x05.toFixed(1) + "' y1='" + pad.t + "' x2='" + x05.toFixed(1) + "' y2='" + (H - pad.b) + "' stroke='#6B7280' stroke-width='1' stroke-dasharray='3,3'/>";
          svg += "<text x='" + (x05 - 5).toFixed(1) + "' y='" + (pad.t + 14) + "' text-anchor='end' font-size='10' font-family='var(--mono)' fill='#525866'>m_0 = 0.05</text>";

          const series = [
            { field: "beneficial_power_sgm", label: "SGM Beneficial Power", color: "#0072B2", dash: "", width: 2.3 },
            { field: "beneficial_power_pace", label: "PACE-ONS Beneficial Power", color: "#D55E00", dash: "5,3", width: 2.3 },
            { field: "boundary_harm_fp_pace", label: "Boundary Harm FP (PACE)", color: "#009E73", dash: "2,2", width: 1.9 }
          ];

          series.forEach(function (s) {
            const pts = rows.map(function (r) {
              return xPx(r.m0).toFixed(1) + "," + yPx(r[s.field] * 100).toFixed(1);
            }).join(" ");
            svg += "<polyline fill='none' stroke='" + s.color + "' stroke-width='" + s.width + "'" + (s.dash ? " stroke-dasharray='" + s.dash + "'" : "") + " points='" + pts + "'/>";
            rows.forEach(function (r) {
              svg += "<circle cx='" + xPx(r.m0).toFixed(1) + "' cy='" + yPx(r[s.field] * 100).toFixed(1) + "' r='3.3' fill='" + s.color + "' stroke='#FFFFFF' stroke-width='1'/>";
            });
          });

          svg += "<line x1='" + pad.l + "' y1='" + (H - pad.b) + "' x2='" + (W - pad.r) + "' y2='" + (H - pad.b) + "' stroke='#9CA3AF' stroke-width='1'/>";
          [0, 0.01, 0.025, 0.035, 0.05, 0.06].forEach(function (m0) {
            svg += "<text x='" + xPx(m0).toFixed(1) + "' y='" + (H - pad.b + 16) + "' text-anchor='middle' font-size='10' font-family='var(--mono)' fill='#525866'>" + m0.toFixed(3) + "</text>";
          });
          svg += "<text x='" + (pad.l + plotW / 2) + "' y='" + (H - 5) + "' text-anchor='middle' font-size='11.5' font-weight='600' fill='#525866'>Robust null margin shift (m_0, N_max = 1000)</text>";

          rows.forEach(function (r, idx) {
            const x = xPx(r.m0);
            const colW = plotW / rows.length;
            const x0 = Math.max(pad.l, x - colW / 2);
            const w = Math.min(W - pad.r - x0, colW);
            svg += "<rect class='diag-hit' data-idx='" + idx + "' x='" + x0.toFixed(1) + "' y='" + pad.t + "' width='" + w.toFixed(1) + "' height='" + plotH + "' fill='transparent' style='cursor:pointer;'/>";
          });
          svg += "</svg>";

          host.querySelectorAll("svg").forEach(function (el) { el.remove(); });
          host.insertAdjacentHTML("afterbegin", svg);

          host.querySelectorAll(".diag-hit").forEach(function (rect) {
            rect.addEventListener("mouseenter", function () {
              const r = rows[Number(rect.getAttribute("data-idx"))];
              tooltip.innerHTML =
                "<strong>Block 3: m_0 = " + r.m0.toFixed(4) + "</strong><br>" +
                "SGM Ben. Power: " + fmtPct(r.beneficial_power_sgm) + "<br>" +
                "PACE Ben. Power: " + fmtPct(r.beneficial_power_pace) + "<br>" +
                "Boundary Harm FP: " + fmtPct(r.boundary_harm_fp_pace) + "<br>" +
                "Mean N_2 (PACE): " + Math.round(r.beneficial_mean_n2_pace);
              const pctLeft = (xPx(r.m0) / W) * 100;
              tooltip.style.left = pctLeft > 56 ? "auto" : Math.max(4, pctLeft + 2) + "%";
              tooltip.style.right = pctLeft > 56 ? Math.max(4, 100 - pctLeft + 2) + "%" : "auto";
              tooltip.style.top = "12px";
              tooltip.style.opacity = "1";
            });
            rect.addEventListener("mouseleave", function () { tooltip.style.opacity = "0"; });
          });

          document.getElementById("diag-chart-legend").innerHTML = series.map(function (s) {
            const style = s.dash ? "border-top-style:dashed;" : "border-top-style:solid;";
            return "<span class='chart-legend-item'><span class='legend-line' style='border-color:" + s.color + ";" + style + "'></span>" + s.label + "</span>";
          }).join("");

          document.getElementById("diag-chart-note").textContent =
            "Shifting the e-process null by m_0 = 0.05 restores boundary harm control (< 5%), but reduces PACE-ONS beneficial power from 76.55% to 3.40%.";
        }
      }

      function syncControls() {
        const rv = R_GRID[state.rIdx];
        const rhov = RHO_GRID[state.rhoIdx];
        document.getElementById("rho-slider").value = String(state.rhoIdx);
        document.getElementById("r-slider").value = String(state.rIdx);
        document.getElementById("rho-slider-val").textContent = "rho = " + rhoKey(rhov);
        document.getElementById("r-slider-val").textContent = "r = " + rKey(rv) + "x";

        document.querySelectorAll(".phase-cell").forEach(function (td) {
          const isSel = Number(td.getAttribute("data-ri")) === state.rIdx &&
                        Number(td.getAttribute("data-rhoi")) === state.rhoIdx;
          td.classList.toggle("selected", isSel);
          td.setAttribute("aria-selected", isSel ? "true" : "false");
        });

        document.querySelectorAll(".preset-btn").forEach(function (btn) {
          const match = Number(btn.getAttribute("data-r")) === rv &&
                        Number(btn.getAttribute("data-rho")) === rhov;
          btn.classList.toggle("active", match);
        });
      }

      function renderAll() {
        syncControls();
        renderReadout();
        renderCorrelationChart();
        renderDiagnosticChart();
      }

      initSliders();
      buildPhaseTable();
      renderAll();
    })();
  </script>
</body>
</html>
"""

    return (
        template
        .replace("__PROTOCOL_ID__", str(meta["protocol_id"]))
        .replace("__SHA_SHORT__", sha_short)
        .replace("__R_STREAMS__", str(meta["R_streams"]))
        .replace("__REPO_URL__", REPO_URL)
        .replace("__EMBEDDED_JSON__", embedded_json)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build docs/index.html from results/correlated_study_v2.json.")
    parser.add_argument("--results", type=Path, default=RESULTS_PATH, help="Path to correlated_study_v2.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output HTML path")
    parser.add_argument("--check", action="store_true", help="Verify output file is up-to-date without writing")
    args = parser.parse_args(argv)

    study = json.loads(args.results.read_text(encoding="utf-8"))
    html = build_html(study)

    if args.check:
        if not args.out.exists():
            print(f"ERROR: {args.out} does not exist. Run python3 src/build_explorer.py", file=sys.stderr)
            return 1
        current = args.out.read_text(encoding="utf-8")
        if current != html:
            print(f"ERROR: {args.out} is out of sync with {args.results}. Run python3 src/build_explorer.py", file=sys.stderr)
            return 1
        print(f"OK: {args.out} is byte-for-byte in sync with {args.results}")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"Wrote {args.out} ({len(html):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
