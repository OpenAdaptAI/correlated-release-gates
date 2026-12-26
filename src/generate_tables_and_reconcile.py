#!/usr/bin/env python3
"""Optional helper to reconcile retrospective pilot results and generate LaTeX summary tables from raw JSON."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
STUDY_JSON = WORKSPACE_DIR / "results" / "correlated_study_v2.json"
DEFAULT_PILOT_JSON = Path(
    os.environ.get(
        "RELEASE_GATE_PILOT_SUMMARY",
        str(WORKSPACE_DIR.parent / "release-gate-stress-pilot" / "results" / "summary.json"),
    )
)
RECON_OUT = WORKSPACE_DIR / "results" / "retrospective_pilot_reconciliation.json"
DEFAULT_TABLES_DIR = WORKSPACE_DIR / "results" / "tables"


def build_retrospective_reconciliation(pilot_json: Path = DEFAULT_PILOT_JSON) -> dict:
    p = json.loads(pilot_json.read_text())
    out: dict = {
        "source_path": "OpenAdaptAI/release-gate-stress-pilot/results/summary.json",
        "R_streams": p["config"]["R_streams"],
        "seed": p["config"]["seed"],
        "two_stage_q30_exact_oracle": {},
        "imperfect_oracle_5pct": {},
    }
    for cond, gdict in p["two_stage"].items():
        out["two_stage_q30_exact_oracle"][cond] = {}
        for gate in ("SGM", "PACE"):
            row = [r for r in gdict[gate] if abs(r.get("q_stream", -1.0) - 0.30) < 1e-9][0]
            out["two_stage_q30_exact_oracle"][cond][gate] = {
                "fwer_harm_count": row["fwer_harm_count"],
                "fwer_harm": row["fwer_harm"],
                "fwer_null_count": row["fwer_null_count"],
                "fwer_null": row["fwer_null"],
                "native_fwer_any_fp": row["native_fwer_any_fp"],
                "conditional_pDec": row["conditional_pDec"],
                "conditional_pDec_exact_null": row["conditional_pDec_exact_null"],
            }
    for mode, gdict in p["imperfect_oracle_5pct"].items():
        out["imperfect_oracle_5pct"][mode] = {}
        for gate in ("SGM", "PACE"):
            out["imperfect_oracle_5pct"][mode][gate] = {}
            for row in gdict[gate]:
                q_lbl = f"q_{row['q_stream']:.2f}"
                out["imperfect_oracle_5pct"][mode][gate][q_lbl] = {
                    "q_stream": row.get("q_stream"),
                    "fwer_harm_count": row["fwer_harm_count"],
                    "fwer_harm": row["fwer_harm"],
                    "fwer_null_count": row["fwer_null_count"],
                    "fwer_null": row["fwer_null"],
                    "native_fwer_any_fp": row["native_fwer_any_fp"],
                    "conditional_pDec": row["conditional_pDec"],
                    "conditional_pDec_exact_null": row["conditional_pDec_exact_null"],
                    "beneficial_retention_pct": row.get("beneficial_retention_pct"),
                }
    RECON_OUT.write_text(json.dumps(out, indent=2))
    return out


def generate_table1_corr(d: dict, tables_dir: Path = DEFAULT_TABLES_DIR) -> str:
    corr = d["block2_factorial"]["correlation_sweep_mech_b"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Block 2A: Selection-amplification breakdown with 100\% fresh Stage-2 tasks and fixed marginal Stage-2 bias $b_2 = 0.02$} ($R = 400$ streams, $M_{\mathrm{cap}} = 7$, out-of-regime $\tau_{\mathrm{clean}} = 0.0180$). Uniform auditing uses the exact same 7 slots per stream. All values generated programmatically from \texttt{results/correlated\_study\_v2.json}.}",
        r"\label{tab:corr}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.8pt}",
        r"\begin{tabular}{@{}rccccccc@{}}",
        r"\toprule",
        r"$\rho$ & Enrich. & Cond.\ $\beta_2$ & \multicolumn{2}{c}{Harm FWER (\%)} & \multicolumn{2}{c}{Per-Dec Harm (\%)} & Ben/Harm \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r" & $\hat{P}(V_2|S_1)$ & (harm) & Sel / Unif (PACE) & Sel / Unif (SGM) & Sel / Unif (PACE) & Paired Diff pp (95\% CI) & Sel / Unif \\",
        r"\midrule",
    ]
    for rk, c in corr.items():
        rho = c["rho"]
        enr = c["enrichment_v2_given_s1"]
        cb = c["cond_bias_given_s1"]
        ps = c["PACE"]["selective"]
        pu = c["PACE"]["uniform_same_slots"]
        ss = c["SGM"]["selective"]
        su = c["SGM"]["uniform_same_slots"]
        dp = c["PACE"]["paired_sel_minus_uniform_pd_harm"]
        b_h_s = ps["ben_per_harm"]
        b_h_u = pu["ben_per_harm"]

        p_sel_f = f"{100*ps['fwer_harm']:.2f}"
        p_uni_f = f"{100*pu['fwer_harm']:.2f}"
        s_sel_f = f"{100*ss['fwer_harm']:.2f}"
        s_uni_f = f"{100*su['fwer_harm']:.2f}"
        if dp["ci95_lo"] > 0:
            p_sel_f = rf"\textbf{{{p_sel_f}}}"
            s_sel_f = rf"\textbf{{{s_sel_f}}}"
            pd_s = rf"\textbf{{{100*ps['per_decision_harm']:.2f}}}"
        else:
            pd_s = f"{100*ps['per_decision_harm']:.2f}"
        pd_u = f"{100*pu['per_decision_harm']:.2f}"
        diff_str = f"${100*dp['diff_mean']:+.2f}$ $[{100*dp['ci95_lo']:+.2f}, {100*dp['ci95_hi']:+.2f}]$"
        lines.append(
            f"${rho:+.2f}$ & {enr:.3f} & {cb:.4f} & {p_sel_f} / {p_uni_f} & {s_sel_f} / {s_uni_f} & "
            f"{pd_s} / {pd_u} & {diff_str} & {b_h_s:.2f} / {b_h_u:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    tex = "\n".join(lines) + "\n"
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "table1_corr.tex").write_text(tex)
    return tex


def generate_table2_cost(d: dict, tables_dir: Path = DEFAULT_TABLES_DIR) -> str:
    pg = d["block4_cost_matched"]["phase_grid_cesc_0"]
    selected_rows = [
        ("0.5", "0.00"), ("0.5", "0.75"),
        ("1.0", "0.00"), ("1.0", "1.00"),
        ("3.1", "0.00"), ("3.1", "0.50"), ("3.1", "0.75"), ("3.1", "1.00"),
        ("10.0", "0.00"), ("10.0", "0.25"), ("10.0", "0.50"), ("10.0", "0.75"), ("10.0", "1.00"),
        ("15.7", "0.50"), ("15.7", "1.00"),
        ("50.0", "0.50"), ("50.0", "1.00"),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Block 4: Selected 17 of 40 $(r, \rho)$ cells comparing six release-gate policies} ($R = 400$ streams per cell; all $r$ values share the same five datasets, one per $\rho$; $\tilde{c}_{\mathrm{esc}} = 0$, Mechanism B with fixed marginal $b_2 = 0.02$). Uniform random ($q_{\mathrm{rand}}^{\mathrm{m}}$) and reduced single-stage Stage 2 ($N_{\max}^{\mathrm{red}}$) match Selective FCFS (PACE) realized mean cost within $-3.7\%$ to $+3.6\%$ (Uniform, $r \ge 1$) and $-0.2\%$ to $+0.2\%$ (Reduced S2, $r \ge 1$); at $r = 0.5$ both simpler baselines spend $25.9\%$--$26.7\%$ less than Selective while achieving higher utility. Stage-1-only is not cost-matched (spending $79\%$--$80\%$ less at $r=10$). Margin-shifted Robust ($m_0=0.05$) spends $5.7\%$--$39.4\%$ more because fewer trials stop early. Generated programmatically from \texttt{results/correlated\_study\_v2.json}.}",
        r"\label{tab:cost}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.3pt}",
        r"\begin{tabular}{@{}rrrcrrrrrrrrrr@{}}",
        r"\toprule",
        r"$r$ & $\rho$ & $q_{\mathrm{rand}}^{\mathrm{m}}$ & $N_{\max}^{\mathrm{red}}$ & \multicolumn{5}{c}{Per-Decision Harm (\%)} & \multicolumn{4}{c}{Beneficial Approval (\%)} & Paired $\Delta$Harm (Sel$-$Unif) \\",
        r"\cmidrule(lr){5-9}\cmidrule(lr){10-13}",
        r" & & & & S1 & Sel & Unif & Red-S2 & Rob/Ora & Sel & Unif & Red-S2 & Rob & pp (95\% CI) \\",
        r"\midrule",
    ]
    prev_r = None
    for rk, rhok in selected_rows:
        if prev_r is not None and ((prev_r == "1.0" and rk == "3.1") or (prev_r == "3.1" and rk == "10.0") or (prev_r == "10.0" and rk == "15.7")):
            lines.append(r"\midrule")
        prev_r = rk
        c = pg[rk][rhok]
        s1 = c["single_stage_s1"]
        sel = c["selective_fcfs_pace"]
        uni = c["uniform_random_matched"]
        red = c["reduced_single_stage_s2_matched"]
        rob = c["margin_shifted_robust_pace"]
        ora = c["idealized_oracle_pace"]
        dh = c["paired_sel_minus_rand_pd_harm"]
        db_u = c["paired_sel_minus_rand_ben"]
        db_r = c["paired_sel_minus_red_ben"]

        sel_h_str = f"{100*sel['per_decision_harm']:.2f}"
        if dh["ci95_lo"] > 0:
            sel_h_str = rf"\textbf{{{sel_h_str}}}"
            dh_str = rf"$\mathbf{{{100*dh['diff_mean']:+.2f}}}$ $[{100*dh['ci95_lo']:+.2f}, {100*dh['ci95_hi']:+.2f}]$"
        else:
            dh_str = f"${100*dh['diff_mean']:+.2f}$ $[{100*dh['ci95_lo']:+.2f}, {100*dh['ci95_hi']:+.2f}]$"

        uni_b_str = rf"\textbf{{{100*uni['beneficial_rate']:.2f}}}" if db_u["diff_mean"] < 0 else f"{100*uni['beneficial_rate']:.2f}"
        red_b_str = rf"\textbf{{{100*red['beneficial_rate']:.2f}}}" if db_r["diff_mean"] < 0 else f"{100*red['beneficial_rate']:.2f}"

        lines.append(
            f"{float(rk):.1f} & {float(rhok):.2f} & {c['q_rand_match']:.3f} & {c['n_max_reduced_single']:d} & "
            f"{100*s1['per_decision_harm']:.2f} & {sel_h_str} & {100*uni['per_decision_harm']:.2f} & "
            f"{100*red['per_decision_harm']:.2f} & {100*rob['per_decision_harm']:.2f} / {100*ora['per_decision_harm']:.2f} & "
            f"{100*sel['beneficial_rate']:.2f} & {uni_b_str} & {red_b_str} & {100*rob['beneficial_rate']:.2f} & {dh_str} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    tex = "\n".join(lines) + "\n"
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "table2_cost.tex").write_text(tex)
    return tex


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate summary LaTeX tables and optional pilot reconciliation.")
    parser.add_argument("--pilot-json", type=Path, default=DEFAULT_PILOT_JSON, help="Optional path to pilot summary.json")
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR, help="Output directory for LaTeX tables")
    args = parser.parse_args()

    if args.pilot_json.exists():
        recon = build_retrospective_reconciliation(args.pilot_json)
        print("=== RETROSPECTIVE PILOT IMPERFECT ORACLE (5%) ===")
        for mode, gdict in recon["imperfect_oracle_5pct"].items():
            for gate, cdict in gdict.items():
                for cond, v in cdict.items():
                    print(
                        f"  {mode}|{gate}|{cond}: harm={100*v['fwer_harm']:.2f}%({v['fwer_harm_count']}/200) "
                        f"exact_null={100*v['fwer_null']:.2f}%({v['fwer_null_count']}/200) "
                        f"native={100*v['native_fwer_any_fp']:.2f}% cond_pDec={100*v['conditional_pDec']:.2f}% "
                        f"cond_n0={100*v['conditional_pDec_exact_null']:.2f}%"
                    )
    else:
        print(f"Skipping pilot reconciliation (not found: {args.pilot_json}); using saved {RECON_OUT}.")
    d = json.loads(STUDY_JSON.read_text())
    generate_table1_corr(d, args.tables_dir)
    generate_table2_cost(d, args.tables_dir)
    print(f"Generated table1_corr.tex and table2_cost.tex in {args.tables_dir}.")


if __name__ == "__main__":
    main()
