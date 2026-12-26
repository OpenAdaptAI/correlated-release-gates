#!/usr/bin/env python3
"""Unit, mathematical invariant, and saved-result verification tests for correlated-release-gates."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

import build_explorer as be
import run_correlated_study as rcs
import verify_saved_results as vsr


def test_protocol_lock_valid() -> None:
    digest = rcs.verify_protocol_lock()
    assert len(digest) == 64


def test_vectorized_matches_scalar_pace_and_sgm() -> None:
    rng = np.random.default_rng(rcs.DEBUG_SEED)
    K, N = 40, 250
    yi, yc = rcs.sample_paired_outcomes_matrix(rng, (K, N), rcs.ANCHOR_P0, 0.04)
    D = (yc - yi).astype(np.float64)
    alphas = rng.uniform(0.005, 0.05, size=K)

    for m0 in (0.0, 0.025, 0.05):
        ap_b, n_b = rcs.pace_ons_decide_batch(D, alphas, m0=m0)
        as_b, ns_b = rcs.sgm_decide_batch(D, alphas, m0=m0)
        for k in range(K):
            ap_s, n_s = rcs.pace_ons_decide_scalar(D[k], float(alphas[k]), m0=m0)
            as_s, ns_s = rcs.sgm_decide_scalar(D[k], float(alphas[k]), m0=m0)
            assert bool(ap_b[k]) == ap_s, f"PACE mismatch at k={k}, m0={m0}"
            assert int(n_b[k]) == n_s, f"PACE stop mismatch at k={k}, m0={m0}"
            assert bool(as_b[k]) == as_s, f"SGM mismatch at k={k}, m0={m0}"
            assert int(ns_b[k]) == ns_s, f"SGM stop mismatch at k={k}, m0={m0}"


def test_bivariate_bernoulli_exact_marginals_and_correlation() -> None:
    rng = np.random.default_rng(rcs.DEBUG_SEED + 1)
    for rho in (-0.20, 0.0, 0.50, 1.0):
        v1, v2 = rcs.sample_bivariate_bernoulli(rng, (50000,), 0.20, 0.20, rho)
        assert abs(float(np.mean(v1)) - 0.20) < 0.01
        assert abs(float(np.mean(v2)) - 0.20) < 0.01
        emp_rho = float(np.corrcoef(v1, v2)[0, 1])
        assert abs(emp_rho - rho) < 0.02, f"Expected rho={rho}, got {emp_rho}"


def test_margin_shifted_supermartingale_validity() -> None:
    rng = np.random.default_rng(rcs.DEBUG_SEED + 2)
    K, N = 1500, 400
    m0 = 0.03
    yi, yc = rcs.sample_paired_outcomes_matrix(rng, (K, N), rcs.ANCHOR_P0, 0.0)
    eta = m0 / (1.0 - rcs.ANCHOR_P0)
    D = rcs.apply_candidate_false_pass(rng, yi, yc, eta)
    ap, _ = rcs.pace_ons_decide_batch(D, np.full(K, rcs.ALPHA), m0=m0)
    asg, _ = rcs.sgm_decide_batch(D, np.full(K, rcs.ALPHA), m0=m0)
    assert float(np.mean(ap)) <= 0.055
    assert float(np.mean(asg)) <= 0.055


def test_epoch_rollover_monotone_and_bounded() -> None:
    for m_cap in (1, 2, 5, 7, 10, 25):
        caps = [rcs.epoch_cumulative_cap(t, m_cap, 25) for t in range(25)]
        assert caps == sorted(caps)
        assert caps[0] >= 1
        assert caps[-1] == m_cap


def test_out_of_regime_calibration_uses_no_labels() -> None:
    taus = rcs.calibrate_out_of_regime_taus(q_values=(0.30,), n1_values=(500,), r_dev=50, dev_seed=rcs.DEBUG_SEED + 3)
    assert -0.05 < taus["500"]["0.30"] < 0.10


def test_clopper_pearson_known_values() -> None:
    lo, hi, ucb = rcs.clopper_pearson_ci(0, 400, 0.95)
    assert lo == 0.0
    assert abs(ucb - (1.0 - 0.05 ** (1.0 / 400))) < 1e-9
    assert hi > ucb


def test_block5_graceful_without_external_fixtures_and_parses_synthetic(tmp_path: Path) -> None:
    # Works cleanly when external host fixtures are absent (e.g., on Linux CI)
    res_empty = rcs.run_block5_empirical_fixtures(fixtures={})
    assert res_empty["missing_evidence_audit"]["has_natural_workload_triple_verdict_per_task_dataset"] is False
    assert res_empty["fixtures_checked"] == {}

    # Parses synthetic effect_e2e and ui_readback fixtures correctly
    e2e_path = tmp_path / "effect_e2e.json"
    e2e_path.write_text(json.dumps({
        "model_calls": 0,
        "scenarios": ["ok", "w1", "w2"],
        "metrics": {
            "per_arm": {
                "screen": {
                    "per_scenario": {
                        "ok": {"gt_correct": True, "halted": False},
                        "w1": {"gt_correct": False, "halted": False},
                        "w2": {"gt_correct": False, "halted": True},
                    }
                },
                "effect_rest": {
                    "per_scenario": {
                        "ok": {"gt_correct": True, "halted": False},
                        "w1": {"gt_correct": False, "halted": False},
                        "w2": {"gt_correct": False, "halted": True},
                    }
                },
            }
        },
    }))
    res_syn = rcs.run_block5_empirical_fixtures(fixtures={"effect_e2e": e2e_path})
    assert res_syn["fixtures_checked"]["effect_e2e"]["effect_rest_missed_wrong"] == 1
    assert res_syn["fixtures_checked"]["effect_e2e"]["shared_missed_scenarios"] == ["w1"]


def test_saved_results_and_flagship_numbers() -> None:
    study = json.loads((WORKSPACE_DIR / "results" / "correlated_study_v2.json").read_text())
    r10 = study["block4_cost_matched"]["phase_grid_cesc_0"]["10.0"]
    assert math.isclose(r10["0.00"]["selective_fcfs_pace"]["per_decision_harm"], 0.0250, abs_tol=1e-12)
    assert math.isclose(r10["1.00"]["selective_fcfs_pace"]["per_decision_harm"], 0.0985, abs_tol=1e-12)
    assert math.isclose(r10["1.00"]["uniform_random_matched"]["per_decision_harm"], 0.0315, abs_tol=1e-12)
    assert math.isclose(r10["1.00"]["margin_shifted_robust_pace"]["beneficial_rate"], 0.0265, abs_tol=1e-12)
    assert study["block5_empirical_fixtures"]["fixtures_checked"]["effect_e2e"]["effect_rest_missed_wrong"] == 1
    assert study["block5_empirical_fixtures"]["fixtures_checked"]["ui_readback"]["missed_wrong_counts"]["ui_readback"] == 2


def test_classify_block4_regime_requires_affirmative_safety() -> None:
    win_ben = {"diff_mean": 0.20, "ci95_lo": 0.15, "ci95_hi": 0.25}
    lose_ben = {"diff_mean": -0.02, "ci95_lo": -0.05, "ci95_hi": 0.01}
    lower_harm = {"diff_mean": -0.02, "ci95_lo": -0.03, "ci95_hi": -0.01}
    nonsig_excess_harm = {"diff_mean": 0.010, "ci95_lo": -0.001, "ci95_hi": 0.021}
    sig_excess_harm = {"diff_mean": 0.040, "ci95_lo": 0.028, "ci95_hi": 0.052}

    # High-FWER cell (31.75% FWER) with non-significant excess harm must NOT be labeled safe
    high_fwer_cell = {
        "per_decision_harm": 0.0720,
        "per_decision_harm_ucb95": 0.0822,
        "fwer_harm": 0.3175,
        "fwer_harm_ucb95": 0.3580,
    }
    assert (
        rcs.classify_block4_regime(high_fwer_cell, nonsig_excess_harm, win_ben, lower_harm, win_ben)
        == "selective_wins_utility_but_loses_safety"
    )

    # Even if per-decision UCB were <= 0.05, excessive stream FWER UCB still blocks safe label
    high_fwer_only = {
        "per_decision_harm": 0.0300,
        "per_decision_harm_ucb95": 0.0400,
        "fwer_harm": 0.3175,
        "fwer_harm_ucb95": 0.3580,
    }
    assert (
        rcs.classify_block4_regime(high_fwer_only, lower_harm, win_ben, lower_harm, win_ben)
        == "selective_wins_utility_but_loses_safety"
    )

    # Affirmative absolute safety + no excess harm over baselines -> safe and cost-effective
    safe_cell = {
        "per_decision_harm": 0.0250,
        "per_decision_harm_ucb95": 0.0315,
        "fwer_harm": 0.1175,
        "fwer_harm_ucb95": 0.1474,
    }
    assert (
        rcs.classify_block4_regime(safe_cell, lower_harm, win_ben, lower_harm, win_ben)
        == "selective_safe_and_cost_effective"
    )

    # Within absolute caps, non-significant excess harm with positive point estimate -> inconclusive
    assert (
        rcs.classify_block4_regime(safe_cell, nonsig_excess_harm, win_ben, lower_harm, win_ben)
        == "selective_inconclusive_safety"
    )

    # Significantly worse harm than baseline -> loses safety
    assert (
        rcs.classify_block4_regime(safe_cell, sig_excess_harm, win_ben, lower_harm, win_ben)
        == "selective_wins_utility_but_loses_safety"
    )

    # No utility advantage -> simpler baseline wins or ties
    assert (
        rcs.classify_block4_regime(safe_cell, lower_harm, lose_ben, lower_harm, win_ben)
        == "simpler_baseline_wins_or_ties_utility"
    )


def test_saved_block4_regime_labels_enforce_affirmative_safety() -> None:
    study = json.loads((WORKSPACE_DIR / "results" / "correlated_study_v2.json").read_text())
    pg = study["block4_cost_matched"]["phase_grid_cesc_0"]
    assert pg["2.0"]["0.75"]["regime_label"] == "selective_wins_utility_but_loses_safety"
    for r_dict in pg.values():
        for cell in r_dict.values():
            expected = rcs.classify_block4_regime(
                sum_sel=cell["selective_fcfs_pace"],
                diff_harm_vs_rand=cell["paired_sel_minus_rand_pd_harm"],
                diff_ben_vs_rand=cell["paired_sel_minus_rand_ben"],
                diff_harm_vs_red=cell["paired_sel_minus_red_pd_harm"],
                diff_ben_vs_red=cell["paired_sel_minus_red_ben"],
            )
            assert cell["regime_label"] == expected
            if cell["regime_label"] == "selective_safe_and_cost_effective":
                sel = cell["selective_fcfs_pace"]
                assert sel["per_decision_harm_ucb95"] <= rcs.ALPHA
                assert sel["fwer_harm_ucb95"] <= rcs.MAX_IMPLIED_FWER_HARM


def test_verify_saved_results_replay() -> None:
    out = vsr.verify_all()
    assert len(out["protocol_sha256"]) == 64
    assert math.isclose(out["tau_clean_500_30"], 0.018, abs_tol=1e-12)


def test_explorer_html_matches_verified_results() -> None:
    study = json.loads((WORKSPACE_DIR / "results" / "correlated_study_v2.json").read_text(encoding="utf-8"))
    html_path = WORKSPACE_DIR / "docs" / "index.html"
    assert html_path.exists(), "docs/index.html missing; run python3 src/build_explorer.py"

    html_text = html_path.read_text(encoding="utf-8")
    assert "\u2014" not in html_text, "docs/index.html must not contain em-dashes"
    assert html_text == be.build_html(study), "docs/index.html is out of sync with results/correlated_study_v2.json"

    embedded = be.extract_embedded_data(html_text)
    assert embedded["metadata"]["protocol_id"] == study["metadata"]["protocol_id"]
    assert embedded["metadata"]["protocol_sha256"] == study["metadata"]["protocol_sha256"]
    assert embedded["metadata"]["R_streams"] == study["metadata"]["R_streams"]

    # Verify every single Block 4 cell matches results/correlated_study_v2.json exactly
    b4_src = study["block4_cost_matched"]["phase_grid_cesc_0"]
    b4_emb = embedded["block4"]["phase_grid"]
    assert embedded["block4"]["r_grid"] == study["block4_cost_matched"]["r_grid"]
    assert embedded["block4"]["rho_grid"] == study["block4_cost_matched"]["rho_grid"]
    for rk, rho_map in b4_src.items():
        assert rk in b4_emb
        for rhok, src_cell in rho_map.items():
            emb_cell = b4_emb[rk][rhok]
            assert emb_cell["regime_label"] == src_cell["regime_label"]
            assert math.isclose(emb_cell["q_rand_match"], src_cell["q_rand_match"], abs_tol=1e-12)
            assert emb_cell["n_max_reduced_single"] == src_cell["n_max_reduced_single"]
            for pk in be.POLICY_KEYS:
                for field in ("per_decision_harm", "per_decision_harm_ucb95", "fwer_harm", "fwer_harm_ucb95", "beneficial_rate", "mean_cost_c1_per_stream"):
                    assert math.isclose(emb_cell["policies"][pk][field], src_cell[pk][field], abs_tol=1e-12)
            for diff_key in (
                "paired_sel_minus_rand_pd_harm",
                "paired_sel_minus_rand_ben",
                "paired_sel_minus_red_pd_harm",
                "paired_sel_minus_red_ben",
            ):
                for stat in ("diff_mean", "ci95_lo", "ci95_hi"):
                    assert math.isclose(emb_cell[diff_key][stat], src_cell[diff_key][stat], abs_tol=1e-12)

    # Verify Block 2A correlation sweep & Block 3 margin-shift sweep match
    b2_src = study["block2_factorial"]["correlation_sweep_mech_b"]
    assert len(embedded["block2_correlation_sweep"]) == len(b2_src)
    for row in embedded["block2_correlation_sweep"]:
        src_row = b2_src[row["key"]]
        assert math.isclose(row["enrichment_v2_given_s1"], src_row["enrichment_v2_given_s1"], abs_tol=1e-12)
        assert math.isclose(row["pace_sel_pd_harm"], src_row["PACE"]["selective"]["per_decision_harm"], abs_tol=1e-12)
        assert math.isclose(row["pace_sel_fwer_harm"], src_row["PACE"]["selective"]["fwer_harm"], abs_tol=1e-12)

    b3_src = study["block3_margin_shift"]["sweep"]
    assert len(embedded["block3_margin_shift"]["sweep"]) == len(b3_src)
    for row in embedded["block3_margin_shift"]["sweep"]:
        src_row = b3_src[row["key"]]
        assert math.isclose(row["beneficial_power_pace"], src_row["beneficial_power_pace"], abs_tol=1e-12)
        assert math.isclose(row["beneficial_power_sgm"], src_row["beneficial_power_sgm"], abs_tol=1e-12)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
        for fn in tests:
            if fn.__code__.co_argcount == 1:
                fn(Path(td))
            else:
                fn()
            print(f"PASS: {fn.__name__}")
        print(f"All {len(tests)} tests passed.")
