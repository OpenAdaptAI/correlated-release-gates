#!/usr/bin/env python3
"""Fast deterministic verification of protocol lock, saved JSON results, and locked-seed replay."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

import run_correlated_study as rcs


def verify_all() -> dict:
    # 1. Protocol SHA-256 lock verification
    proto_path = WORKSPACE_DIR / "protocol" / "FROZEN_PROTOCOL_V2.md"
    lock_path = WORKSPACE_DIR / "protocol" / "PROTOCOL_LOCK.sha256"
    actual_sha = hashlib.sha256(proto_path.read_bytes()).hexdigest()
    locked_sha = lock_path.read_text().strip().split()[0]
    assert actual_sha == locked_sha, f"Protocol lock mismatch: {actual_sha} != {locked_sha}"
    assert rcs.verify_protocol_lock() == actual_sha

    # 2. Saved results JSON integrity
    study = json.loads((WORKSPACE_DIR / "results" / "correlated_study_v2.json").read_text())
    extra = json.loads((WORKSPACE_DIR / "results" / "extra_verification_metrics.json").read_text())
    recon = json.loads((WORKSPACE_DIR / "results" / "retrospective_pilot_reconciliation.json").read_text())
    theory = json.loads((WORKSPACE_DIR / "theory" / "verification_results.json").read_text())

    assert study["metadata"]["protocol_id"] == "RG-CORR-V2-2026-12-24"
    assert study["metadata"]["protocol_sha256"] == actual_sha
    assert study["metadata"]["R_streams"] == 400
    assert study["metadata"]["dev_seed"] == 2026122401
    assert study["metadata"]["test_master_seed"] == 2026122499

    # 3. Verify flagship Block 4 (r = 10.0) numbers from saved JSON
    r10 = study["block4_cost_matched"]["phase_grid_cesc_0"]["10.0"]
    sel_0 = r10["0.00"]["selective_fcfs_pace"]
    sel_1 = r10["1.00"]["selective_fcfs_pace"]
    uni_1 = r10["1.00"]["uniform_random_matched"]
    rob_1 = r10["1.00"]["margin_shifted_robust_pace"]

    assert math.isclose(sel_0["per_decision_harm"], 0.0250, abs_tol=1e-12)
    assert math.isclose(sel_0["fwer_harm"], 0.1175, abs_tol=1e-12)
    assert math.isclose(sel_0["beneficial_rate"], 0.6110, abs_tol=1e-12)

    assert math.isclose(sel_1["per_decision_harm"], 0.0985, abs_tol=1e-12)
    assert math.isclose(sel_1["fwer_harm"], 0.4150, abs_tol=1e-12)
    assert math.isclose(sel_1["beneficial_rate"], 0.6200, abs_tol=1e-12)

    assert math.isclose(uni_1["per_decision_harm"], 0.0315, abs_tol=1e-12)
    assert math.isclose(uni_1["fwer_harm"], 0.1475, abs_tol=1e-12)
    assert math.isclose(uni_1["beneficial_rate"], 0.1995, abs_tol=1e-12)

    assert math.isclose(rob_1["per_decision_harm"], 0.0055, abs_tol=1e-12)
    assert math.isclose(rob_1["beneficial_rate"], 0.0265, abs_tol=1e-12)

    # 4. Verify zero-TV witness and reconciliation artifacts
    assert study["block3_margin_shift"]["zero_tv_witness"]["tv_distance"] < 1e-12
    assert theory["theorem_3"]["zero_tv_construction"]["tv_distance"] < 1e-12
    assert recon["R_streams"] == 200
    assert recon["seed"] == 20261223
    assert math.isclose(extra["block4_r10_rho1_paired_cis"]["fwer_harm_sel"], 0.415, abs_tol=1e-12)
    assert math.isclose(extra["block4_r10_rho1_paired_cis"]["fwer_harm_unif"], 0.1475, abs_tol=1e-12)

    # 5. Deterministic replay of out-of-regime clean tau calibration (DEV_SEED)
    taus_replayed = rcs.calibrate_out_of_regime_taus(
        r_dev=study["metadata"]["R_dev_calibration"],
        dev_seed=study["metadata"]["dev_seed"],
    )
    tau_saved = study["out_of_regime_clean_taus"]["500"]["0.30"]
    tau_replayed = taus_replayed["500"]["0.30"]
    assert math.isclose(tau_replayed, tau_saved, rel_tol=1e-12, abs_tol=1e-12), (
        f"tau replay mismatch: {tau_replayed} != {tau_saved}"
    )

    # 6. Deterministic replay of Block 4 (r = 10.0, rho = 1.00) from locked block_seeds
    R = study["metadata"]["R_streams"]
    m_cap = rcs.hard_integer_cap(0.30, rcs.STREAM_LENGTH)
    rng4 = np.random.default_rng(study["metadata"]["block_seeds"][3])
    replayed_b4 = None
    for rho in (0.00, 0.25, 0.50, 0.75, 1.00):
        types = rcs.generate_stream_types(rng4, R, ordering="random")
        v1 = np.zeros((R, rcs.STREAM_LENGTH), dtype=np.int8)
        v2 = np.zeros((R, rcs.STREAM_LENGTH), dtype=np.int8)
        h_mask = types == -1
        v1_h, v2_h = rcs.sample_bivariate_bernoulli(
            rng4, (int(np.sum(h_mask)),), rcs.MECH_B_PI1, rcs.MECH_B_PI2, rho
        )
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
            aud_fcfs, slot_fcfs = rcs.route_stream_audits(s1_arr, tau_saved, m_cap, cap_rule="fcfs")
            app_sel, _ = rcs.evaluate_stage2_decisions(D2_corr, aud_fcfs, slot_fcfs, "PACE", m_cap, 0.0, rcs.N_MAX_PACE)
            all_aud = np.ones((R, rcs.STREAM_LENGTH), dtype=bool)
            all_slots = np.broadcast_to(
                np.arange(1, rcs.STREAM_LENGTH + 1, dtype=np.int32)[None, :], (R, rcs.STREAM_LENGTH)
            )
            app_all, _ = rcs.evaluate_stage2_decisions(
                D2_corr, all_aud, all_slots, "PACE", rcs.STREAM_LENGTH, 0.0, rcs.N_MAX_PACE
            )
            q_m = r10["1.00"]["q_rand_match"]
            aud_rand = u_rand_aud < q_m
            app_rand = app_all & aud_rand
            is_h, is_b = (types == -1), (types == 1)

            replayed_b4 = {
                "sel_per_decision_harm": float(np.sum(app_sel & is_h) / np.sum(is_h)),
                "sel_fwer_harm": float(np.mean(np.any(app_sel & is_h, axis=1))),
                "sel_beneficial_rate": float(np.sum(app_sel & is_b) / np.sum(is_b)),
                "unif_per_decision_harm": float(np.sum(app_rand & is_h) / np.sum(is_h)),
                "unif_fwer_harm": float(np.mean(np.any(app_rand & is_h, axis=1))),
                "unif_beneficial_rate": float(np.sum(app_rand & is_b) / np.sum(is_b)),
            }

    assert replayed_b4 is not None
    assert math.isclose(replayed_b4["sel_per_decision_harm"], sel_1["per_decision_harm"], abs_tol=1e-12)
    assert math.isclose(replayed_b4["sel_fwer_harm"], sel_1["fwer_harm"], abs_tol=1e-12)
    assert math.isclose(replayed_b4["sel_beneficial_rate"], sel_1["beneficial_rate"], abs_tol=1e-12)
    assert math.isclose(replayed_b4["unif_per_decision_harm"], uni_1["per_decision_harm"], abs_tol=1e-12)
    assert math.isclose(replayed_b4["unif_fwer_harm"], uni_1["fwer_harm"], abs_tol=1e-12)
    assert math.isclose(replayed_b4["unif_beneficial_rate"], uni_1["beneficial_rate"], abs_tol=1e-12)

    return {
        "protocol_sha256": actual_sha,
        "tau_clean_500_30": tau_replayed,
        "replayed_block4_r10_rho1": replayed_b4,
    }


def main() -> None:
    summary = verify_all()
    print(json.dumps(summary, indent=2))
    print("Verification passed: protocol SHA-256, saved JSON results, and locked-seed replay all match.")


if __name__ == "__main__":
    main()
