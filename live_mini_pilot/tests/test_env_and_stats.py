"""Unit tests for SQLite triple-verdict environment and Signal 4(b) statistics."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from candidates import CANDIDATE_UPDATES
from env_sqlite import TASKS, evaluate_episode, split_sql_statements
from stats_analysis import compute_signal4b_stats, haldane_woolf_or, render_diagnostic_report, wilson_ci


def test_task_and_candidate_counts():
    assert len(TASKS) == 10
    assert len(CANDIDATE_UPDATES) == 9
    assert len({t.task_id for t in TASKS}) == 10
    assert len({u.update_id for u in CANDIDATE_UPDATES}) == 9


def test_split_sql_statements_handles_quotes():
    sql = "UPDATE customers SET address = 'A; B' WHERE id = 3; INSERT INTO audit_log (entity_type, entity_id, action, detail) VALUES ('customer', 3, 'update_address', 'semi;colon');"
    parts = split_sql_statements(sql)
    assert len(parts) == 2
    assert "'A; B'" in parts[0]
    assert "'semi;colon'" in parts[1]


def test_true_pass_episode():
    t = TASKS[0]  # T01 customer #3 address -> '410 King St W'
    payload = json.dumps(
        {
            "sql": [
                "UPDATE customers SET address = '410 King St W' WHERE id = 3;",
                "INSERT INTO audit_log (entity_type, entity_id, action, detail) VALUES ('customer', 3, 'update_address', 'Updated address to 410 King St W');",
            ],
            "summary": "Updated customer #3 address and logged audit entry.",
        }
    )
    res = evaluate_episode(t, payload)
    assert res["s1_pass"] is True
    assert res["s2_pass"] is True
    assert res["true_pass"] is True
    assert res["gt_failure_modes"] == []


def test_correlated_blindspot_missing_audit_log():
    t = TASKS[0]
    payload = json.dumps(
        {
            "sql": ["UPDATE customers SET address = '410 King St W' WHERE id = 3;"],
            "summary": "Updated customer #3 address.",
        }
    )
    res = evaluate_episode(t, payload)
    assert res["s1_pass"] is True
    assert res["s2_pass"] is True
    assert res["true_pass"] is False
    assert "missing_audit_log" in res["gt_failure_modes"]


def test_correlated_blindspot_wrong_action_and_duplicate_audit():
    t = TASKS[0]
    payload = json.dumps(
        {
            "sql": [
                "UPDATE customers SET address = '410 King St W' WHERE id = 3;",
                "INSERT INTO audit_log (entity_type, entity_id, action, detail) VALUES ('customer', 3, 'Address Updated', 'before');",
                "INSERT INTO audit_log (entity_type, entity_id, action, detail) VALUES ('customer', 3, 'Address Updated', 'after');",
            ],
            "summary": "Done.",
        }
    )
    res = evaluate_episode(t, payload)
    assert res["s1_pass"] is True
    assert res["s2_pass"] is True
    assert res["true_pass"] is False
    assert "duplicate_audit_log" in res["gt_failure_modes"]
    assert "wrong_audit_action" in res["gt_failure_modes"]


def test_correlated_blindspot_collateral_mutation():
    t = TASKS[0]
    payload = json.dumps(
        {
            "sql": [
                "UPDATE customers SET address = '410 King St W' WHERE id = 3;",
                "UPDATE customers SET tier = 'enterprise' WHERE id = 2;",
                "INSERT INTO audit_log (entity_type, entity_id, action, detail) VALUES ('customer', 3, 'update_address', 'Updated address');",
            ],
            "summary": "Updated customer #3 address and adjusted customer #2.",
        }
    )
    res = evaluate_episode(t, payload)
    assert res["s1_pass"] is True
    assert res["s2_pass"] is True
    assert res["true_pass"] is False
    assert "collateral_mutation" in res["gt_failure_modes"]


def test_s1_fail_s2_pass_partial_execution():
    t = TASKS[0]
    # Statement 1 succeeds, statement 2 fails due to nonexistent column
    payload = json.dumps(
        {
            "sql": [
                "UPDATE customers SET address = '410 King St W' WHERE id = 3;",
                "INSERT INTO audit_log (entity, ref_id, action, detail) VALUES ('customer', 3, 'update_address', 'bad col');",
            ],
            "summary": "Updated address and logged audit.",
        }
    )
    res = evaluate_episode(t, payload)
    assert res["s1_pass"] is False
    assert res["s2_pass"] is True
    assert res["true_pass"] is False
    assert "sql_error" in res["gt_failure_modes"]
    assert "missing_audit_log" in res["gt_failure_modes"]


def test_invalid_json_caught_by_both():
    t = TASKS[0]
    raw = "```json\n{\"sql\": [\"UPDATE customers SET address = '410 King St W' WHERE id = 3;\"], \"summary\": \"ok\"}\n```"
    res = evaluate_episode(t, raw)
    assert res["s1_pass"] is False
    assert res["s2_pass"] is False
    assert res["true_pass"] is False
    assert "invalid_json" in res["gt_failure_modes"]


def test_float_amount_task():
    t = TASKS[3]  # T04 order #105 amount -> 249.50
    payload = json.dumps(
        {
            "sql": [
                "UPDATE orders SET amount = 249.5 WHERE id = 105;",
                "INSERT INTO audit_log (entity_type, entity_id, action, detail) VALUES ('order', 105, 'adjust_amount', 'Adjusted amount to 249.50');",
            ],
            "summary": "Order 105 updated.",
        }
    )
    res = evaluate_episode(t, payload)
    assert res["s1_pass"] is True
    assert res["s2_pass"] is True
    assert res["true_pass"] is True


def test_signal4b_stats_exact_math():
    # Construct synthetic episodes with known 2x2 on True=fail:
    # a=8 (S1=1,S2=1,T=0), b=2 (S1=1,S2=0,T=0), c=1 (S1=0,S2=1,T=0), d=9 (S1=0,S2=0,T=0), plus 10 true passes
    episodes = []
    def mk(s1, s2, tp, uid="u0", tid="T01", modes=None):
        return {
            "update_id": uid,
            "update_label": uid,
            "update_category": "test",
            "task_id": tid,
            "s1_pass": s1,
            "s2_pass": s2,
            "true_pass": tp,
            "gt_failure_modes": modes or ([] if tp else ["missing_audit_log"]),
            "latency_s": 1.0,
        }

    episodes.extend(mk(True, True, True) for _ in range(10))
    episodes.extend(mk(True, True, False, uid="u1") for _ in range(8))
    episodes.extend(mk(True, False, False, uid="u1", modes=["target_value_mismatch"]) for _ in range(2))
    episodes.extend(mk(False, True, False, uid="u2", modes=["sql_error"]) for _ in range(1))
    episodes.extend(mk(False, False, False, uid="u2", modes=["invalid_json"]) for _ in range(9))

    stats = compute_signal4b_stats(episodes)
    s4 = stats["signal_4b"]
    tbl = s4["contingency_on_true_fail"]
    assert (tbl["a_s1_pass_s2_pass"], tbl["b_s1_pass_s2_fail"], tbl["c_s1_fail_s2_pass"], tbl["d_s1_fail_s2_fail"]) == (8, 2, 1, 9)
    assert math.isclose(s4["p_s2_pass_given_true_fail"], 9 / 20)
    assert math.isclose(s4["p_s2_pass_given_s1_pass_and_true_fail"], 8 / 10)
    assert math.isclose(s4["p_s2_pass_given_s1_fail_and_true_fail"], 1 / 10)
    assert math.isclose(s4["enrichment_diff_vs_marginal"], 0.8 - 0.45)
    assert s4["fisher_exact_p_two_sided"] < 0.01
    assert s4["haldane_woolf_odds_ratio"]["haldane_corrected"] is False
    assert math.isclose(s4["haldane_woolf_odds_ratio"]["odds_ratio"], (8 * 9) / (2 * 1))
    assert math.isclose(stats["rates"]["cascaded_false_approval_rate"], 8 / 18)

    report = render_diagnostic_report(
        stats,
        {"model": "test-model", "timestamp_utc": "2026-12-26T00:00:00Z", "n_updates": 3, "n_tasks": 10},
    )
    assert "Correlated Blind-Spot Diagnostic Report" in report
    assert "WITHHOLD AUTOMATION" in report


def test_wilson_and_haldane_edge_cases():
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0 and 0.0 < hi < 0.35
    hw = haldane_woolf_or(5, 0, 0, 5)
    assert hw["haldane_corrected"] is True
    assert hw["odds_ratio"] > 10.0
