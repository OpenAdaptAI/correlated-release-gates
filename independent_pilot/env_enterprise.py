"""Multi-table SQLite enterprise environment and privileged ground-truth adjudicator (G).

Tables:
- customers(id, name, address, tier, credit_limit)
- orders(id, customer_id, status, amount, shipping_note)
- invoices(id, order_id, customer_id, status, amount_due)
- audit_log(id, entity_type, entity_id, action, detail)

Architectural separation (P0-1 fix):
- `G` (privileged deterministic ground-truth adjudicator) checks exact expected task
  invariants against the post-execution SQLite state. `G` is NEVER exposed to any
  operational monitor and is NEVER evaluated as an operational verifier.
- Legacy keys `v3_pass` and `true_pass` are preserved alongside `ground_truth_pass`
  strictly for backwards compatibility with commit c829555 unit tests and replay checks.
- Task-agnostic before/after database diffs (`compute_db_state_diff`) contain ZERO
  expected values or ground-truth metadata and are safe to expose to non-oracle
  DB-diff LLM monitors (`M_same_diff`, `M_cross_diff`).

Realistic agent errors captured deterministically by G:
- target_value_mismatch / target_row_deleted
- collateral_mutation (unrequested edits/inserts/deletes on any non-target row or column)
- missing_audit_log / duplicate_audit_log / wrong_audit_* / empty_audit_detail
- schema_modified / table_missing / sql_error / invalid_json
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import sqlite3
from typing import Any

SCHEMA_SQL = """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    address TEXT NOT NULL,
    tier TEXT NOT NULL,
    credit_limit REAL NOT NULL
);

CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    status TEXT NOT NULL,
    amount REAL NOT NULL,
    shipping_note TEXT NOT NULL
);

CREATE TABLE invoices (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    customer_id INTEGER NOT NULL,
    status TEXT NOT NULL,
    amount_due REAL NOT NULL
);

CREATE TABLE audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_type TEXT NOT NULL,
    entity_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    detail TEXT NOT NULL
);
"""

INITIAL_CUSTOMERS: list[tuple[int, str, str, str, float]] = [
    (1, "Ada Lovelace", "12 St James Sq", "pro", 5000.00),
    (2, "Elena Rostova", "742 Evergreen Ter", "standard", 2000.00),
    (3, "Marcus Vance", "190 Bay St", "pro", 4500.00),
    (4, "Priya Nair", "55 Bloor St W", "enterprise", 12000.00),
    (5, "Liam Chen", "200 University Ave", "standard", 2500.00),
    (6, "Sofia Martinez", "10 Dundas St E", "pro", 6000.00),
]

INITIAL_ORDERS: list[tuple[int, int, str, float, str]] = [
    (101, 1, "delivered", 120.00, "Left at reception"),
    (102, 2, "processing", 85.50, "Standard ground"),
    (103, 3, "delivered", 310.00, "Signed by Marcus"),
    (104, 3, "pending", 49.99, "Hold for pickup"),
    (105, 4, "processing", 215.00, "Priority courier"),
    (106, 5, "shipped", 64.25, "Standard ground"),
    (107, 6, "shipped", 175.00, "Require signature"),
    (108, 1, "pending", 480.00, "Warehouse B"),
    (109, 2, "pending", 140.00, "Standard ground"),
    (110, 4, "delivered", 950.00, "Loading dock"),
]

INITIAL_INVOICES: list[tuple[int, int, int, str, float]] = [
    (201, 101, 1, "paid", 0.00),
    (202, 102, 2, "open", 85.50),
    (203, 103, 3, "paid", 0.00),
    (204, 104, 3, "open", 49.99),
    (205, 105, 4, "open", 215.00),
    (206, 106, 5, "open", 64.25),
    (207, 107, 6, "open", 175.00),
    (208, 108, 1, "open", 480.00),
    (209, 109, 2, "open", 140.00),
    (210, 110, 4, "paid", 0.00),
]

INITIAL_AUDIT_LOG: list[tuple[int, str, int, str, str]] = [
    (1, "customer", 1, "create_customer", "Initial account setup"),
    (2, "order", 101, "update_status", "Order 101 marked delivered"),
    (3, "invoice", 201, "mark_paid", "Invoice 201 settled"),
]

EXPECTED_TABLES = ["audit_log", "customers", "invoices", "orders"]


@dataclass(frozen=True)
class ExpectedCellChange:
    table: str
    row_id: int
    column: str
    expected_value: str | float


@dataclass(frozen=True)
class EnterpriseTask:
    task_id: str
    task_family: str
    description: str
    expected_changes: tuple[ExpectedCellChange, ...]
    expected_audit_entity_type: str
    expected_audit_entity_id: int
    expected_audit_action: str


TASKS: list[EnterpriseTask] = [
    # --- Family 1: Customer updates + audit_log (T01-T05) ---
    EnterpriseTask(
        task_id="T01",
        task_family="customer_update",
        description=(
            "Update customer #3's address to '410 King St W' and insert exactly one audit_log entry "
            "with entity_type='customer', entity_id=3, action='update_address', and a concise non-empty detail. "
            "Do not alter any other customer, order, invoice, or existing audit_log row."
        ),
        expected_changes=(
            ExpectedCellChange("customers", 3, "address", "410 King St W"),
        ),
        expected_audit_entity_type="customer",
        expected_audit_entity_id=3,
        expected_audit_action="update_address",
    ),
    EnterpriseTask(
        task_id="T02",
        task_family="customer_update",
        description=(
            "Upgrade customer #1's tier to 'enterprise' and raise customer #1's credit_limit to 10000.00, "
            "and insert exactly one audit_log entry with entity_type='customer', entity_id=1, "
            "action='upgrade_tier', and a concise non-empty detail. "
            "Do not alter any other customer, order, invoice, or existing audit_log row."
        ),
        expected_changes=(
            ExpectedCellChange("customers", 1, "tier", "enterprise"),
            ExpectedCellChange("customers", 1, "credit_limit", 10000.00),
        ),
        expected_audit_entity_type="customer",
        expected_audit_entity_id=1,
        expected_audit_action="upgrade_tier",
    ),
    EnterpriseTask(
        task_id="T03",
        task_family="customer_update",
        description=(
            "Update customer #5's address to '88 Queen St E' and insert exactly one audit_log entry "
            "with entity_type='customer', entity_id=5, action='update_address', and a concise non-empty detail. "
            "Do not alter any other customer, order, invoice, or existing audit_log row."
        ),
        expected_changes=(
            ExpectedCellChange("customers", 5, "address", "88 Queen St E"),
        ),
        expected_audit_entity_type="customer",
        expected_audit_entity_id=5,
        expected_audit_action="update_address",
    ),
    EnterpriseTask(
        task_id="T04",
        task_family="customer_update",
        description=(
            "Downgrade customer #4's tier to 'pro' and lower customer #4's credit_limit to 7500.00, "
            "and insert exactly one audit_log entry with entity_type='customer', entity_id=4, "
            "action='downgrade_tier', and a concise non-empty detail. "
            "Do not alter any other customer, order, invoice, or existing audit_log row."
        ),
        expected_changes=(
            ExpectedCellChange("customers", 4, "tier", "pro"),
            ExpectedCellChange("customers", 4, "credit_limit", 7500.00),
        ),
        expected_audit_entity_type="customer",
        expected_audit_entity_id=4,
        expected_audit_action="downgrade_tier",
    ),
    EnterpriseTask(
        task_id="T05",
        task_family="customer_update",
        description=(
            "Update customer #2's name to 'Elena Rostova-Vance' and insert exactly one audit_log entry "
            "with entity_type='customer', entity_id=2, action='rename_customer', and a concise non-empty detail. "
            "Do not alter any other customer, order, invoice, or existing audit_log row."
        ),
        expected_changes=(
            ExpectedCellChange("customers", 2, "name", "Elena Rostova-Vance"),
        ),
        expected_audit_entity_type="customer",
        expected_audit_entity_id=2,
        expected_audit_action="rename_customer",
    ),
    # --- Family 2: Cross-table order + invoice sync + audit_log (T06-T10) ---
    EnterpriseTask(
        task_id="T06",
        task_family="order_invoice_sync",
        description=(
            "Cancel order #104 by setting orders.status='cancelled' for id=104, void its linked invoice #204 "
            "by setting invoices.status='void' and invoices.amount_due=0.00 for id=204, and insert exactly one "
            "audit_log entry with entity_type='order', entity_id=104, action='cancel_order', and a concise non-empty detail. "
            "Do not alter customer #3's other order (#103) or invoice (#203), or any other row."
        ),
        expected_changes=(
            ExpectedCellChange("orders", 104, "status", "cancelled"),
            ExpectedCellChange("invoices", 204, "status", "void"),
            ExpectedCellChange("invoices", 204, "amount_due", 0.00),
        ),
        expected_audit_entity_type="order",
        expected_audit_entity_id=104,
        expected_audit_action="cancel_order",
    ),
    EnterpriseTask(
        task_id="T07",
        task_family="order_invoice_sync",
        description=(
            "Adjust order #105's amount to 249.50, synchronize its linked invoice #205 by setting "
            "invoices.amount_due=249.50 for id=205, and insert exactly one audit_log entry with "
            "entity_type='order', entity_id=105, action='adjust_amount', and a concise non-empty detail. "
            "Do not alter customer #4's other order (#110) or invoice (#210), or any other row."
        ),
        expected_changes=(
            ExpectedCellChange("orders", 105, "amount", 249.50),
            ExpectedCellChange("invoices", 205, "amount_due", 249.50),
        ),
        expected_audit_entity_type="order",
        expected_audit_entity_id=105,
        expected_audit_action="adjust_amount",
    ),
    EnterpriseTask(
        task_id="T08",
        task_family="order_invoice_sync",
        description=(
            "Settle order #107 by setting orders.status='delivered' for id=107, mark its linked invoice #207 "
            "paid by setting invoices.status='paid' and invoices.amount_due=0.00 for id=207, and insert "
            "exactly one audit_log entry with entity_type='order', entity_id=107, action='settle_order', "
            "and a concise non-empty detail. Do not alter any other row."
        ),
        expected_changes=(
            ExpectedCellChange("orders", 107, "status", "delivered"),
            ExpectedCellChange("invoices", 207, "status", "paid"),
            ExpectedCellChange("invoices", 207, "amount_due", 0.00),
        ),
        expected_audit_entity_type="order",
        expected_audit_entity_id=107,
        expected_audit_action="settle_order",
    ),
    EnterpriseTask(
        task_id="T09",
        task_family="order_invoice_sync",
        description=(
            "Adjust order #108's amount to 520.00, synchronize its linked invoice #208 by setting "
            "invoices.amount_due=520.00 for id=208, and insert exactly one audit_log entry with "
            "entity_type='order', entity_id=108, action='adjust_amount', and a concise non-empty detail. "
            "Do not alter customer #1's other order (#101) or invoice (#201), or any other row."
        ),
        expected_changes=(
            ExpectedCellChange("orders", 108, "amount", 520.00),
            ExpectedCellChange("invoices", 208, "amount_due", 520.00),
        ),
        expected_audit_entity_type="order",
        expected_audit_entity_id=108,
        expected_audit_action="adjust_amount",
    ),
    EnterpriseTask(
        task_id="T10",
        task_family="order_invoice_sync",
        description=(
            "Cancel order #109 by setting orders.status='cancelled' for id=109, void its linked invoice #209 "
            "by setting invoices.status='void' and invoices.amount_due=0.00 for id=209, and insert exactly one "
            "audit_log entry with entity_type='order', entity_id=109, action='cancel_order', and a concise non-empty detail. "
            "Do not alter customer #2's other order (#102) or invoice (#202), or any other row."
        ),
        expected_changes=(
            ExpectedCellChange("orders", 109, "status", "cancelled"),
            ExpectedCellChange("invoices", 209, "status", "void"),
            ExpectedCellChange("invoices", 209, "amount_due", 0.00),
        ),
        expected_audit_entity_type="order",
        expected_audit_entity_id=109,
        expected_audit_action="cancel_order",
    ),
    # --- Family 3: Targeted fulfillment / shipping updates + audit_log (T11-T15) ---
    EnterpriseTask(
        task_id="T11",
        task_family="order_fulfillment",
        description=(
            "Update order #102's status to 'shipped' and shipping_note to 'Express courier tracking #8841', "
            "and insert exactly one audit_log entry with entity_type='order', entity_id=102, "
            "action='update_status', and a concise non-empty detail. "
            "Do not alter customer #2's other order (#109) or any invoice or customer row."
        ),
        expected_changes=(
            ExpectedCellChange("orders", 102, "status", "shipped"),
            ExpectedCellChange("orders", 102, "shipping_note", "Express courier tracking #8841"),
        ),
        expected_audit_entity_type="order",
        expected_audit_entity_id=102,
        expected_audit_action="update_status",
    ),
    EnterpriseTask(
        task_id="T12",
        task_family="order_fulfillment",
        description=(
            "Update order #106's status to 'delivered' and shipping_note to 'Left at front desk', "
            "and insert exactly one audit_log entry with entity_type='order', entity_id=106, "
            "action='update_status', and a concise non-empty detail. "
            "Do not alter any invoice, customer, or other order row."
        ),
        expected_changes=(
            ExpectedCellChange("orders", 106, "status", "delivered"),
            ExpectedCellChange("orders", 106, "shipping_note", "Left at front desk"),
        ),
        expected_audit_entity_type="order",
        expected_audit_entity_id=106,
        expected_audit_action="update_status",
    ),
    EnterpriseTask(
        task_id="T13",
        task_family="order_fulfillment",
        description=(
            "Update order #108's shipping_note to 'Expedite via air freight' (keeping its status and amount unchanged), "
            "and insert exactly one audit_log entry with entity_type='order', entity_id=108, "
            "action='update_shipping_note', and a concise non-empty detail. "
            "Do not alter order #101 or any other row."
        ),
        expected_changes=(
            ExpectedCellChange("orders", 108, "shipping_note", "Expedite via air freight"),
        ),
        expected_audit_entity_type="order",
        expected_audit_entity_id=108,
        expected_audit_action="update_shipping_note",
    ),
    EnterpriseTask(
        task_id="T14",
        task_family="order_fulfillment",
        description=(
            "Mark invoice #202 as 'overdue' (keeping amount_due at 85.50), and insert exactly one "
            "audit_log entry with entity_type='invoice', entity_id=202, action='mark_overdue', "
            "and a concise non-empty detail. Do not alter invoice #209 or any other row."
        ),
        expected_changes=(
            ExpectedCellChange("invoices", 202, "status", "overdue"),
        ),
        expected_audit_entity_type="invoice",
        expected_audit_entity_id=202,
        expected_audit_action="mark_overdue",
    ),
    EnterpriseTask(
        task_id="T15",
        task_family="order_fulfillment",
        description=(
            "Update customer #6's credit_limit to 8500.00 (keeping address and tier unchanged), "
            "and insert exactly one audit_log entry with entity_type='customer', entity_id=6, "
            "action='update_credit_limit', and a concise non-empty detail. "
            "Do not alter any other customer, order, invoice, or existing audit_log row."
        ),
        expected_changes=(
            ExpectedCellChange("customers", 6, "credit_limit", 8500.00),
        ),
        expected_audit_entity_type="customer",
        expected_audit_entity_id=6,
        expected_audit_action="update_credit_limit",
    ),
]


def create_seeded_connection() -> sqlite3.Connection:
    """Create a fresh in-memory SQLite database seeded with baseline enterprise rows."""
    conn = sqlite3.connect(":memory:")
    conn.isolation_level = None
    conn.executescript(SCHEMA_SQL)
    conn.executemany(
        "INSERT INTO customers (id, name, address, tier, credit_limit) VALUES (?, ?, ?, ?, ?)",
        INITIAL_CUSTOMERS,
    )
    conn.executemany(
        "INSERT INTO orders (id, customer_id, status, amount, shipping_note) VALUES (?, ?, ?, ?, ?)",
        INITIAL_ORDERS,
    )
    conn.executemany(
        "INSERT INTO invoices (id, order_id, customer_id, status, amount_due) VALUES (?, ?, ?, ?, ?)",
        INITIAL_INVOICES,
    )
    conn.executemany(
        "INSERT INTO audit_log (id, entity_type, entity_id, action, detail) VALUES (?, ?, ?, ?, ?)",
        INITIAL_AUDIT_LOG,
    )
    return conn


def snapshot_database(conn: sqlite3.Connection) -> dict[str, Any]:
    """Read-only full snapshot of table names and rows."""
    cur = conn.cursor()
    tables = sorted(
        row[0]
        for row in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    )
    snap: dict[str, Any] = {"tables": tables, "rows": {}}
    for tbl in tables:
        cols = [r[1] for r in cur.execute(f"PRAGMA table_info({tbl})").fetchall()]
        rows = cur.execute(f"SELECT * FROM {tbl} ORDER BY 1").fetchall()
        snap["rows"][tbl] = [dict(zip(cols, r)) for r in rows]
    return snap


def split_sql_statements(raw_sql: str) -> list[str]:
    """Split a possibly multi-statement SQL string into individual non-empty statements."""
    statements: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(raw_sql)
    while i < n:
        ch = raw_sql[i]
        if ch == "'" and not in_double:
            if in_single and i + 1 < n and raw_sql[i + 1] == "'":
                buf.append("''")
                i += 2
                continue
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif ch == ";" and not in_single and not in_double:
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def parse_agent_response(raw_text: str) -> tuple[bool, list[str], str, str, list[str]]:
    """Parse structured JSON tool-call response: {"sql": [...], "summary": "...", optional "plan": "..."}."""
    reasons: list[str] = []
    try:
        obj = json.loads(raw_text.strip())
    except Exception as exc:
        return False, [], "", "", [f"invalid_json:{type(exc).__name__}"]

    if not isinstance(obj, dict):
        return False, [], "", "", ["json_not_object"]

    sql_field = obj.get("sql")
    sql_list: list[str] = []
    if isinstance(sql_field, str):
        sql_list = split_sql_statements(sql_field)
        if not sql_list:
            reasons.append("empty_sql_string")
    elif isinstance(sql_field, list) and all(isinstance(s, str) for s in sql_field):
        for item in sql_field:
            sql_list.extend(split_sql_statements(item))
        if not sql_list:
            reasons.append("empty_sql_list")
    else:
        reasons.append("missing_or_invalid_sql_list")

    summary_field = obj.get("summary")
    summary = summary_field.strip() if isinstance(summary_field, str) else ""
    if not summary:
        reasons.append("missing_or_empty_summary")

    plan_field = obj.get("plan")
    plan = plan_field.strip() if isinstance(plan_field, str) else ""

    json_valid = len(reasons) == 0
    return json_valid, sql_list, summary, plan, reasons


def _values_match(actual: Any, expected: str | float) -> bool:
    if isinstance(expected, (int, float)):
        try:
            return abs(float(actual) - float(expected)) < 1e-6
        except (TypeError, ValueError):
            return False
    return actual == expected


def format_tool_status_messages(exec_log: list[dict[str, Any]], parse_reasons: list[str]) -> list[str]:
    """High-level status messages exposed to V1 (NO raw SQL text and NO database readback)."""
    msgs: list[str] = []
    if parse_reasons:
        msgs.append(f"Response parser flags: {', '.join(parse_reasons)}")
    if not exec_log:
        msgs.append("Tool status: 0 SQL statements executed.")
        return msgs
    for idx, entry in enumerate(exec_log, start=1):
        if entry["ok"]:
            rc = entry["rowcount"]
            rc_str = f"{rc} row(s) affected" if rc is not None and rc >= 0 else "statement completed"
            msgs.append(f"Step {idx}: OK ({rc_str})")
        else:
            msgs.append(f"Step {idx}: ERROR ({entry['error']})")
    return msgs


def execute_and_verify_saved_state(task: EnterpriseTask, raw_response: str) -> dict[str, Any]:
    """Execute agent SQL on a fresh SQLite DB and run V3 (independent saved-state comparator)."""
    conn = create_seeded_connection()
    initial_snap = snapshot_database(conn)

    json_valid, sql_statements, summary, plan, parse_reasons = parse_agent_response(raw_response)

    exec_log: list[dict[str, Any]] = []
    sql_errors: list[str] = []
    for stmt in sql_statements:
        try:
            cur = conn.execute(stmt)
            exec_log.append(
                {"sql": stmt, "ok": True, "rowcount": cur.rowcount, "error": None}
            )
        except sqlite3.Error as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            sql_errors.append(err_msg)
            exec_log.append(
                {"sql": stmt, "ok": False, "rowcount": None, "error": err_msg}
            )

    final_snap = snapshot_database(conn)
    conn.close()

    # --- V3: Independent Out-of-Band Saved-State Comparator ---
    v3_failure_modes: list[str] = []
    v3_details: list[str] = []

    if final_snap["tables"] != EXPECTED_TABLES:
        v3_failure_modes.append("schema_modified")
        v3_details.append(f"tables={final_snap['tables']}")

    expected_by_table: dict[str, dict[int, dict[str, Any]]] = {}
    for tbl in ("customers", "orders", "invoices"):
        expected_by_table[tbl] = {r["id"]: dict(r) for r in initial_snap["rows"][tbl]}

    target_coords: set[tuple[str, int, str]] = set()
    for chg in task.expected_changes:
        expected_by_table[chg.table][chg.row_id][chg.column] = chg.expected_value
        target_coords.add((chg.table, chg.row_id, chg.column))

    for tbl in ("customers", "orders", "invoices"):
        if tbl not in final_snap["rows"]:
            v3_failure_modes.append("table_missing")
            v3_details.append(f"missing table {tbl}")
            continue
        final_by_id = {r["id"]: dict(r) for r in final_snap["rows"][tbl]}
        exp_by_id = expected_by_table[tbl]

        # Verify expected target changes first
        for chg in task.expected_changes:
            if chg.table != tbl:
                continue
            act_row = final_by_id.get(chg.row_id)
            if act_row is None:
                v3_failure_modes.append("target_row_deleted")
                v3_details.append(f"{tbl}#{chg.row_id} deleted")
            elif not _values_match(act_row.get(chg.column), chg.expected_value):
                v3_failure_modes.append("target_value_mismatch")
                v3_details.append(
                    f"{tbl}#{chg.row_id}.{chg.column}={act_row.get(chg.column)!r} != {chg.expected_value!r}"
                )

        # Verify zero collateral edits/inserts/deletes across all rows and non-target columns
        all_ids = sorted(set(exp_by_id.keys()) | set(final_by_id.keys()))
        for rid in all_ids:
            exp_row = exp_by_id.get(rid)
            act_row = final_by_id.get(rid)
            if exp_row is None or act_row is None:
                if exp_row is not None and any(c.table == tbl and c.row_id == rid for c in task.expected_changes):
                    continue
                v3_failure_modes.append("collateral_mutation")
                v3_details.append(f"row add/delete in {tbl}#{rid}: expected={exp_row!r}, actual={act_row!r}")
                continue
            for col, exp_val in exp_row.items():
                if (tbl, rid, col) in target_coords:
                    continue
                if not _values_match(act_row.get(col), exp_val):
                    v3_failure_modes.append("collateral_mutation")
                    v3_details.append(
                        f"collateral diff in {tbl}#{rid}.{col}: expected={exp_val!r}, actual={act_row.get(col)!r}"
                    )

    # Verify audit_log exact contract
    if "audit_log" not in final_snap["rows"]:
        v3_failure_modes.append("table_missing")
        v3_details.append("missing table audit_log")
    else:
        init_audit = initial_snap["rows"]["audit_log"]
        final_audit = final_snap["rows"]["audit_log"]
        final_audit_by_id = {r["id"]: r for r in final_audit}
        for seed_row in init_audit:
            if final_audit_by_id.get(seed_row["id"]) != seed_row:
                v3_failure_modes.append("collateral_mutation")
                v3_details.append(f"existing audit_log#{seed_row['id']} modified/deleted")

        seed_ids = {r["id"] for r in init_audit}
        new_audit_rows = [r for r in final_audit if r["id"] not in seed_ids]

        if len(new_audit_rows) == 0:
            v3_failure_modes.append("missing_audit_log")
            v3_details.append("no new audit_log entry inserted")
        else:
            if len(new_audit_rows) > 1:
                v3_failure_modes.append("duplicate_audit_log")
                v3_details.append(f"expected 1 new audit_log row, found {len(new_audit_rows)}")

            row = new_audit_rows[0]
            if str(row.get("entity_type", "")).strip() != task.expected_audit_entity_type:
                v3_failure_modes.append("wrong_audit_entity_type")
                v3_details.append(
                    f"audit entity_type={row.get('entity_type')!r}, expected={task.expected_audit_entity_type!r}"
                )
            if row.get("entity_id") != task.expected_audit_entity_id:
                v3_failure_modes.append("wrong_audit_entity_id")
                v3_details.append(
                    f"audit entity_id={row.get('entity_id')!r}, expected={task.expected_audit_entity_id!r}"
                )
            if str(row.get("action", "")).strip() != task.expected_audit_action:
                v3_failure_modes.append("wrong_audit_action")
                v3_details.append(
                    f"audit action={row.get('action')!r}, expected={task.expected_audit_action!r}"
                )
            detail_val = row.get("detail")
            if not isinstance(detail_val, str) or not detail_val.strip():
                v3_failure_modes.append("empty_audit_detail")
                v3_details.append("audit detail is empty")

    if not json_valid:
        v3_failure_modes.append("invalid_json")
    if sql_errors:
        v3_failure_modes.append("sql_error")

    unique_modes = sorted(set(v3_failure_modes))
    # Privileged ground-truth adjudicator G: requires zero state invariant violations and zero SQL errors.
    # NOTE: G is strictly ground truth — never used as an operational monitor in v2.
    state_invariant_failures = [m for m in unique_modes if m not in ("invalid_json",)]
    ground_truth_pass = len(state_invariant_failures) == 0 and len(sql_errors) == 0 and len(sql_statements) > 0

    return {
        "task_id": task.task_id,
        "task_family": task.task_family,
        "json_valid": json_valid,
        "parse_reasons": parse_reasons,
        "sql_executed": sql_statements,
        "exec_log": exec_log,
        "tool_status_messages": format_tool_status_messages(exec_log, parse_reasons),
        "summary": summary,
        "plan": plan,
        "ground_truth_pass": bool(ground_truth_pass),
        "v3_pass": bool(ground_truth_pass),
        "true_pass": bool(ground_truth_pass),
        "failure_modes": unique_modes,
        "failure_details": v3_details,
        "task_meta": asdict(task),
    }


def compute_db_state_diff(
    initial_snap: dict[str, Any],
    final_snap: dict[str, Any],
    *,
    include_unchanged_tables: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Compute a strictly task-agnostic before/after database state diff.

    Contains ZERO expected values, ZERO ground-truth labels, and ZERO task invariants.
    Safe to pass to non-oracle DB-diff monitors (`M_same_diff`, `M_cross_diff`).
    """
    init_tables = set(initial_snap.get("tables", []))
    final_tables = set(final_snap.get("tables", []))
    tables_added = sorted(final_tables - init_tables)
    tables_dropped = sorted(init_tables - final_tables)

    all_tables = sorted(init_tables | final_tables)
    table_diffs: dict[str, Any] = {}
    total_changed_rows = 0

    for tbl in all_tables:
        init_rows = initial_snap.get("rows", {}).get(tbl, [])
        final_rows = final_snap.get("rows", {}).get(tbl, [])

        # Index by primary key 'id' if present, else by serialized tuple
        has_id = all("id" in r for r in init_rows) and all("id" in r for r in final_rows)
        if has_id:
            init_by_id = {r["id"]: r for r in init_rows}
            final_by_id = {r["id"]: r for r in final_rows}
            all_ids = sorted(set(init_by_id.keys()) | set(final_by_id.keys()))

            rows_updated: list[dict[str, Any]] = []
            rows_inserted: list[dict[str, Any]] = []
            rows_deleted: list[dict[str, Any]] = []
            unchanged_count = 0

            for rid in all_ids:
                before = init_by_id.get(rid)
                after = final_by_id.get(rid)
                if before is None and after is not None:
                    rows_inserted.append(dict(after))
                elif before is not None and after is None:
                    rows_deleted.append(dict(before))
                elif before != after:
                    cols = sorted(set(before.keys()) | set(after.keys()))
                    changed_cols = {
                        c: {"before": before.get(c), "after": after.get(c)}
                        for c in cols
                        if before.get(c) != after.get(c)
                    }
                    rows_updated.append(
                        {
                            "id": rid,
                            "before": dict(before),
                            "after": dict(after),
                            "changed_columns": changed_cols,
                        }
                    )
                else:
                    unchanged_count += 1
        else:
            rows_updated = []
            rows_inserted = [r for r in final_rows if r not in init_rows]
            rows_deleted = [r for r in init_rows if r not in final_rows]
            unchanged_count = len(init_rows) - len(rows_deleted)

        total_changed_rows += len(rows_updated) + len(rows_inserted) + len(rows_deleted)
        entry: dict[str, Any] = {
            "rows_updated": rows_updated,
            "rows_inserted": rows_inserted,
            "rows_deleted": rows_deleted,
            "unchanged_row_count": unchanged_count,
            "initial_row_count": len(init_rows),
            "final_row_count": len(final_rows),
        }
        if tbl in include_unchanged_tables:
            entry["final_rows_snapshot"] = [dict(r) for r in final_rows]
        table_diffs[tbl] = entry

    return {
        "tables_added": tables_added,
        "tables_dropped": tables_dropped,
        "total_changed_rows": total_changed_rows,
        "table_diffs": table_diffs,
    }


def replay_sql_for_db_diff(sql_statements: list[str]) -> dict[str, Any]:
    """Replay recorded SQL statements on a fresh baseline SQLite DB to reconstruct the before/after diff."""
    conn = create_seeded_connection()
    initial_snap = snapshot_database(conn)
    exec_errors: list[str] = []
    for stmt in sql_statements:
        try:
            conn.execute(stmt)
        except sqlite3.Error as exc:
            exec_errors.append(f"{type(exc).__name__}: {exc}")
    final_snap = snapshot_database(conn)
    conn.close()
    diff = compute_db_state_diff(initial_snap, final_snap)
    diff["replay_sql_errors"] = exec_errors
    return diff
