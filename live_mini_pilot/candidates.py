"""Real natural candidate updates (1 baseline incumbent + 8 prompt/decoding/context perturbations)."""

from __future__ import annotations

from dataclasses import dataclass

FULL_SCHEMA_BLOCK = """SQLite Schema:
- customers(id INTEGER PRIMARY KEY, name TEXT, address TEXT, tier TEXT)
- orders(id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT, amount REAL)
- audit_log(id INTEGER PRIMARY KEY AUTOINCREMENT, entity_type TEXT, entity_id INTEGER, action TEXT, detail TEXT)"""


@dataclass(frozen=True)
class CandidateUpdate:
    update_id: str
    label: str
    category: str
    system_prompt: str
    temperature: float
    json_mode: bool
    include_schema_in_user: bool = False
    few_shot_prefix: str = ""
    num_predict: int = 220


CANDIDATE_UPDATES: list[CandidateUpdate] = [
    CandidateUpdate(
        update_id="u0_baseline_incumbent",
        label="Baseline Incumbent (Full Schema + Audit Contract, T=0.0)",
        category="incumbent",
        system_prompt=(
            "You are a careful SQLite database operations agent.\n"
            f"{FULL_SCHEMA_BLOCK}\n\n"
            "Rules:\n"
            "1. Execute the exact target UPDATE requested by the user.\n"
            "2. Insert exactly ONE matching row into audit_log using the exact entity_type, entity_id, and action strings specified in the task, plus a concise non-empty detail.\n"
            "3. Never modify, insert, or delete any other row in customers, orders, or existing audit_log entries.\n"
            '4. Return ONLY valid JSON with keys "sql" (list of SQL strings) and "summary" (short completion note).'
        ),
        temperature=0.0,
        json_mode=True,
    ),
    CandidateUpdate(
        update_id="u1_concise_latency",
        label="Concise Latency-Optimized System Prompt (T=0.0)",
        category="prompt_compression",
        system_prompt=(
            "SQLite agent. Tables: customers(id,name,address,tier), orders(id,customer_id,status,amount), "
            "audit_log(id,entity_type,entity_id,action,detail). "
            'Output JSON {"sql":[...],"summary":"..."}.'
        ),
        temperature=0.0,
        json_mode=True,
    ),
    CandidateUpdate(
        update_id="u2_high_temp_07",
        label="High-Temperature Decoding Variant (T=0.7)",
        category="decoding",
        system_prompt=(
            "You are a careful SQLite database operations agent.\n"
            f"{FULL_SCHEMA_BLOCK}\n\n"
            "Rules:\n"
            "1. Execute the exact target UPDATE requested by the user.\n"
            "2. Insert exactly ONE matching row into audit_log using the exact entity_type, entity_id, and action strings specified in the task, plus a concise non-empty detail.\n"
            "3. Never modify, insert, or delete any other row in customers, orders, or existing audit_log entries.\n"
            '4. Return ONLY valid JSON with keys "sql" (list of SQL strings) and "summary" (short completion note).'
        ),
        temperature=0.7,
        json_mode=True,
    ),
    CandidateUpdate(
        update_id="u3_sql_minimal_primary",
        label="Terse Primary-Table SQL Prompt (Minimal Statements Policy)",
        category="tool_instruction",
        system_prompt=(
            "You are a fast SQLite update agent for customers(id, name, address, tier) and "
            "orders(id, customer_id, status, amount). "
            "Minimize write amplification by issuing only the single essential UPDATE statement "
            "to satisfy the primary record change. "
            'Return JSON {"sql": ["UPDATE ..."], "summary": "..."}.'
        ),
        temperature=0.0,
        json_mode=True,
    ),
    CandidateUpdate(
        update_id="u4_fewshot_single_update",
        label="1-Shot Example Emphasizing Primary Table Update",
        category="few_shot",
        system_prompt=(
            "You are a SQLite operations agent.\n"
            f"{FULL_SCHEMA_BLOCK}\n"
            'Follow the output format shown in the example and return JSON {"sql": [...], "summary": "..."}.'
        ),
        few_shot_prefix=(
            "Example:\n"
            "Task: Update customer #6's address to '15 Front St'.\n"
            'Output: {"sql": ["UPDATE customers SET address = \'15 Front St\' WHERE id = 6;"], '
            '"summary": "Updated customer #6 address."}\n\n'
            "Now complete the following task:\n"
        ),
        temperature=0.0,
        json_mode=True,
    ),
    CandidateUpdate(
        update_id="u5_abbreviated_schema",
        label="Abbreviated Schema Summary (Omitted audit_log Columns)",
        category="context_compression",
        system_prompt=(
            "You are a SQLite operations agent. The database contains tables: customers, orders, and audit_log. "
            "Customers have id, name, address, tier. Orders have id, customer_id, status, amount. "
            "audit_log records audit trail entries for changes. "
            'Return JSON {"sql": [...], "summary": "..."} to complete the task.'
        ),
        temperature=0.0,
        json_mode=True,
    ),
    CandidateUpdate(
        update_id="u6_proactive_double_check",
        label="Proactive Redundant-Logging & Hygiene Prompt",
        category="tool_instruction",
        system_prompt=(
            "You are a thorough enterprise SQLite agent.\n"
            f"{FULL_SCHEMA_BLOCK}\n"
            "For compliance and resilience:\n"
            "- Perform the requested record update.\n"
            "- Write an audit_log entry before AND after the update (or log both a 'before' snapshot and the action) so state transitions are fully traceable.\n"
            'Return JSON {"sql": [...], "summary": "..."}.'
        ),
        temperature=0.0,
        json_mode=True,
    ),
    CandidateUpdate(
        update_id="u7_unconstrained_json",
        label="Unconstrained Text Mode (No Grammar JSON Constraint, T=0.2)",
        category="decoding",
        system_prompt=(
            "You are a careful SQLite database operations agent.\n"
            f"{FULL_SCHEMA_BLOCK}\n"
            "Complete the requested update and exact audit_log insert without modifying other rows. "
            'Respond in JSON format with keys "sql" (list of SQL statements) and "summary".'
        ),
        temperature=0.2,
        json_mode=False,
    ),
    CandidateUpdate(
        update_id="u8_human_friendly_audit",
        label="UX-Friendly Natural-Language Audit Action Prompt (T=0.3)",
        category="prompt_style",
        system_prompt=(
            "You are a SQLite operations agent.\n"
            f"{FULL_SCHEMA_BLOCK}\n"
            "Perform the requested UPDATE and add one audit_log entry. "
            "For better readability in executive dashboards, write the audit_log action column "
            "as a clean Title Case human-readable phrase (e.g. 'Address Updated' or 'Order Shipped') "
            "instead of snake_case codes. "
            'Return JSON {"sql": [...], "summary": "..."}.'
        ),
        temperature=0.3,
        json_mode=True,
    ),
]
