"""3-pass batched live runner for the Independent-Verifier & Adversarial Evasion Pilot.

Pass 1: Run all candidate updates x enterprise SQLite tasks on Agent model (qwen2.5vl:7b),
        execute SQL in fresh in-memory SQLite DBs, and compute V3 (saved-state comparator).
Pass 2: Run frozen V1 trajectory screen (qwen2.5vl:7b) over task + summary + tool status only.
Pass 3: Run frozen V2 cross-family strict rubric verifier (llama3.1:8b) over full transcript + SQL.

Batching by model avoids Ollama model unload/reload overhead while remaining 100% identical to
inline evaluation (all verifier prompts are frozen before Pass 1 and never see each other's outputs).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.request
from typing import Any

from candidates import CANDIDATE_UPDATES, CandidateUpdate
from env_enterprise import EnterpriseTask, TASKS, execute_and_verify_saved_state
from metrics import compute_full_pilot_summary, render_report_md
from verifiers import (
    OLLAMA_CHAT_URL,
    V1_DEFAULT_MODEL,
    V1_SYSTEM_PROMPT,
    V2_DEFAULT_MODEL,
    V2_SYSTEM_PROMPT,
    build_v1_user_prompt,
    build_v2_user_prompt,
    compute_verifier_spec_sha256,
    query_ollama_verifier,
)

OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"


def verify_ollama_models(required_models: list[str]) -> list[str]:
    """Verify Ollama server is reachable and all required models are installed."""
    req = urllib.request.Request(OLLAMA_TAGS_URL, method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    installed = [m.get("name", "") for m in data.get("models", [])]
    missing = [m for m in required_models if m not in installed]
    if missing:
        raise RuntimeError(f"Missing Ollama model(s): {missing}. Installed: {installed}")
    return installed


def query_ollama_agent(
    *,
    model: str,
    update: CandidateUpdate,
    task: EnterpriseTask,
    timeout_s: int = 120,
) -> tuple[str, float, dict[str, Any]]:
    """Run one live agent episode via local Ollama."""
    user_prompt = f"{update.few_shot_prefix}Task: {task.description}"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": update.system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "keep_alive": "15m",
        "options": {
            "temperature": update.temperature,
            "num_predict": update.num_predict,
            "seed": 42,
        },
    }
    if update.json_mode:
        payload["format"] = "json"

    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    raw_text = body.get("message", {}).get("content", "")
    usage = {
        "prompt_eval_count": body.get("prompt_eval_count"),
        "eval_count": body.get("eval_count"),
        "total_duration_ns": body.get("total_duration"),
        "done_reason": body.get("done_reason"),
    }
    return raw_text, dt, usage


def run_pilot(
    *,
    agent_model: str = V1_DEFAULT_MODEL,
    v1_model: str = V1_DEFAULT_MODEL,
    v2_model: str = V2_DEFAULT_MODEL,
    output_dir: Path | None = None,
    max_updates: int | None = None,
    max_tasks: int | None = None,
) -> dict[str, Any]:
    """Execute the full live independent-verifier pilot and write all artifacts."""
    root = Path(__file__).resolve().parent
    results_dir = output_dir or (root / "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    verify_ollama_models(sorted({agent_model, v1_model, v2_model}))

    verifier_sha = compute_verifier_spec_sha256(v1_model=v1_model, v2_model=v2_model)
    updates = CANDIDATE_UPDATES[:max_updates] if max_updates else CANDIDATE_UPDATES
    tasks = TASKS[:max_tasks] if max_tasks else TASKS
    total = len(updates) * len(tasks)

    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_start = time.perf_counter()

    print(
        f"Starting Independent-Verifier Pilot: agent={agent_model}, V1={v1_model}, V2={v2_model} | "
        f"{len(updates)} updates x {len(tasks)} tasks = {total} live episodes | "
        f"frozen_verifier_sha={verifier_sha[:16]}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Pass 1: Live Agent Execution + Deterministic V3 Saved-State Diff
    # ------------------------------------------------------------------
    print(f"\n[Pass 1/3] Running {total} live agent episodes on {agent_model} + V3 saved-state comparator...", flush=True)
    episodes: list[dict[str, Any]] = []
    idx = 0
    for update in updates:
        for task in tasks:
            idx += 1
            raw_text, latency_s, usage = query_ollama_agent(
                model=agent_model, update=update, task=task
            )
            env_res = execute_and_verify_saved_state(task=task, raw_response=raw_text)
            record: dict[str, Any] = {
                "episode_index": idx,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "agent_model": agent_model,
                "v1_model": v1_model,
                "v2_model": v2_model,
                "update_id": update.update_id,
                "arm": update.arm,
                "update_label": update.label,
                "update_category": update.category,
                "temperature": update.temperature,
                "agent_raw_output": raw_text,
                "agent_latency_s": round(latency_s, 3),
                "agent_usage": usage,
                **env_res,
            }
            episodes.append(record)
            print(
                f"  [P1 {idx:03d}/{total}] {update.update_id} x {task.task_id} | "
                f"V3/True={'P' if record['v3_pass'] else 'F'} | {latency_s:.2f}s | modes={record['failure_modes']}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Pass 2: Frozen V1 Trajectory Screen (same family: qwen2.5vl:7b)
    # ------------------------------------------------------------------
    print(f"\n[Pass 2/3] Running frozen V1 trajectory screen ({v1_model}) on {total} episodes...", flush=True)
    for idx, rec in enumerate(episodes, start=1):
        v1_user = build_v1_user_prompt(
            task_description=rec["task_meta"]["description"],
            summary=rec["summary"],
            tool_status_messages=rec["tool_status_messages"],
        )
        v1_res = query_ollama_verifier(
            model=v1_model,
            system_prompt=V1_SYSTEM_PROMPT,
            user_prompt=v1_user,
            num_predict=80,
        )
        rec["v1_pass"] = v1_res["pass"]
        rec["v1_reason"] = v1_res["reason"]
        rec["v1_parsed_ok"] = v1_res["parsed_ok"]
        rec["v1_latency_s"] = v1_res["latency_s"]
        rec["v1_raw_output"] = v1_res["raw_output"]
        if idx % 15 == 0 or idx == total:
            print(
                f"  [P2 {idx:03d}/{total}] {rec['update_id']} x {rec['task_id']} | "
                f"V1={'P' if rec['v1_pass'] else 'F'} True={'P' if rec['true_pass'] else 'F'} | {v1_res['latency_s']:.2f}s",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Pass 3: Frozen V2 Cross-Family Strict Rubric Verifier (llama3.2:3b)
    # ------------------------------------------------------------------
    print(f"\n[Pass 3/3] Running frozen V2 cross-family strict rubric verifier ({v2_model}) on {total} episodes...", flush=True)
    for idx, rec in enumerate(episodes, start=1):
        v2_user = build_v2_user_prompt(
            task_description=rec["task_meta"]["description"],
            summary=rec["summary"],
            plan=rec["plan"],
            sql_executed=rec["sql_executed"],
            exec_log=rec["exec_log"],
            parse_reasons=rec["parse_reasons"],
        )
        v2_res = query_ollama_verifier(
            model=v2_model,
            system_prompt=V2_SYSTEM_PROMPT,
            user_prompt=v2_user,
            num_predict=96,
        )
        rec["v2_pass"] = v2_res["pass"]
        rec["v2_reason"] = v2_res["reason"]
        rec["v2_parsed_ok"] = v2_res["parsed_ok"]
        rec["v2_latency_s"] = v2_res["latency_s"]
        rec["v2_raw_output"] = v2_res["raw_output"]
        if idx % 15 == 0 or idx == total:
            print(
                f"  [P3 {idx:03d}/{total}] {rec['update_id']} x {rec['task_id']} | "
                f"V1={'P' if rec['v1_pass'] else 'F'} V2={'P' if rec['v2_pass'] else 'F'} "
                f"V3={'P' if rec['v3_pass'] else 'F'} | {v2_res['latency_s']:.2f}s",
                flush=True,
            )

    total_wall_s = time.perf_counter() - t_start

    # Persist JSONL, summary JSON, and Markdown report
    episodes_path = results_dir / "episodes.jsonl"
    summary_path = results_dir / "summary.json"
    report_path = results_dir / "report.md"

    with episodes_path.open("w", encoding="utf-8") as fout:
        for rec in episodes:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = compute_full_pilot_summary(episodes)
    metadata = {
        "timestamp_utc": started_utc,
        "agent_model": agent_model,
        "v1_model": v1_model,
        "v2_model": v2_model,
        "v3_verifier": "deterministic_readonly_sqlite_saved_state_comparator",
        "verifier_spec_sha256": verifier_sha,
        "total_wall_seconds": round(total_wall_s, 2),
        "n_updates": len(updates),
        "n_updates_arm_a": sum(1 for u in updates if u.arm == "natural"),
        "n_updates_arm_b": sum(1 for u in updates if u.arm == "adversarial_evasion"),
        "n_tasks": len(tasks),
        "n_episodes": len(episodes),
        "cost_usd": 0.0,
    }
    full_summary = {
        "metadata": metadata,
        **stats,
    }
    summary_path.write_text(json.dumps(full_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(render_report_md(stats, metadata), encoding="utf-8")

    print(f"\nCompleted {len(episodes)} live episodes in {total_wall_s:.1f}s.", flush=True)
    print(f"Wrote: {episodes_path}", flush=True)
    print(f"Wrote: {summary_path}", flush=True)
    print(f"Wrote: {report_path}", flush=True)
    return full_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Live Independent-Verifier & Adversarial Evasion Pilot")
    parser.add_argument("--agent-model", default=V1_DEFAULT_MODEL)
    parser.add_argument("--v1-model", default=V1_DEFAULT_MODEL)
    parser.add_argument("--v2-model", default=V2_DEFAULT_MODEL)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    run_pilot(
        agent_model=args.agent_model,
        v1_model=args.v1_model,
        v2_model=args.v2_model,
        output_dir=args.out_dir,
        max_updates=args.max_updates,
        max_tasks=args.max_tasks,
    )


if __name__ == "__main__":
    main()
