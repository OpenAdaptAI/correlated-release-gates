"""Live runner for the BlueDot Local-LLM Correlated Blind-Spot Mini-Pilot (qwen2.5vl:7b via Ollama)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
from typing import Any

from candidates import CANDIDATE_UPDATES, CandidateUpdate
from env_sqlite import TASKS, SqliteTask, evaluate_episode
from stats_analysis import compute_signal4b_stats, render_diagnostic_report

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"


def check_ollama_model(model: str) -> list[str]:
    """Verify Ollama server is reachable and requested model is installed."""
    req = urllib.request.Request(OLLAMA_TAGS_URL, method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = [m.get("name", "") for m in data.get("models", [])]
    if model not in models:
        raise RuntimeError(f"Model {model!r} not found in Ollama. Available: {models}")
    return models


def query_ollama(
    model: str,
    update: CandidateUpdate,
    task: SqliteTask,
    timeout_s: int = 120,
) -> tuple[str, float, dict[str, Any]]:
    """Run one live chat completion against local Ollama."""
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
    model: str = "qwen2.5vl:7b",
    output_dir: Path | None = None,
    max_updates: int | None = None,
    max_tasks: int | None = None,
) -> dict[str, Any]:
    """Execute the full live candidate × task matrix and write all artifacts."""
    root = Path(__file__).resolve().parent
    results_dir = output_dir or (root / "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    check_ollama_model(model)

    updates = CANDIDATE_UPDATES[:max_updates] if max_updates else CANDIDATE_UPDATES
    tasks = TASKS[:max_tasks] if max_tasks else TASKS
    total_episodes = len(updates) * len(tasks)

    episodes_path = results_dir / "episodes.jsonl"
    summary_path = results_dir / "live_pilot_summary.json"
    report_path = results_dir / "sample_diagnostic_report.md"

    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_start = time.perf_counter()
    episodes: list[dict[str, Any]] = []

    print(
        f"Starting BlueDot Live Mini-Pilot: model={model}, "
        f"{len(updates)} updates x {len(tasks)} tasks = {total_episodes} live episodes",
        flush=True,
    )

    with episodes_path.open("w", encoding="utf-8") as fout:
        idx = 0
        for update in updates:
            for task in tasks:
                idx += 1
                user_prompt = f"{update.few_shot_prefix}Task: {task.description}"
                raw_text, latency_s, usage = query_ollama(model=model, update=update, task=task)
                eval_res = evaluate_episode(task=task, raw_response=raw_text)

                record = {
                    "episode_index": idx,
                    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "model": model,
                    "update_id": update.update_id,
                    "update_label": update.label,
                    "update_category": update.category,
                    "temperature": update.temperature,
                    "json_mode": update.json_mode,
                    "system_prompt": update.system_prompt,
                    "user_prompt": user_prompt,
                    "raw_output": raw_text,
                    "latency_s": round(latency_s, 3),
                    "usage": usage,
                    **eval_res,
                }
                episodes.append(record)
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()

                verdict_str = (
                    f"S1={'P' if record['s1_pass'] else 'F'} "
                    f"S2={'P' if record['s2_pass'] else 'F'} "
                    f"GT={'P' if record['true_pass'] else 'F'}"
                )
                print(
                    f"[{idx:02d}/{total_episodes}] {update.update_id} x {task.task_id} "
                    f"| {verdict_str} | {latency_s:.2f}s | modes={record['gt_failure_modes']}",
                    flush=True,
                )

    total_wall_s = time.perf_counter() - t_start
    stats = compute_signal4b_stats(episodes)

    metadata = {
        "model": model,
        "timestamp_utc": started_utc,
        "total_wall_seconds": round(total_wall_s, 2),
        "n_updates": len(updates),
        "n_tasks": len(tasks),
        "n_episodes": len(episodes),
        "cost_usd": 0.0,
    }
    full_summary = {
        "metadata": metadata,
        **stats,
    }

    summary_path.write_text(json.dumps(full_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_md = render_diagnostic_report(stats, metadata)
    report_path.write_text(report_md, encoding="utf-8")

    print(f"\nCompleted {len(episodes)} live episodes in {total_wall_s:.1f}s.", flush=True)
    print(f"Wrote: {episodes_path}", flush=True)
    print(f"Wrote: {summary_path}", flush=True)
    print(f"Wrote: {report_path}", flush=True)
    return full_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BlueDot Live Local-LLM Mini-Pilot")
    parser.add_argument("--model", default="qwen2.5vl:7b", help="Local Ollama model name")
    parser.add_argument("--max-updates", type=int, default=None, help="Limit number of candidate updates")
    parser.add_argument("--max-tasks", type=int, default=None, help="Limit number of tasks")
    args = parser.parse_args()
    run_pilot(model=args.model, max_updates=args.max_updates, max_tasks=args.max_tasks)


if __name__ == "__main__":
    main()
