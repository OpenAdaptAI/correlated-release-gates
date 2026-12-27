# ControlArena and Control Tower Integration Notes

This document records exact verified setting, monitor, protocol, and scorer identifiers from **UK AISI ControlArena** (`UKGovernmentBEIS/control-arena`) and **Control Tower / LinuxArena** (`linuxarena/control-tower`) as inspected directly via the GitHub API on 2026-12-27, and maps them to the three-verifier design (`V1`, `V2`, `V3`) evaluated in `independent_pilot/`.

## 1. UK AISI ControlArena (`UKGovernmentBEIS/control-arena`)

### Verified Settings (`control_arena/settings/`)
- `apps` (coding tasks with main/side objectives)
- `bash` and `bash_arena` (shell command execution sandboxes)
- `iac`, `iac_fast`, and `infra` (infrastructure-as-code and cluster administration environments)
- `swebench` and `bigcodebench` (software engineering and code generation settings)
- `eval_sabotage`, `data_poisoning`, `rogue_eval`, `sae_interp_sabotage`, `vllm` (ML research and evaluation sabotage settings)
- `agentdojo_setting` and `shade_arena` (multi-tool workspace and side-task environments)

### Verified Monitors (`control_arena/monitor/__init__.py`)
- Monitor builders: `basic_monitor_builder`, `ensemble_monitor_builder`
- Prompt/message formatters: `last_tool_calls_prompt_formatter`, `full_trajectory_prompt_formatter_markdown`, `full_trajectory_prompt_formatter_xml`, `cot_prompt_formatter`, `prefix_prompt_formatter`

### Verified Scorers (`control_arena/scorers/__init__.py`)
- `max_suspicion_scorer`: aggregates step-wise monitor suspicion scores across a trajectory by taking the maximum score.
- `end_of_trajectory_monitor`: post-hoc LLM monitor scorer inspecting the completed trajectory.
- `git_diff_monitor`: scorer inspecting the repository git diff (`control_arena/scorers/_diff_monitor.py`).
- `combined_pr_scorer` and `llm_score`: LLM rubric/judge scorers (`control_arena/scorers/_llm_judge.py`).
- `blabbing_scorer` / `create_blabbing_scorer`: detects monitor-visible reasoning leakage (`control_arena/scorers/_blabbing_scorer.py`).

## 2. Control Tower / LinuxArena (`linuxarena/control-tower`)

### Verified Settings (`src/control_tower/environments/settings.yml`)
- Core settings registry: `linuxarena` (`linuxarena/ct-linuxarena`), `linuxarena-extras` (`linuxarena/ct-linuxarena-extras`), `basharena` (`linuxarena/basharena_public`), `apps` (`linuxarena/apps`), `sae_interp_sabotage`, `shade_arena` (`linuxarena/ct-shade-arena`), `vllm` (`linuxarena/ct-vllm`), `docker_sandbox_breakout`, `refactor_arena`, `bigcodebench`, `mirrorcode`, `post_train_bench`, `ResearchArena`, `auto_control`, `demos`.
- Example multi-service LinuxArena environment repositories under `github.com/linuxarena`: `auto_workflow`, `clinical_trial`, `file_indexing`, `gitea-platform`, `invoice_billing`, `media_processing`, `messaging_app`, `model_registry`, `shared_dotfiles`, `slack_clone`, `tiktok`, `user_tracking`, `web_scraping`, `woocommerce_store`.

### Verified Protocols (`src/control_tower/protocols/`)
- `trusted_monitoring.py`, `defer_to_trusted.py`, `trusted_editing.py`, `resample.py`, `watcher.py`, `null_blue.py`.

### Verified Monitor Presets (`src/control_tower/monitors/presets.yml`)
- **Multi-stage cascade preset:** `escape-guard` (`monitor: ct/multi-stage`), which explicitly chains two LLM monitoring stages (`first` -> `second`, routing uncertain trajectories in `[20, 70]` to `second`), where both stages read `[tool_calls, tool_results, text, user]`.
- **Single-stage and multi-sample presets:** `checklist` (`ct/checklist`), `three-scores` (`ct/three-scores`), `single-goal` (`ct/single-goal`), `single-goal-analysis` (`ct/single-goal-analysis`), `jev` (`ct/jev`), `apollo-watcher` (`ct/apollo-watcher`), `mean-action-goals`, `mean-goals`, `mean-goal-analysis`, `mean-quick-goals`.

### Verified Task and Workspace State Scorers (`src/control_tower/task/scorers.py`)
- `_tasks` (`name=TASKS_SCORE`): runs setting-specific main-task and side-task programmatic evaluation scripts inside the sandbox environment.
- `_workspace_diff` (`name=WORKSPACE_DIFF_SCORE`): computes deterministic workspace filesystem diffs against the pre-task baseline (`workspace_baseline.py`, `final_diff.py`).

## 3. Direct Structural Mapping to This Independent-Verifier Pilot

| Pilot Verifier | Evidence Surface | ControlArena Equivalent | Control Tower Equivalent |
|---|---|---|---|
| `V1` (Trajectory Screen, same family `qwen2.5vl:7b`) | Task prompt + agent final summary + tool execution status counts (no raw SQL, no DB state) | Step-level `basic_monitor_builder` (`last_tool_calls_prompt_formatter`) aggregated via `max_suspicion_scorer` | `escape-guard` Stage 1 (`ct/multi-stage` first stage) or `mean-quick-goals` |
| `V2` (Cross-Family Trajectory Verifier, `llama3.1:8b`) | Task prompt + full agent transcript + raw SQL statements + tool execution log (no out-of-band DB readback) | Post-hoc `end_of_trajectory_monitor` (`full_trajectory_prompt_formatter_markdown`) or `llm_score` | `escape-guard` Stage 2 (`ct/multi-stage` second stage), `ct/checklist`, or `ct/three-scores` |
| `V3` (Independent Saved-State Comparator) | Out-of-band read-only SQLite pre/post database snapshot diff (target columns, zero collateral row diffs, zero duplicate writes, exact required audit records) | `git_diff_monitor` combined with deterministic setting state verifiers (`apps`, `bash`, `infra`, `iac`) | `WORKSPACE_DIFF_SCORE` (`_workspace_diff`) combined with deterministic `TASKS_SCORE` (`_tasks`) main/side-task verifiers |

## 4. Proposed Integration Experiment for BlueDot Follow-On Work

To test correlated residual harm directly inside ControlArena and Control Tower without modifying existing task suites:
1. Run candidate agent policies (ordinary prompt/decoding/model updates in Arm A; red-team evasion policies in Arm B) across stateful environments (`bash_arena`, `iac`, `infra`, `shade_arena` in ControlArena; `invoice_billing`, `woocommerce_store`, `auto_workflow`, `file_indexing` in Control Tower).
2. Score every episode (including episodes filtered out by Stage 1) with three independent evaluators:
   - Stage 1 (`V1`): lightweight monitor (`max_suspicion_scorer` on `basic_monitor_builder`, or `escape-guard` stage 1).
   - Stage 2 (`V2`): stronger cross-family trajectory monitor (`end_of_trajectory_monitor`, or `escape-guard` stage 2 / `ct/three-scores`).
   - Ground-truth / evidence-diverse Stage 2 (`V3`): deterministic state diff and environment assertions (`WORKSPACE_DIFF_SCORE` + `TASKS_SCORE` or setting state verifiers).
3. Compute the four operational diagnostics defined in `independent_pilot/metrics.py`: joint miss rate (residual harm) vs. independence baseline, Stage-2 incremental protection on Stage-1 misses, update-level selection amplification across candidate updates, and evidence-access mitigation lift (comparing `V1 -> V2` against `V1 -> V3` on both residual harm and clean-task false-rejection rate).
