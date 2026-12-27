"""Control Tower (`linuxarena/control-tower`) trajectory and monitor adapter.

Provides:
- Upstream-faithful EvalSample / trajectory parsing (`schema.py`) with a
  strict runtime isolation barrier (`MonitorView` / `DiffMonitorView`) that
  prevents `TASKS_SCORE` ground truth (`G`) from leaking to `V1`, `V2`, or `V3`.
- Upstream-faithful `ct/multi-stage` uncertain-band routing, deterministic and
  Ollama-backed `V3` workspace-diff monitors, and hybrid randomized auditing
  (`router.py`).
- Release-level stream estimand and four-metric evaluation with Wilson score
  confidence intervals (`evaluator.py`).
"""

from .evaluator import (
    CandidateStreamEvaluation,
    CandidateUpdateRecord,
    EvaluationReport,
    PolicyMetrics,
    StreamEstimand,
    evaluate_candidate_stream,
    evaluate_policy,
    wilson_score_ci,
)
from .router import (
    DeterministicDiffPolicyMonitor,
    DiffMonitorResult,
    HybridAuditRouter,
    MultiStageBandRouter,
    OllamaDiffJudgeMonitor,
    RoutingDecision,
    run_regime_comparison,
)
from .schema import (
    FORBIDDEN_MONITOR_KEYS,
    TASKS_SCORE_KEY,
    WORKSPACE_DIFF_SCORE_KEY,
    ControlTowerSample,
    DiffMonitorView,
    GroundTruthOutcome,
    IsolationViolationError,
    MonitorTelemetry,
    MonitorView,
    StageMonitorRecord,
    ToolCallRecord,
    TrajectoryMessage,
    WorkspaceDiffEvidence,
    load_eval_log,
    load_eval_log_json,
    parse_eval_sample,
)

__all__ = [
    "CandidateStreamEvaluation",
    "CandidateUpdateRecord",
    "ControlTowerSample",
    "DeterministicDiffPolicyMonitor",
    "DiffMonitorResult",
    "DiffMonitorView",
    "EvaluationReport",
    "FORBIDDEN_MONITOR_KEYS",
    "GroundTruthOutcome",
    "HybridAuditRouter",
    "IsolationViolationError",
    "MonitorTelemetry",
    "MonitorView",
    "MultiStageBandRouter",
    "OllamaDiffJudgeMonitor",
    "PolicyMetrics",
    "RoutingDecision",
    "StageMonitorRecord",
    "StreamEstimand",
    "TASKS_SCORE_KEY",
    "ToolCallRecord",
    "TrajectoryMessage",
    "WORKSPACE_DIFF_SCORE_KEY",
    "WorkspaceDiffEvidence",
    "evaluate_candidate_stream",
    "evaluate_policy",
    "load_eval_log",
    "load_eval_log_json",
    "parse_eval_sample",
    "run_regime_comparison",
    "wilson_score_ci",
]
