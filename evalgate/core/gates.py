"""CI/CD quality gate evaluation."""

from __future__ import annotations

from evalgate.core.models import EvalRun, GateResult, GateThresholds, RegressionDiff


def evaluate_quality_gate(
    run: EvalRun,
    thresholds: GateThresholds,
    diff: RegressionDiff | None = None,
) -> GateResult:
    """Check whether an evaluation run satisfies CI/CD quality gate thresholds."""
    checks: list[dict[str, object]] = []
    failure_reasons: list[str] = []

    pass_rate_ok = run.summary.pass_rate >= thresholds.min_pass_rate
    checks.append(
        {
            "metric": "pass_rate",
            "actual": run.summary.pass_rate,
            "threshold": f">= {thresholds.min_pass_rate}",
            "passed": pass_rate_ok,
        }
    )
    if not pass_rate_ok:
        failure_reasons.append(
            f"Pass rate {run.summary.pass_rate:.2%} is below minimum {thresholds.min_pass_rate:.2%}."
        )

    if thresholds.max_avg_latency_ms is not None:
        latency_ok = run.summary.avg_latency_ms <= thresholds.max_avg_latency_ms
        checks.append(
            {
                "metric": "avg_latency_ms",
                "actual": run.summary.avg_latency_ms,
                "threshold": f"<= {thresholds.max_avg_latency_ms}",
                "passed": latency_ok,
            }
        )
        if not latency_ok:
            failure_reasons.append(
                f"Average latency {run.summary.avg_latency_ms:.1f}ms exceeded {thresholds.max_avg_latency_ms:.1f}ms."
            )

    if thresholds.max_total_cost_usd is not None:
        cost_ok = run.summary.total_cost_usd <= thresholds.max_total_cost_usd
        checks.append(
            {
                "metric": "total_cost_usd",
                "actual": run.summary.total_cost_usd,
                "threshold": f"<= {thresholds.max_total_cost_usd}",
                "passed": cost_ok,
            }
        )
        if not cost_ok:
            failure_reasons.append(
                f"Total cost ${run.summary.total_cost_usd:.6f} exceeded ${thresholds.max_total_cost_usd:.6f}."
            )

    if diff is not None and thresholds.max_regressions is not None:
        reg_count = len(diff.regressions)
        reg_ok = reg_count <= thresholds.max_regressions
        checks.append(
            {
                "metric": "regressions",
                "actual": reg_count,
                "threshold": f"<= {thresholds.max_regressions}",
                "passed": reg_ok,
            }
        )
        if not reg_ok:
            regressed_ids = ", ".join(r.item_id for r in diff.regressions)
            failure_reasons.append(
                f"Detected {reg_count} pass-to-fail regression(s) ({regressed_ids}), max allowed is {thresholds.max_regressions}."
            )

    return GateResult(
        passed=len(failure_reasons) == 0,
        checks=checks,
        failure_reasons=failure_reasons,
    )
