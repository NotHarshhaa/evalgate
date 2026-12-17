"""Run-to-run regression diffing."""

from __future__ import annotations

from evalgate.core.models import EvalRun, RegressionDiff, RegressionItem


def compute_regression_diff(baseline: EvalRun, candidate: EvalRun) -> RegressionDiff:
    """Compare a candidate EvalRun against a baseline EvalRun."""
    baseline_map = {r.item_id: r for r in baseline.results}
    candidate_map = {r.item_id: r for r in candidate.results}

    regressions: list[RegressionItem] = []
    improvements: list[RegressionItem] = []
    unchanged_count = 0

    for item_id, cand in candidate_map.items():
        base = baseline_map.get(item_id)
        if base is None:
            continue

        delta = round(cand.overall_score - base.overall_score, 4)
        if base.passed and not cand.passed:
            regressions.append(
                RegressionItem(
                    item_id=item_id,
                    status="regressed",
                    baseline_passed=True,
                    candidate_passed=False,
                    baseline_score=base.overall_score,
                    candidate_score=cand.overall_score,
                    score_delta=delta,
                )
            )
        elif not base.passed and cand.passed:
            improvements.append(
                RegressionItem(
                    item_id=item_id,
                    status="improved",
                    baseline_passed=False,
                    candidate_passed=True,
                    baseline_score=base.overall_score,
                    candidate_score=cand.overall_score,
                    score_delta=delta,
                )
            )
        else:
            unchanged_count += 1

    return RegressionDiff(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        pass_rate_delta=round(candidate.summary.pass_rate - baseline.summary.pass_rate, 4),
        avg_score_delta=round(candidate.summary.avg_score - baseline.summary.avg_score, 4),
        avg_latency_delta_ms=round(candidate.summary.avg_latency_ms - baseline.summary.avg_latency_ms, 2),
        total_cost_delta_usd=round(candidate.summary.total_cost_usd - baseline.summary.total_cost_usd, 8),
        regressions=regressions,
        improvements=improvements,
        unchanged_count=unchanged_count,
    )
