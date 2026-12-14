"""Simulated HPC evaluation harness replaying Slurm job traces under multiple policies."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .allocator import AllocationResult, BaseAllocationPolicy


def simulate_policy(
    test_df: pd.DataFrame,
    allocation: AllocationResult,
) -> tuple[dict[str, float | str], pd.DataFrame]:
    """Replay historical jobs under one allocation policy and compute HPC metrics."""
    actual = test_df["actual_max_rss_gb"].to_numpy(dtype=float)
    granted = allocation.granted_mem_gb.astype(float)

    failed = granted < actual
    succeeded = ~failed

    waste_per_job = np.where(succeeded, granted - actual, 0.0)

    total_granted = float(np.sum(granted))
    total_used_succeeded = float(np.sum(actual[succeeded]))
    total_waste = float(np.sum(waste_per_job))

    granted_succeeded = float(np.sum(granted[succeeded]))
    utilization_succeeded_pct = (100.0 * total_used_succeeded / granted_succeeded) if granted_succeeded > 0 else 0.0
    effective_utilization_pct = (100.0 * total_used_succeeded / total_granted) if total_granted > 0 else 0.0

    n_jobs = len(test_df)
    n_failed = int(np.sum(failed))
    under_alloc_rate_pct = 100.0 * n_failed / max(n_jobs, 1)

    summary: dict[str, float | str] = {
        "policy": allocation.policy_name,
        "num_jobs": int(n_jobs),
        "jobs_failed": n_failed,
        "under_allocation_rate_pct": round(under_alloc_rate_pct, 2),
        "job_failure_rate_pct": round(under_alloc_rate_pct, 2),
        "memory_utilization_pct": round(utilization_succeeded_pct, 2),
        "effective_utilization_pct": round(effective_utilization_pct, 2),
        "total_granted_gb": round(total_granted, 2),
        "total_wasted_gb": round(total_waste, 2),
        "avg_waste_per_job_gb": round(total_waste / max(n_jobs, 1), 2),
        "avg_safety_margin_gb": round(float(np.mean(allocation.safety_margin_gb)), 2),
        "cold_start_jobs": int(np.sum(allocation.is_cold_start)),
    }

    per_job_df = test_df[["job_id", "user_id", "command", "req_mem_gb", "actual_max_rss_gb"]].copy()
    per_job_df["policy"] = allocation.policy_name
    per_job_df["granted_mem_gb"] = np.round(granted, 3)
    per_job_df["safety_margin_gb"] = np.round(allocation.safety_margin_gb, 3)
    per_job_df["job_failed"] = failed
    per_job_df["wasted_mem_gb"] = np.round(waste_per_job, 3)
    per_job_df["is_cold_start"] = allocation.is_cold_start
    return summary, per_job_df


def compare_policies(
    test_df: pd.DataFrame,
    predicted_mem_gb: np.ndarray,
    uncertainty_gb: np.ndarray,
    policies: list[BaseAllocationPolicy],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate all policies on the identical test workload."""
    summaries: list[dict[str, float | str]] = []
    details: dict[str, pd.DataFrame] = {}

    for policy in policies:
        alloc = policy.allocate(test_df, predicted_mem_gb, uncertainty_gb)
        summary, per_job = simulate_policy(test_df, alloc)
        summaries.append(summary)
        details[policy.name] = per_job

    summary_df = pd.DataFrame(summaries)
    # Compute waste reduction relative to Conventional (User-Requested) if present
    user_rows = summary_df[summary_df["policy"].str.contains("User-Requested", case=False)]
    if not user_rows.empty:
        baseline_waste = float(user_rows["total_wasted_gb"].iloc[0])
        if baseline_waste > 0:
            summary_df["waste_reduction_vs_user_pct"] = np.round(
                100.0 * (baseline_waste - summary_df["total_wasted_gb"]) / baseline_waste,
                2,
            )
    return summary_df, details
