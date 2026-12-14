"""Memory allocation policies including the proposed Adaptive HPMO algorithm."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class AllocationResult:
    """Output of an allocation policy for a batch of jobs."""

    policy_name: str
    granted_mem_gb: np.ndarray
    safety_margin_gb: np.ndarray
    is_cold_start: np.ndarray


class BaseAllocationPolicy:
    """Common interface for interchangeable scheduler-facing memory policies."""

    name: str = "BasePolicy"

    def allocate(
        self,
        jobs_df: pd.DataFrame,
        predicted_mem_gb: np.ndarray,
        uncertainty_gb: np.ndarray,
    ) -> AllocationResult:
        raise NotImplementedError


class UserRequestedPolicy(BaseAllocationPolicy):
    """Conventional Slurm policy: grants exactly what the user requested."""

    name = "Conventional (User-Requested)"

    def allocate(
        self,
        jobs_df: pd.DataFrame,
        predicted_mem_gb: np.ndarray,
        uncertainty_gb: np.ndarray,
    ) -> AllocationResult:
        grants = jobs_df["req_mem_gb"].to_numpy(dtype=float)
        return AllocationResult(
            policy_name=self.name,
            granted_mem_gb=grants,
            safety_margin_gb=np.zeros_like(grants),
            is_cold_start=np.zeros(len(grants), dtype=bool),
        )


class RawMLPolicy(BaseAllocationPolicy):
    """AMPRO-HPCC-style baseline: grants the raw ML point prediction with zero margin."""

    name = "AMPRO-HPCC Style (Raw ML)"

    def allocate(
        self,
        jobs_df: pd.DataFrame,
        predicted_mem_gb: np.ndarray,
        uncertainty_gb: np.ndarray,
    ) -> AllocationResult:
        grants = np.clip(predicted_mem_gb.astype(float), 0.5, None)
        return AllocationResult(
            policy_name=self.name,
            granted_mem_gb=grants,
            safety_margin_gb=np.zeros_like(grants),
            is_cold_start=np.zeros(len(grants), dtype=bool),
        )


class FixedMarginPolicy(BaseAllocationPolicy):
    """Simple baseline adding a fixed percentage buffer to the raw ML prediction."""

    def __init__(self, margin_pct: float = 0.25) -> None:
        self.margin_pct = margin_pct
        self.name = f"Fixed Margin (+{int(round(margin_pct * 100))}% ML)"

    def allocate(
        self,
        jobs_df: pd.DataFrame,
        predicted_mem_gb: np.ndarray,
        uncertainty_gb: np.ndarray,
    ) -> AllocationResult:
        preds = np.clip(predicted_mem_gb.astype(float), 0.5, None)
        margins = preds * self.margin_pct
        grants = preds + margins
        return AllocationResult(
            policy_name=self.name,
            granted_mem_gb=grants,
            safety_margin_gb=margins,
            is_cold_start=np.zeros(len(grants), dtype=bool),
        )


class AdaptiveHPMOPolicy(BaseAllocationPolicy):
    """Adaptive safety-margin allocation driven by error spread, confidence, and cost trade-off.

    Parameters
    ----------
    failure_cost_weight : float
        Tunable trade-off parameter (> 0). Represents how costly a job failure
        (under-allocation) is relative to wasting 1 GB of reserved memory.
        Higher values reduce OOM failures at the expense of slightly larger buffers.
    uncertainty_weight : float
        Weight applied to per-job model uncertainty (ensemble spread in GB).
    min_history : int
        Minimum historical calibration samples required before trusting a group-specific
        error distribution; otherwise triggers the cold-start fallback.
    cold_start_quantile : float
        Conservative cluster-wide relative residual quantile used for cold-start jobs.
    """

    def __init__(
        self,
        failure_cost_weight: float = 12.0,
        uncertainty_weight: float = 0.35,
        min_history: int = 8,
        cold_start_quantile: float = 0.94,
    ) -> None:
        self.failure_cost_weight = failure_cost_weight
        self.uncertainty_weight = uncertainty_weight
        self.min_history = min_history
        self.cold_start_quantile = cold_start_quantile
        self.name = "Proposed Adaptive ML (HPMO)"

        self.user_cmd_multipliers: dict[tuple[str, str], float] = {}
        self.cmd_multipliers: dict[str, float] = {}
        self.cluster_cold_multiplier: float = 0.50

    def _optimal_relative_margin(self, rel_errors: np.ndarray, rel_uncertainties: np.ndarray) -> float:
        """Find the relative safety margin m >= 0 minimizing expected wastage + failure cost.

        For each historical calibration job j with relative error r_j = (actual - pred) / pred:
          - If margin m >= r_j: excess relative waste is (m - r_j).
          - If margin m <  r_j: job is under-allocated, incurring failure penalty
            proportional to failure_cost_weight * ((r_j - m) + 0.25).
        """
        residual_after_unc = rel_errors - self.uncertainty_weight * rel_uncertainties
        # Search candidate margins across observed quantiles and fine grid
        lo = 0.0
        hi = max(0.05, float(np.quantile(residual_after_unc, 0.99)) + 0.15)
        candidates = np.linspace(lo, hi, 120)

        best_m = 0.0
        best_cost = float("inf")
        w_fail = self.failure_cost_weight

        for m in candidates:
            diff = m - residual_after_unc
            waste = np.where(diff >= 0.0, diff, 0.0)
            fail_penalty = np.where(diff < 0.0, w_fail * ((-diff) + 0.25), 0.0)
            expected_cost = float(np.mean(waste + fail_penalty))
            if expected_cost < best_cost:
                best_cost = expected_cost
                best_m = float(m)

        return max(0.0, best_m)

    def fit(
        self,
        cal_df: pd.DataFrame,
        cal_preds_gb: np.ndarray,
        cal_uncertainty_gb: np.ndarray,
    ) -> "AdaptiveHPMOPolicy":
        """Learn group-level error distributions on held-out calibration predictions."""
        actual = cal_df["actual_max_rss_gb"].to_numpy(dtype=float)
        preds = np.clip(cal_preds_gb.astype(float), 0.5, None)
        unc = np.clip(cal_uncertainty_gb.astype(float), 0.1, None)

        rel_errors = (actual - preds) / preds
        rel_unc = unc / preds

        work = pd.DataFrame(
            {
                "user_id": cal_df["user_id"].astype(str).to_numpy(),
                "command": cal_df["command"].astype(str).to_numpy(),
                "rel_err": rel_errors,
                "rel_unc": rel_unc,
            }
        )

        self.user_cmd_multipliers.clear()
        self.cmd_multipliers.clear()

        for (user_id, cmd), grp in work.groupby(["user_id", "command"]):
            if len(grp) >= self.min_history:
                self.user_cmd_multipliers[(user_id, cmd)] = self._optimal_relative_margin(
                    grp["rel_err"].to_numpy(),
                    grp["rel_unc"].to_numpy(),
                )

        for cmd, grp in work.groupby("command"):
            if len(grp) >= self.min_history:
                self.cmd_multipliers[cmd] = self._optimal_relative_margin(
                    grp["rel_err"].to_numpy(),
                    grp["rel_unc"].to_numpy(),
                )

        # Conservative cluster-wide fallback margin for unseen users/job types
        cold_q = float(np.quantile(rel_errors, self.cold_start_quantile))
        self.cluster_cold_multiplier = max(0.25, cold_q)
        return self

    def allocate(
        self,
        jobs_df: pd.DataFrame,
        predicted_mem_gb: np.ndarray,
        uncertainty_gb: np.ndarray,
    ) -> AllocationResult:
        preds = np.clip(predicted_mem_gb.astype(float), 0.5, None)
        unc = np.clip(uncertainty_gb.astype(float), 0.1, None)
        users = jobs_df["user_id"].astype(str).to_numpy()
        cmds = jobs_df["command"].astype(str).to_numpy()
        user_reqs = jobs_df["req_mem_gb"].to_numpy(dtype=float)

        grants = np.zeros(len(jobs_df), dtype=float)
        margins = np.zeros(len(jobs_df), dtype=float)
        cold_flags = np.zeros(len(jobs_df), dtype=bool)

        for i in range(len(jobs_df)):
            key = (users[i], cmds[i])
            if key in self.user_cmd_multipliers:
                rel_m = self.user_cmd_multipliers[key]
                margin = preds[i] * rel_m + self.uncertainty_weight * unc[i]
                grant = preds[i] + margin
            elif cmds[i] in self.cmd_multipliers:
                rel_m = self.cmd_multipliers[cmds[i]]
                margin = preds[i] * rel_m + self.uncertainty_weight * unc[i]
                grant = preds[i] + margin
            else:
                # Cold-start fallback: conservative cluster margin, bounded sensibly
                cold_flags[i] = True
                margin = preds[i] * self.cluster_cold_multiplier + self.uncertainty_weight * unc[i]
                conservative_pred_grant = preds[i] + margin
                # If user requested higher than conservative estimate, blend conservatively
                grant = max(conservative_pred_grant, 0.5 * (conservative_pred_grant + user_reqs[i]))
                margin = grant - preds[i]

            grants[i] = max(0.5, float(grant))
            margins[i] = float(grants[i] - preds[i])

        return AllocationResult(
            policy_name=self.name,
            granted_mem_gb=grants,
            safety_margin_gb=margins,
            is_cold_start=cold_flags,
        )
