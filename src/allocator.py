"""Memory allocation policies including the proposed Adaptive RAG-driven HPMO algorithm."""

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


class RawRAGPolicy(BaseAllocationPolicy):
    """Baseline RAG policy: grants the raw RAG point prediction with zero safety margin."""

    name = "Raw RAG (Zero Margin)"

    def allocate(
        self,
        jobs_df: pd.DataFrame,
        predicted_mem_gb: np.ndarray,
        uncertainty_gb: np.ndarray,
    ) -> AllocationResult:
        grants = np.clip(predicted_mem_gb.astype(float), 0.1, None)
        return AllocationResult(
            policy_name=self.name,
            granted_mem_gb=grants,
            safety_margin_gb=np.zeros_like(grants),
            is_cold_start=np.zeros(len(grants), dtype=bool),
        )


# Backward-compatible alias for any external callers
RawMLPolicy = RawRAGPolicy


class FixedMarginPolicy(BaseAllocationPolicy):
    """Baseline adding a fixed percentage buffer to the raw RAG prediction."""

    def __init__(self, margin_pct: float = 0.25) -> None:
        self.margin_pct = margin_pct
        self.name = f"Fixed Margin (+{int(round(margin_pct * 100))}% RAG)"

    def allocate(
        self,
        jobs_df: pd.DataFrame,
        predicted_mem_gb: np.ndarray,
        uncertainty_gb: np.ndarray,
    ) -> AllocationResult:
        preds = np.clip(predicted_mem_gb.astype(float), 0.1, None)
        margins = preds * self.margin_pct
        grants = preds + margins
        return AllocationResult(
            policy_name=self.name,
            granted_mem_gb=grants,
            safety_margin_gb=margins,
            is_cold_start=np.zeros(len(grants), dtype=bool),
        )


class AdaptiveHPMOPolicy(BaseAllocationPolicy):
    """Adaptive safety-margin allocation driven by RAG error spread, retrieval uncertainty, and cost trade-off."""

    def __init__(
        self,
        failure_cost_weight: float = 12.0,
        uncertainty_weight: float = 0.35,
        min_history: int = 5,
        cold_start_quantile: float = 0.90,
    ) -> None:
        self.failure_cost_weight = failure_cost_weight
        self.uncertainty_weight = uncertainty_weight
        self.min_history = min_history
        self.cold_start_quantile = cold_start_quantile
        self.name = "Proposed Adaptive RAG (HPMO)"

        self.user_cmd_multipliers: dict[tuple[str, str], float] = {}
        self.user_multipliers: dict[str, float] = {}
        self.cmd_multipliers: dict[str, float] = {}
        self.cluster_cold_multiplier: float = 0.40

    def _optimal_relative_margin(self, rel_errors: np.ndarray, rel_uncertainties: np.ndarray) -> float:
        """Find relative safety margin m >= 0 minimizing expected wastage + failure cost."""
        residual_after_unc = rel_errors - self.uncertainty_weight * rel_uncertainties
        lo = 0.0
        hi = max(0.05, min(1.8, float(np.quantile(residual_after_unc, 0.99)) + 0.15))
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
        """Learn group-level error distributions on held-out calibration RAG predictions."""
        actual = cal_df["actual_max_rss_gb"].to_numpy(dtype=float)
        preds = np.clip(cal_preds_gb.astype(float), 0.1, None)
        unc = np.clip(cal_uncertainty_gb.astype(float), 0.05, None)

        denom = np.maximum(preds, 1.0)
        rel_errors = np.clip((actual - preds) / denom, -0.95, 2.0)
        rel_unc = np.clip(unc / denom, 0.0, 2.0)

        work = pd.DataFrame(
            {
                "user_id": cal_df["user_id"].astype(str).to_numpy(),
                "command": cal_df["command"].astype(str).to_numpy(),
                "rel_err": rel_errors,
                "rel_unc": rel_unc,
            }
        )

        self.user_cmd_multipliers.clear()
        self.user_multipliers.clear()
        self.cmd_multipliers.clear()

        for (user_id, cmd), grp in work.groupby(["user_id", "command"]):
            if len(grp) >= self.min_history:
                self.user_cmd_multipliers[(user_id, cmd)] = self._optimal_relative_margin(
                    grp["rel_err"].to_numpy(),
                    grp["rel_unc"].to_numpy(),
                )

        for user_id, grp in work.groupby("user_id"):
            if len(grp) >= self.min_history:
                self.user_multipliers[user_id] = self._optimal_relative_margin(
                    grp["rel_err"].to_numpy(),
                    grp["rel_unc"].to_numpy(),
                )

        for cmd, grp in work.groupby("command"):
            if len(grp) >= self.min_history:
                self.cmd_multipliers[cmd] = self._optimal_relative_margin(
                    grp["rel_err"].to_numpy(),
                    grp["rel_unc"].to_numpy(),
                )

        substantial = rel_errors[actual >= 1.0] if np.any(actual >= 1.0) else rel_errors
        cold_q = float(np.quantile(substantial, self.cold_start_quantile))
        self.cluster_cold_multiplier = float(np.clip(cold_q, 0.20, 0.50))
        return self

    def allocate(
        self,
        jobs_df: pd.DataFrame,
        predicted_mem_gb: np.ndarray,
        uncertainty_gb: np.ndarray,
    ) -> AllocationResult:
        preds = np.clip(predicted_mem_gb.astype(float), 0.1, None)
        unc = np.clip(uncertainty_gb.astype(float), 0.05, None)
        users = jobs_df["user_id"].astype(str).to_numpy()
        cmds = jobs_df["command"].astype(str).to_numpy()
        user_reqs = jobs_df["req_mem_gb"].to_numpy(dtype=float)

        grants = np.zeros(len(jobs_df), dtype=float)
        margins = np.zeros(len(jobs_df), dtype=float)
        cold_flags = np.zeros(len(jobs_df), dtype=bool)

        for i in range(len(jobs_df)):
            scale_i = max(preds[i], 1.0)
            key = (users[i], cmds[i])
            if key in self.user_cmd_multipliers:
                rel_m = self.user_cmd_multipliers[key]
                margin = scale_i * rel_m + self.uncertainty_weight * unc[i]
                grant = preds[i] + margin
            elif users[i] in self.user_multipliers:
                rel_m = self.user_multipliers[users[i]]
                margin = scale_i * rel_m + self.uncertainty_weight * unc[i]
                grant = preds[i] + margin
            elif cmds[i] in self.cmd_multipliers:
                rel_m = self.cmd_multipliers[cmds[i]]
                margin = scale_i * rel_m + self.uncertainty_weight * unc[i]
                grant = preds[i] + margin
            else:
                cold_flags[i] = True
                margin = scale_i * self.cluster_cold_multiplier + self.uncertainty_weight * unc[i]
                conservative_pred_grant = preds[i] + margin
                grant = 0.5 * (conservative_pred_grant + user_reqs[i])

            # Never inflate an over-requested job far above user's own request unless RAG predicts OOM (> user_req)
            if preds[i] <= user_reqs[i]:
                grant = min(grant, user_reqs[i])

            grants[i] = max(0.1, float(grant))
            margins[i] = float(grants[i] - preds[i])

        return AllocationResult(
            policy_name=self.name,
            granted_mem_gb=grants,
            safety_margin_gb=margins,
            is_cold_start=cold_flags,
        )
