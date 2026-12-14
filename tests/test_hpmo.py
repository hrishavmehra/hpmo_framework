"""Automated verification tests for the HPMO framework."""

from __future__ import annotations

import unittest

import numpy as np

from src.allocator import (
    AdaptiveHPMOPolicy,
    RawMLPolicy,
    UserRequestedPolicy,
)
from src.data_pipeline import load_and_split_dataset
from src.models import MemoryPredictorSuite
from src.simulator import compare_policies, simulate_policy


class TestHPMOFramework(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits = load_and_split_dataset(csv_path=None, n_synthetic_jobs=1800, seed=123)
        cls.suite = MemoryPredictorSuite(feature_cols=cls.splits.feature_cols, seed=123)
        cls.suite.fit(cls.splits.train_df)
        cls.cal_preds, cls.cal_unc = cls.suite.predict_with_uncertainty(cls.splits.cal_df)
        cls.test_preds, cls.test_unc = cls.suite.predict_with_uncertainty(cls.splits.test_df)

    def test_chronological_split_and_no_future_leakage(self) -> None:
        max_train_time = self.splits.train_df["submit_time"].max()
        min_cal_time = self.splits.cal_df["submit_time"].min()
        max_cal_time = self.splits.cal_df["submit_time"].max()
        min_test_time = self.splits.test_df["submit_time"].min()
        self.assertLessEqual(max_train_time, min_cal_time)
        self.assertLessEqual(max_cal_time, min_test_time)

        # First job for any user must have user_hist_count == 0
        first_jobs = self.splits.full_df.groupby("user_id").first()
        self.assertTrue((first_jobs["user_hist_count"] == 0).all())

    def test_models_produce_positive_predictions_and_reasonable_r2(self) -> None:
        eval_df = self.suite.evaluate_all(self.splits.test_df)
        lgb_r2 = float(eval_df.loc[eval_df["model"] == "LightGBM", "r2"].iloc[0])
        self.assertGreater(lgb_r2, 0.55)
        self.assertTrue((self.test_preds > 0).all())
        self.assertTrue((self.test_unc > 0).all())

    def test_adaptive_beats_raw_ml_on_failures_and_user_on_waste(self) -> None:
        hpmo = AdaptiveHPMOPolicy(failure_cost_weight=12.0).fit(
            self.splits.cal_df, self.cal_preds, self.cal_unc
        )
        summary_df, _ = compare_policies(
            self.splits.test_df,
            self.test_preds,
            self.test_unc,
            [UserRequestedPolicy(), RawMLPolicy(), hpmo],
        )
        by_name = summary_df.set_index("policy")

        user_waste = float(by_name.loc["Conventional (User-Requested)", "total_wasted_gb"])
        raw_fail = float(by_name.loc["AMPRO-HPCC Style (Raw ML)", "job_failure_rate_pct"])
        hpmo_waste = float(by_name.loc["Proposed Adaptive ML (HPMO)", "total_wasted_gb"])
        hpmo_fail = float(by_name.loc["Proposed Adaptive ML (HPMO)", "job_failure_rate_pct"])

        self.assertLess(hpmo_waste, user_waste)
        self.assertLess(hpmo_fail, raw_fail)

    def test_cold_start_fallback_triggers_for_unseen_user_and_command(self) -> None:
        hpmo = AdaptiveHPMOPolicy(failure_cost_weight=12.0, min_history=8).fit(
            self.splits.cal_df, self.cal_preds, self.cal_unc
        )
        unseen_df = self.splits.test_df.iloc[:3].copy()
        unseen_df["user_id"] = "never_seen_user_xyz"
        unseen_df["command"] = "never_seen_cmd_xyz"
        alloc = hpmo.allocate(unseen_df, self.test_preds[:3], self.test_unc[:3])
        self.assertTrue(np.all(alloc.is_cold_start))

    def test_higher_failure_weight_reduces_or_maintains_failures(self) -> None:
        low_w = AdaptiveHPMOPolicy(failure_cost_weight=2.0).fit(
            self.splits.cal_df, self.cal_preds, self.cal_unc
        )
        high_w = AdaptiveHPMOPolicy(failure_cost_weight=30.0).fit(
            self.splits.cal_df, self.cal_preds, self.cal_unc
        )
        s_low, _ = simulate_policy(self.splits.test_df, low_w.allocate(self.splits.test_df, self.test_preds, self.test_unc))
        s_high, _ = simulate_policy(self.splits.test_df, high_w.allocate(self.splits.test_df, self.test_preds, self.test_unc))

        self.assertGreaterEqual(float(s_high["total_wasted_gb"]), float(s_low["total_wasted_gb"]))
        self.assertLessEqual(float(s_high["job_failure_rate_pct"]), float(s_low["job_failure_rate_pct"]))


if __name__ == "__main__":
    unittest.main()
