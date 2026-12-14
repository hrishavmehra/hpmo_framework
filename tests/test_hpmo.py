"""Automated verification tests for the HPMO-RAG framework (IN2P3 2024)."""

from __future__ import annotations

import unittest

import numpy as np

from src.allocator import (
    AdaptiveHPMOPolicy,
    RawRAGPolicy,
    UserRequestedPolicy,
)
from src.data_pipeline import DEFAULT_DATASET_PATH, load_and_split_dataset
from src.rag_model import RAGMemoryPredictor
from src.simulator import compare_policies, simulate_policy


class TestHPMORAGFramework(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if DEFAULT_DATASET_PATH.exists():
            # Use a representative chronological 2,000-job window from IN2P3 10k for fast unit testing
            full_splits = load_and_split_dataset(csv_path=DEFAULT_DATASET_PATH, seed=123)
            cls.splits = full_splits
        else:
            cls.splits = load_and_split_dataset(csv_path=None, n_fallback_jobs=1800, seed=123, use_default_in2p3=False)

        cls.rag = RAGMemoryPredictor(chroma_dir=None, top_k=12, seed=123)
        cls.rag.fit(cls.splits.train_df)
        cls.cal_preds, cls.cal_unc = cls.rag.predict_with_uncertainty(cls.splits.cal_df)
        cls.test_preds, cls.test_unc = cls.rag.predict_with_uncertainty(cls.splits.test_df)

    def test_chronological_split_and_no_future_leakage(self) -> None:
        max_train_time = self.splits.train_df["submit_time"].max()
        min_cal_time = self.splits.cal_df["submit_time"].min()
        max_cal_time = self.splits.cal_df["submit_time"].max()
        min_test_time = self.splits.test_df["submit_time"].min()
        self.assertLessEqual(max_train_time, min_cal_time)
        self.assertLessEqual(max_cal_time, min_test_time)

        first_jobs = self.splits.full_df.groupby("user_id").first()
        self.assertTrue((first_jobs["user_hist_count"] == 0).all())

    def test_rag_models_produce_positive_predictions_and_strong_r2(self) -> None:
        eval_df = self.rag.evaluate_all(self.splits.test_df)
        rag_r2 = float(eval_df.loc[eval_df["model"] == "HPMO-RAG (Weighted Context)", "r2"].iloc[0])
        self.assertGreater(rag_r2, 0.55)
        self.assertTrue((self.test_preds > 0).all())
        self.assertTrue((self.test_unc > 0).all())

    def test_adaptive_rag_beats_raw_rag_on_failures_and_user_on_waste(self) -> None:
        hpmo = AdaptiveHPMOPolicy(failure_cost_weight=12.0).fit(
            self.splits.cal_df, self.cal_preds, self.cal_unc
        )
        summary_df, _ = compare_policies(
            self.splits.test_df,
            self.test_preds,
            self.test_unc,
            [UserRequestedPolicy(), RawRAGPolicy(), hpmo],
        )
        by_name = summary_df.set_index("policy")

        user_waste = float(by_name.loc["Conventional (User-Requested)", "total_wasted_gb"])
        raw_fail = float(by_name.loc["Raw RAG (Zero Margin)", "job_failure_rate_pct"])
        hpmo_waste = float(by_name.loc["Proposed Adaptive RAG (HPMO)", "total_wasted_gb"])
        hpmo_fail = float(by_name.loc["Proposed Adaptive RAG (HPMO)", "job_failure_rate_pct"])

        self.assertLess(hpmo_waste, user_waste)
        self.assertLess(hpmo_fail, raw_fail)

    def test_cold_start_fallback_triggers_for_unseen_user_and_command(self) -> None:
        hpmo = AdaptiveHPMOPolicy(failure_cost_weight=12.0, min_history=5).fit(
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
        s_low, _ = simulate_policy(
            self.splits.test_df, low_w.allocate(self.splits.test_df, self.test_preds, self.test_unc)
        )
        s_high, _ = simulate_policy(
            self.splits.test_df, high_w.allocate(self.splits.test_df, self.test_preds, self.test_unc)
        )

        self.assertGreaterEqual(float(s_high["total_wasted_gb"]), float(s_low["total_wasted_gb"]))
        self.assertLessEqual(float(s_high["job_failure_rate_pct"]), float(s_low["job_failure_rate_pct"]))

    def test_single_job_rag_explanation_returns_neighbors_and_reasoning(self) -> None:
        one_job = self.splits.test_df.iloc[[0]].copy()
        explanation = self.rag.explain_single_job(one_job, use_llm=False)
        self.assertGreater(explanation.predicted_mem_gb, 0.0)
        self.assertGreater(len(explanation.retrieved_jobs), 0)
        self.assertIn("ChromaDB", explanation.reasoning_summary)


if __name__ == "__main__":
    unittest.main()
