"""End-to-end runner for the HPMO-RAG Adaptive Memory Allocation Framework (IN2P3 2024)."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.allocator import (
    AdaptiveHPMOPolicy,
    FixedMarginPolicy,
    RawRAGPolicy,
    UserRequestedPolicy,
)
from src.data_pipeline import DEFAULT_DATASET_PATH, load_and_split_dataset
from src.plots import (
    plot_policy_comparison,
    plot_rag_models_and_drivers,
    plot_sample_jobs,
    plot_tradeoff_curve,
)
from src.rag_model import RAGMemoryPredictor
from src.simulator import compare_policies, simulate_policy


def run_pipeline(
    csv_path: Path | None = None,
    default_failure_weight: float = 12.0,
    embedding_backend: str = "local",
    top_k: int = 12,
) -> None:
    base_dir = Path(__file__).resolve().parent
    data_csv = csv_path or DEFAULT_DATASET_PATH
    out_dir = base_dir / "outputs"
    fig_dir = out_dir / "figures"
    model_dir = out_dir / "models"
    chroma_dir = out_dir / "chroma_db"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("HPMO-RAG: Retrieval-Augmented Adaptive Memory Allocation (IN2P3 2024)")
    print("=" * 72)

    # 1. Load & prepare IN2P3 2024 10,000-job dataset
    splits = load_and_split_dataset(csv_path=data_csv, seed=42)
    print(
        f"[1/5] Dataset prepared ({data_csv.name}): {len(splits.full_df)} jobs "
        f"(KnowledgeBase={len(splits.train_df)}, Calibration={len(splits.cal_df)}, Test={len(splits.test_df)})"
    )

    # 2. Offline Pipeline: Build ChromaDB Vector Knowledge Base & evaluate RAG strategies
    rag_model = RAGMemoryPredictor(
        chroma_dir=chroma_dir,
        top_k=top_k,
        seed=42,
        embedding_backend=embedding_backend,
    )
    rag_model.fit(splits.train_df)
    model_eval_df = rag_model.evaluate_all(splits.test_df)
    feat_imp_df = rag_model.get_feature_importances()

    model_eval_df.to_csv(out_dir / "ml_model_metrics.csv", index=False)
    feat_imp_df.to_csv(out_dir / "feature_importances.csv", index=False)
    rag_model.save(model_dir / "rag_predictor.joblib")

    print(f"\n[2/5] ChromaDB RAG Memory Prediction Quality (KB={rag_model.kb_size} docs, Test={len(splits.test_df)}):")
    print(model_eval_df.to_string(index=False))

    # 3. Runtime Pipeline: Retrieve & reason on Calibration + Test slices, calibrate Adaptive HPMO
    cal_preds, cal_unc = rag_model.predict_with_uncertainty(splits.cal_df)
    test_preds, test_unc = rag_model.predict_with_uncertainty(splits.test_df)

    hpmo_policy = AdaptiveHPMOPolicy(
        failure_cost_weight=default_failure_weight,
        uncertainty_weight=0.35,
        min_history=8,
        cold_start_quantile=0.94,
    ).fit(splits.cal_df, cal_preds, cal_unc)

    joblib.dump(
        {
            "policy": hpmo_policy,
            "category_maps": splits.category_maps,
            "full_df": splits.full_df,
            "dataset_name": data_csv.name,
        },
        model_dir / "hpmo_runtime.joblib",
    )

    # 4. Controlled comparison on identical IN2P3 2024 test workload in HPMO Simulator
    policies = [
        UserRequestedPolicy(),
        RawRAGPolicy(),
        FixedMarginPolicy(margin_pct=0.25),
        hpmo_policy,
    ]
    summary_df, details_dict = compare_policies(splits.test_df, test_preds, test_unc, policies)
    summary_df.to_csv(out_dir / "policy_comparison.csv", index=False)

    print("\n[3/5] Simulated HPC Policy Comparison (Identical IN2P3 Test Workload):")
    cols_show = [
        "policy",
        "job_failure_rate_pct",
        "effective_utilization_pct",
        "total_wasted_gb",
        "waste_reduction_vs_user_pct",
        "cold_start_jobs",
    ]
    print(summary_df[cols_show].to_string(index=False))

    # Cold-start breakdown
    hpmo_jobs = details_dict[hpmo_policy.name]
    cold_slice = hpmo_jobs[hpmo_jobs["is_cold_start"]]
    warm_slice = hpmo_jobs[~hpmo_jobs["is_cold_start"]]
    cold_summary = pd.DataFrame(
        [
            {
                "segment": "Warm-History Jobs",
                "num_jobs": len(warm_slice),
                "failure_rate_pct": round(100.0 * warm_slice["job_failed"].mean(), 2) if len(warm_slice) else 0.0,
                "avg_waste_gb": round(float(warm_slice["wasted_mem_gb"].mean()), 2) if len(warm_slice) else 0.0,
            },
            {
                "segment": "Cold-Start Jobs (Fallback)",
                "num_jobs": len(cold_slice),
                "failure_rate_pct": round(100.0 * cold_slice["job_failed"].mean(), 2) if len(cold_slice) else 0.0,
                "avg_waste_gb": round(float(cold_slice["wasted_mem_gb"].mean()), 2) if len(cold_slice) else 0.0,
            },
        ]
    )
    cold_summary.to_csv(out_dir / "cold_start_breakdown.csv", index=False)
    print("\n[4/5] Cold-Start vs. Warm-History Breakdown (HPMO-RAG):")
    print(cold_summary.to_string(index=False))

    # 5. Sweep tunable failure_cost_weight parameter for trade-off analysis
    sweep_rows = []
    for w in [1.5, 3.0, 5.0, 8.0, 12.0, 18.0, 28.0, 45.0]:
        swept_policy = AdaptiveHPMOPolicy(
            failure_cost_weight=w,
            uncertainty_weight=0.35,
            min_history=8,
            cold_start_quantile=0.94,
        ).fit(splits.cal_df, cal_preds, cal_unc)
        alloc = swept_policy.allocate(splits.test_df, test_preds, test_unc)
        summ, _ = simulate_policy(splits.test_df, alloc)
        summ["failure_cost_weight"] = w
        sweep_rows.append(summ)

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(out_dir / "tradeoff_sweep.csv", index=False)

    # Generate figures
    plot_rag_models_and_drivers(model_eval_df, feat_imp_df, fig_dir / "01_ml_model_comparison.png")
    plot_policy_comparison(summary_df, fig_dir / "02_policy_comparison.png")
    plot_tradeoff_curve(sweep_df, default_failure_weight, fig_dir / "03_tradeoff_curve.png")
    plot_sample_jobs(details_dict, fig_dir / "04_sample_job_allocations.png")

    print(f"\n[5/5] Saved ChromaDB KB to {chroma_dir}, reports to {out_dir}, and charts to {fig_dir}")
    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run HPMO-RAG end-to-end evaluation pipeline.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional path to IN2P3/Slurm-style job CSV.")
    parser.add_argument("--weight", type=float, default=12.0, help="Default failure cost weight (trade-off knob).")
    parser.add_argument("--top-k", type=int, default=12, help="Number of similar jobs retrieved from ChromaDB.")
    parser.add_argument(
        "--embedding-backend",
        choices=["local", "google"],
        default="local",
        help="Embedding provider for ChromaDB ('local' offline hybrid or 'google' GenAI embeddings).",
    )
    args = parser.parse_args()
    run_pipeline(
        csv_path=args.csv,
        default_failure_weight=args.weight,
        embedding_backend=args.embedding_backend,
        top_k=args.top_k,
    )
