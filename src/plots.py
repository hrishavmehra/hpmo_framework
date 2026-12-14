"""Visualization utilities for HPMO-RAG retrieval accuracy, policy comparisons, and trade-offs."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hpmo_mplconfig"))

import matplotlib
if not os.environ.get("HPMO_GUI_MODE"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
    }
)


def plot_rag_models_and_drivers(
    model_eval_df: pd.DataFrame,
    feat_imp_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot R^2 / MAE across RAG retrieval strategies and top IN2P3 memory drivers."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

    models = model_eval_df["model"].tolist()
    short_models = [
        m.replace("HPMO-RAG (Weighted Context)", "HPMO-RAG\n(Weighted)")
        .replace("RAG Mean (k=5)", "RAG Mean\n(k=5)")
        .replace("RAG Top-1 Nearest", "RAG Top-1\nNearest")
        for m in models
    ]
    x = np.arange(len(models))
    r2_vals = model_eval_df["r2"].to_numpy()
    mae_vals = model_eval_df["mae_gb"].to_numpy()

    ax1 = axes[0]
    colors = ["#059669", "#2563eb", "#f59e0b"][: len(models)]
    bars = ax1.bar(x, np.maximum(0.0, r2_vals), width=0.5, color=colors)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_models)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("R² Score (Higher is Better)")
    ax1.set_title("ChromaDB RAG Prediction Quality (IN2P3 2024 Test Set)")
    for bar, r2, mae in zip(bars, r2_vals, mae_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"R²={r2:.2f}\nMAE={mae:.2f} GB",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    top_feats = feat_imp_df.head(10).iloc[::-1]
    ax2 = axes[1]
    ax2.barh(top_feats["feature"], top_feats["importance"] * 100.0, color="#0f766e")
    ax2.set_xlabel("Relative Driver Weight (%)")
    ax2.set_title("Top Context Drivers in IN2P3 RAG Retrieval")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# Backward-compatible alias
plot_ml_models_and_features = plot_rag_models_and_drivers


def plot_policy_comparison(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Memory Wastage, Utilization, and Job Failure Rate across all policies."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    policies = summary_df["policy"].tolist()
    short_labels = [
        p.replace("Conventional (User-Requested)", "User\nRequested")
        .replace("Raw RAG (Zero Margin)", "Raw RAG\n(Zero Margin)")
        .replace("Fixed Margin (+25% RAG)", "Fixed\n+25% RAG")
        .replace("Proposed Adaptive RAG (HPMO)", "Proposed\nHPMO-RAG")
        for p in policies
    ]
    colors = ["#8c8c8c", "#d95f02", "#7570b3", "#1b9e77"][: len(policies)]
    x = np.arange(len(policies))

    metrics = [
        ("total_wasted_gb", "Total Wasted Memory (GB)\n(Lower is Better)", axes[0]),
        ("effective_utilization_pct", "Effective Memory Utilization (%)\n(Higher is Better)", axes[1]),
        ("job_failure_rate_pct", "Job Failure / OOM Rate (%)\n(Lower is Better)", axes[2]),
    ]

    for col, title, ax in metrics:
        vals = summary_df[col].to_numpy()
        bars = ax.bar(x, vals, color=colors, width=0.58)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        max_v = max(float(np.max(vals)), 1.0)
        ax.set_ylim(0, max_v * 1.24)
        for bar, v in zip(bars, vals):
            fmt = f"{v:,.0f}" if col == "total_wasted_gb" else f"{v:.1f}%"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max_v * 0.02,
                fmt,
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle(
        "Controlled Comparison of Memory Allocation Policies (IN2P3 2024 Test Workload)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_tradeoff_curve(sweep_df: pd.DataFrame, default_weight: float, out_path: Path) -> None:
    """Plot wastage vs. job-failure rate as the tunable parameter varies."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    ax.plot(
        sweep_df["total_wasted_gb"],
        sweep_df["job_failure_rate_pct"],
        marker="o",
        linewidth=2.2,
        color="#1b9e77",
        label="Adaptive HPMO-RAG (varying failure_cost_weight)",
    )

    for _, row in sweep_df.iterrows():
        w = row["failure_cost_weight"]
        ax.annotate(
            f"w={w:g}",
            (row["total_wasted_gb"], row["job_failure_rate_pct"]),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8,
        )

    default_row = sweep_df.loc[(sweep_df["failure_cost_weight"] - default_weight).abs().idxmin()]
    ax.scatter(
        [default_row["total_wasted_gb"]],
        [default_row["job_failure_rate_pct"]],
        color="#e7298a",
        s=120,
        zorder=5,
        label=f"Selected Operating Point (w={default_weight:g})",
    )

    ax.set_xlabel("Total Wasted Memory on Test Workload (GB)")
    ax.set_ylabel("Job Failure / Under-Allocation Rate (%)")
    ax.set_title("HPMO-RAG Tunable Wastage vs. Job-Failure Trade-Off Curve")
    ax.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_sample_jobs(details_dict: dict[str, pd.DataFrame], out_path: Path, n_samples: int = 8) -> None:
    """Show concrete IN2P3 jobs comparing Actual MaxRSS vs User vs Raw RAG vs HPMO-RAG."""
    user_df = details_dict["Conventional (User-Requested)"]
    raw_key = next(k for k in details_dict if "Raw" in k)
    hpmo_key = next(k for k in details_dict if "Proposed" in k)
    raw_df = details_dict[raw_key]
    hpmo_df = details_dict[hpmo_key]

    rng = np.random.default_rng(7)
    cold_indices = hpmo_df.index[hpmo_df["is_cold_start"]].tolist()
    warm_indices = hpmo_df.index[~hpmo_df["is_cold_start"]].tolist()

    chosen: list[int] = []
    if cold_indices:
        chosen.append(int(cold_indices[0]))
    remaining = n_samples - len(chosen)
    if len(warm_indices) >= remaining:
        chosen.extend([int(i) for i in rng.choice(warm_indices, size=remaining, replace=False)])
    else:
        chosen.extend([int(i) for i in warm_indices])

    labels = [
        f"Job {int(hpmo_df.loc[i, 'job_id'])}\n({str(hpmo_df.loc[i, 'command'])[:12]})"
        + ("\n[COLD]" if hpmo_df.loc[i, "is_cold_start"] else "")
        for i in chosen
    ]

    actual_vals = [float(hpmo_df.loc[i, "actual_max_rss_gb"]) for i in chosen]
    user_vals = [float(user_df.loc[i, "granted_mem_gb"]) for i in chosen]
    raw_vals = [float(raw_df.loc[i, "granted_mem_gb"]) for i in chosen]
    hpmo_vals = [float(hpmo_df.loc[i, "granted_mem_gb"]) for i in chosen]

    x = np.arange(len(chosen))
    w = 0.20

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.bar(x - 1.5 * w, actual_vals, width=w, label="Actual Memory Used (MaxRSS)", color="#2b2b2b")
    ax.bar(x - 0.5 * w, user_vals, width=w, label="User-Requested", color="#8c8c8c")
    ax.bar(x + 0.5 * w, raw_vals, width=w, label="Raw RAG Prediction", color="#d95f02")
    ax.bar(x + 1.5 * w, hpmo_vals, width=w, label="Proposed HPMO-RAG Grant", color="#1b9e77")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Memory (GB)")
    ax.set_title("Per-Job Memory Allocation (IN2P3 2024): Actual Usage vs. 3 Policies")
    ax.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
