"""HPMO-RAG Web Dashboard (Streamlit) — ChromaDB Retrieval-Augmented HPC Memory Allocator."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hpmo_mplconfig"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.allocator import (
    AdaptiveHPMOPolicy,
    FixedMarginPolicy,
    RawRAGPolicy,
    UserRequestedPolicy,
)
from src.data_pipeline import (
    DEFAULT_DATASET_PATH,
    assign_cpu_group,
    assign_ram_group,
    load_and_split_dataset,
)
from src.plots import (
    plot_policy_comparison,
    plot_rag_models_and_drivers,
    plot_sample_jobs,
    plot_tradeoff_curve,
)
from src.rag_model import RAGMemoryPredictor
from src.simulator import compare_policies, simulate_policy

BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = DEFAULT_DATASET_PATH
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
MODEL_DIR = OUT_DIR / "models"
CHROMA_DIR = OUT_DIR / "chroma_db"

DEFAULT_PRESETS = {
    "HTC Standard (1 CPU, 3 GB)": ("user0137", "htc_1cpu_1-4gb", "htc", "account035", 1, 600, 3.0),
    "HPC Parallel (20 CPUs, 70 GB)": ("user0250", "hpc_17-32cpus_64-256gb", "hpc", "account013", 20, 1440, 70.3),
    "GPU Workload (5 CPUs, 7.8 GB)": ("user0486", "gpu_5-8cpus_4-16gb", "gpu", "account078", 5, 1440, 7.8),
    "New Researcher (Cold-Start)": ("new_in2p3_user", "unseen_hpc_workflow", "hpc", "account_new", 8, 240, 48.0),
}


def run_full_experiment(csv_path: Path | None = None, weight: float = 12.0) -> dict:
    """Build ChromaDB KB, calibrate HPMO-RAG, simulate all policies, and save outputs."""
    target_csv = csv_path or DATA_CSV
    splits = load_and_split_dataset(csv_path=target_csv, seed=42)

    rag_model = RAGMemoryPredictor(chroma_dir=CHROMA_DIR, top_k=12, seed=42)
    rag_model.fit(splits.train_df)

    model_eval_df = rag_model.evaluate_all(splits.test_df)
    feat_imp_df = rag_model.get_feature_importances()

    cal_preds, cal_unc = rag_model.predict_with_uncertainty(splits.cal_df)
    test_preds, test_unc = rag_model.predict_with_uncertainty(splits.test_df)

    hpmo = AdaptiveHPMOPolicy(
        failure_cost_weight=weight,
        uncertainty_weight=0.35,
        min_history=5,
        cold_start_quantile=0.90,
    ).fit(splits.cal_df, cal_preds, cal_unc)

    policies = [UserRequestedPolicy(), RawRAGPolicy(), FixedMarginPolicy(0.25), hpmo]
    summary_df, details_dict = compare_policies(splits.test_df, test_preds, test_unc, policies)

    hpmo_jobs = details_dict[hpmo.name]
    cold_slice = hpmo_jobs[hpmo_jobs["is_cold_start"]]
    warm_slice = hpmo_jobs[~hpmo_jobs["is_cold_start"]]
    cold_df = pd.DataFrame(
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

    sweep_rows = []
    for w in [1.5, 3.0, 5.0, 8.0, 12.0, 18.0, 28.0, 45.0]:
        sp = AdaptiveHPMOPolicy(
            failure_cost_weight=w,
            uncertainty_weight=0.35,
            min_history=5,
            cold_start_quantile=0.90,
        ).fit(splits.cal_df, cal_preds, cal_unc)
        summ, _ = simulate_policy(splits.test_df, sp.allocate(splits.test_df, test_preds, test_unc))
        summ["failure_cost_weight"] = w
        sweep_rows.append(summ)
    sweep_df = pd.DataFrame(sweep_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_eval_df.to_csv(OUT_DIR / "ml_model_metrics.csv", index=False)
    feat_imp_df.to_csv(OUT_DIR / "feature_importances.csv", index=False)
    summary_df.to_csv(OUT_DIR / "policy_comparison.csv", index=False)
    cold_df.to_csv(OUT_DIR / "cold_start_breakdown.csv", index=False)
    sweep_df.to_csv(OUT_DIR / "tradeoff_sweep.csv", index=False)

    rag_model.save(MODEL_DIR / "rag_predictor.joblib")
    runtime_bundle = {
        "policy": hpmo,
        "category_maps": splits.category_maps,
        "full_df": splits.full_df,
        "dataset_name": target_csv.name,
    }
    joblib.dump(runtime_bundle, MODEL_DIR / "hpmo_runtime.joblib")

    plot_rag_models_and_drivers(model_eval_df, feat_imp_df, FIG_DIR / "01_ml_model_comparison.png")
    plot_policy_comparison(summary_df, FIG_DIR / "02_policy_comparison.png")
    plot_tradeoff_curve(sweep_df, weight, FIG_DIR / "03_tradeoff_curve.png")
    plot_sample_jobs(details_dict, FIG_DIR / "04_sample_job_allocations.png")

    return {
        "rag": rag_model,
        "runtime": runtime_bundle,
        "cal_df": splits.cal_df,
        "cal_preds": cal_preds,
        "cal_unc": cal_unc,
        "test_df": splits.test_df,
        "test_preds": test_preds,
        "test_unc": test_unc,
    }


@st.cache_resource(show_spinner="Loading ChromaDB RAG knowledge base (IN2P3 2024)...")
def load_artifacts() -> dict:
    """Load saved RAG predictor & ChromaDB vector index and precompute calibration/test predictions."""
    rag_path = MODEL_DIR / "rag_predictor.joblib"
    runtime_path = MODEL_DIR / "hpmo_runtime.joblib"

    if not rag_path.exists() or not runtime_path.exists() or not CHROMA_DIR.exists():
        return run_full_experiment()

    rag_model: RAGMemoryPredictor = joblib.load(rag_path)
    runtime_bundle: dict = joblib.load(runtime_path)
    full_df: pd.DataFrame = runtime_bundle["full_df"]
    n = len(full_df)
    cal_df = full_df.iloc[int(n * 0.60) : int(n * 0.80)].copy().reset_index(drop=True)
    test_df = full_df.iloc[int(n * 0.80) :].copy().reset_index(drop=True)

    cal_preds, cal_unc = rag_model.predict_with_uncertainty(cal_df)
    test_preds, test_unc = rag_model.predict_with_uncertainty(test_df)

    return {
        "rag": rag_model,
        "runtime": runtime_bundle,
        "cal_df": cal_df,
        "cal_preds": cal_preds,
        "cal_unc": cal_unc,
        "test_df": test_df,
        "test_preds": test_preds,
        "test_unc": test_unc,
    }


def build_single_job_df(
    full_df: pd.DataFrame,
    category_maps: dict[str, dict[str, int]],
    user_id: str,
    command: str,
    partition: str,
    account: str,
    req_cpus: int,
    req_time: int,
    req_mem: float,
) -> pd.DataFrame:
    """Construct a single-row submission profile compatible with RAGMemoryPredictor."""
    user_hist = full_df[full_df["user_id"] == user_id]["actual_max_rss_gb"]
    cmd_hist = full_df[full_df["command"] == command]["actual_max_rss_gb"]
    global_median = float(full_df["actual_max_rss_gb"].median())

    cpu_grp = str(assign_cpu_group(pd.Series([float(req_cpus)])).iloc[0])
    ram_grp = str(assign_ram_group(pd.Series([float(req_mem)])).iloc[0])

    return pd.DataFrame(
        [
            {
                "user_id": user_id,
                "account": account,
                "partition": partition,
                "command": command,
                "cpu_group": cpu_grp,
                "ram_group": ram_grp,
                "req_cpus": float(req_cpus),
                "req_gpus": 1.0 if "gpu" in partition else 0.0,
                "el9": 0.0,
                "req_timelimit_min": float(req_time),
                "req_mem_gb": float(req_mem),
                "req_mem_per_cpu": float(req_mem) / max(req_cpus, 1),
                "log_req_mem": float(np.log1p(req_mem)),
                "submit_hour": 14.0,
                "day_of_week": 2.0,
                "queue_load": float(full_df["queue_load"].median()),
                "user_hist_count": float(len(user_hist)),
                "user_hist_mean_mem": float(user_hist.mean()) if len(user_hist) > 0 else global_median,
                "user_hist_std_mem": float(user_hist.std(ddof=1)) if len(user_hist) > 1 else 0.0,
                "cmd_hist_count": float(len(cmd_hist)),
                "cmd_hist_mean_mem": float(cmd_hist.mean()) if len(cmd_hist) > 0 else global_median,
                "cmd_hist_std_mem": float(cmd_hist.std(ddof=1)) if len(cmd_hist) > 1 else 0.0,
                "account_code": category_maps["account"].get(account, -1),
                "partition_code": category_maps["partition"].get(partition, -1),
                "command_code": category_maps["command"].get(command, -1),
                "user_code": category_maps["user_id"].get(user_id, -1),
            }
        ]
    )


def apply_preset(preset_name: str, full_df: pd.DataFrame) -> None:
    """Populate session state inputs from a quick IN2P3 preset."""
    u, cmd, part, acct, cpus, tmin, req = DEFAULT_PRESETS[preset_name]
    if preset_name.startswith("HTC") and not full_df.empty:
        top_u = str(full_df["user_id"].value_counts().index[0])
        top_a = str(full_df.loc[full_df["user_id"] == top_u, "account"].iloc[0])
        u, acct = top_u, top_a
    st.session_state["calc_user"] = u
    st.session_state["calc_cmd"] = cmd
    st.session_state["calc_part"] = part
    st.session_state["calc_acct"] = acct
    st.session_state["calc_cpus"] = cpus
    st.session_state["calc_time"] = tmin
    st.session_state["calc_req_mem"] = float(req)


def render_calculator_tab(state: dict) -> None:
    """Tab 1: Single-job RAG Memory Calculator with live ChromaDB retrieval."""
    rag: RAGMemoryPredictor = state["rag"]
    runtime: dict = state["runtime"]
    full_df: pd.DataFrame = runtime["full_df"]
    category_maps: dict = runtime["category_maps"]

    if "calc_user" not in st.session_state:
        apply_preset("HTC Standard (1 CPU, 3 GB)", full_df)

    st.markdown("**Try a Quick IN2P3 2024 Preset:**")
    p_cols = st.columns(len(DEFAULT_PRESETS))
    for idx, name in enumerate(DEFAULT_PRESETS):
        if p_cols[idx].button(name, width="stretch"):
            apply_preset(name, full_df)

    cmd_options = sorted(set(full_df["command"].astype(str).unique()).union({v[1] for v in DEFAULT_PRESETS.values()}))
    part_options = sorted(set(full_df["partition"].astype(str).unique()).union({v[2] for v in DEFAULT_PRESETS.values()}))
    acct_options = sorted(set(full_df["account"].astype(str).unique()).union({v[3] for v in DEFAULT_PRESETS.values()}))
    cpu_options = sorted(set([1, 2, 4, 5, 8, 16, 20, 32, 64]).union(full_df["req_cpus"].astype(int).unique().tolist()))

    left_col, right_col = st.columns([5, 7], gap="large")

    with left_col:
        st.subheader("1. Incoming HPC Job Details")
        user_id = st.text_input(
            "User ID (try any new name like `new_in2p3_user` for Cold-Start)",
            key="calc_user",
        )
        c1, c2 = st.columns(2)
        command = c1.selectbox("Workload Profile", cmd_options, key="calc_cmd")
        partition = c2.selectbox("Cluster Partition", part_options, key="calc_part")
        c3, c4 = st.columns(2)
        account = c3.selectbox("Project Account", acct_options, key="calc_acct")
        req_cpus = c4.selectbox("CPUs Requested", cpu_options, key="calc_cpus")
        c5, c6 = st.columns(2)
        req_time = c5.number_input("Time Limit (minutes)", min_value=1, max_value=20160, step=30, key="calc_time")
        req_mem = c6.number_input("User Requested RAM (GB)", min_value=0.5, max_value=512.0, step=1.0, key="calc_req_mem")

        weight = st.slider(
            "Safety vs. Saving Slider (Failure Cost Weight)",
            min_value=2,
            max_value=45,
            value=12,
            step=1,
            help="Lower saves more RAM; higher adds extra safety margin to prevent job crashes.",
        )
        mode_tag = "Aggressive RAM Saving" if weight < 6 else ("Balanced (Recommended)" if weight <= 18 else "Ultra Safe")
        st.caption(f"Current preference: **{mode_tag}** (Weight = {weight})")

        with st.expander("Optional: Gemini LLM Reasoning Settings"):
            default_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
            api_key_input = st.text_input("Gemini API Key", value=default_key, type="password")
            use_llm = st.checkbox("Use Gemini LLM (`gemini-2.5-flash`) on retrieved ChromaDB jobs", value=bool(default_key))

    policy = AdaptiveHPMOPolicy(
        failure_cost_weight=float(weight),
        uncertainty_weight=0.35,
        min_history=5,
        cold_start_quantile=0.90,
    ).fit(state["cal_df"], state["cal_preds"], state["cal_unc"])

    job_df = build_single_job_df(
        full_df,
        category_maps,
        user_id.strip() or "new_user",
        command,
        partition,
        account,
        int(req_cpus),
        int(req_time),
        float(req_mem),
    )

    explanation = rag.explain_single_job(
        job_df,
        use_llm=use_llm,
        gemini_api_key=api_key_input.strip() or None,
    )
    pred_gb = np.array([explanation.predicted_mem_gb], dtype=float)
    unc_gb = np.array([explanation.uncertainty_gb], dtype=float)
    alloc = policy.allocate(job_df, pred_gb, unc_gb)

    raw_pred = float(pred_gb[0])
    unc = float(unc_gb[0])
    margin = float(alloc.safety_margin_gb[0])
    final_grant = float(alloc.granted_mem_gb[0])
    is_cold = bool(alloc.is_cold_start[0])
    saved_gb = float(req_mem) - final_grant

    with right_col:
        st.subheader("2. HPMO-RAG Memory Recommendation")
        m1, m2, m3 = st.columns(3)
        m1.metric("Recommended RAM Grant", f"{final_grant:.2f} GB")
        if saved_gb >= 0:
            pct = 100.0 * saved_gb / max(float(req_mem), 0.1)
            m2.metric("RAM Saved vs. User", f"{saved_gb:.2f} GB", f"{pct:.0f}% less")
        else:
            m2.metric("Extra Safety Added", f"+{-saved_gb:.2f} GB", "Prevents OOM", delta_color="off")

        m3.metric(
            "Allocation Mode",
            "Cold-Start Fallback" if is_cold else "Adaptive Profile",
            f"OOM Risk: {explanation.risk_level}",
            delta_color="off",
        )

        st.markdown("---")
        b1, b2, b3 = st.columns(3)
        b1.info(f"**User Asked For**\n\n### {float(req_mem):.2f} GB")
        b2.warning(f"**RAG Raw Estimate**\n\n### {raw_pred:.2f} GB (±{unc:.2f})")
        b3.success(f"**Smart Safety Buffer**\n\n### +{margin:.2f} GB")

        st.info(f"**{explanation.reasoning_mode}:** {explanation.reasoning_summary}")

        mem_int = max(1, int(round(final_grant)))
        sbatch_cmd = f"sbatch --partition={partition} --cpus-per-task={int(req_cpus)} --mem={mem_int}G {command}.sh"
        st.markdown("**Ready-to-use Slurm Command:**")
        st.code(sbatch_cmd, language="bash")

        fig, ax = plt.subplots(figsize=(6.4, 2.3))
        labels = ["Proposed HPMO-RAG", "Raw RAG Estimate", "User Request"]
        vals = [final_grant, raw_pred, float(req_mem)]
        colors = ["#059669", "#d97706", "#64748b"]
        bars = ax.barh(labels, vals, color=colors, height=0.52)
        max_x = max(vals) * 1.25 if max(vals) > 0 else 10.0
        ax.set_xlim(0, max_x)
        ax.set_xlabel("Memory (GB)")
        ax.set_title("Comparison for This Job", fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(v + max_x * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.2f} GB", va="center", fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        with st.expander("Top Retrieved Similar Jobs from ChromaDB", expanded=True):
            st.dataframe(explanation.retrieved_jobs.head(8), width="stretch", hide_index=True)


def render_simulation_tab(state: dict) -> None:
    """Tab 2: Interactive policy comparison & IN2P3/Slurm CSV upload."""
    st.subheader("Compare All 4 Allocation Policies on Identical IN2P3 2024 Workload")
    st.write(
        "Adjust the trade-off slider below to see how **Proposed Adaptive RAG (HPMO)** balances memory waste "
        f"against job OOM risk across {len(state['test_df']):,} real IN2P3 2024 test jobs, or upload your own CSV."
    )

    c_left, c_right = st.columns([3, 2], gap="large")
    with c_left:
        sim_weight = st.slider(
            "Live HPMO Failure-Cost Weight (Updates Simulation Instantly)",
            min_value=2,
            max_value=45,
            value=12,
            step=1,
            key="sim_weight_slider",
        )
    with c_right:
        uploaded = st.file_uploader("Optional: Upload Custom IN2P3 / Slurm CSV", type=["csv"])
        if uploaded is not None and st.button("Rebuild ChromaDB & Simulate CSV", type="primary", width="stretch"):
            tmp_csv = Path(tempfile.gettempdir()) / "hpmo_uploaded_jobs.csv"
            tmp_csv.write_bytes(uploaded.getvalue())
            with st.spinner("Indexing ChromaDB knowledge base and running HPMO simulation..."):
                run_full_experiment(csv_path=tmp_csv, weight=float(sim_weight))
                load_artifacts.clear()
            st.success("Custom CSV simulation complete!")
            st.rerun()

    test_df: pd.DataFrame = state["test_df"]
    test_preds: np.ndarray = state["test_preds"]
    test_unc: np.ndarray = state["test_unc"]

    hpmo_live = AdaptiveHPMOPolicy(
        failure_cost_weight=float(sim_weight),
        uncertainty_weight=0.35,
        min_history=5,
        cold_start_quantile=0.90,
    ).fit(state["cal_df"], state["cal_preds"], state["cal_unc"])

    policies = [UserRequestedPolicy(), RawRAGPolicy(), FixedMarginPolicy(0.25), hpmo_live]
    summary_df, details_dict = compare_policies(test_df, test_preds, test_unc, policies)

    hpmo_row = summary_df[summary_df["policy"] == hpmo_live.name].iloc[0]
    raw_row = summary_df[summary_df["policy"].str.contains("Raw RAG")].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("HPMO Waste Reduced vs. User", f"{hpmo_row['waste_reduction_vs_user_pct']:.1f}%")
    k2.metric(
        "HPMO Job Failure Rate",
        f"{hpmo_row['job_failure_rate_pct']:.2f}%",
        f"vs. {raw_row['job_failure_rate_pct']:.1f}% Raw RAG",
    )
    k3.metric("Effective Utilization", f"{hpmo_row['effective_utilization_pct']:.1f}%")
    k4.metric("Cold-Start Jobs Handled", f"{int(hpmo_row['cold_start_jobs'])}")

    display_df = summary_df[
        [
            "policy",
            "job_failure_rate_pct",
            "effective_utilization_pct",
            "total_wasted_gb",
            "waste_reduction_vs_user_pct",
            "avg_safety_margin_gb",
            "cold_start_jobs",
        ]
    ].rename(
        columns={
            "policy": "Allocation Policy",
            "job_failure_rate_pct": "Failure Rate (%)",
            "effective_utilization_pct": "Effective Utilization (%)",
            "total_wasted_gb": "Total Wasted RAM (GB)",
            "waste_reduction_vs_user_pct": "Waste Saved vs. User (%)",
            "avg_safety_margin_gb": "Avg Safety Margin (GB)",
            "cold_start_jobs": "Cold-Start Jobs",
        }
    )
    st.dataframe(display_df, width="stretch", hide_index=True)

    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        live_comp_fig = Path(tempfile.gettempdir()) / "hpmo_live_policy_comparison.png"
        plot_policy_comparison(summary_df, live_comp_fig)
        st.image(str(live_comp_fig), caption="Controlled Comparison on Identical Test Workload", width="stretch")
    with col_b:
        tradeoff_fig = FIG_DIR / "03_tradeoff_curve.png"
        if not tradeoff_fig.exists():
            run_full_experiment(weight=float(sim_weight))
        st.image(str(tradeoff_fig), caption="Wastage vs. Failure Trade-Off Curve", width="stretch")

    hpmo_jobs = details_dict[hpmo_live.name]
    cold_slice = hpmo_jobs[hpmo_jobs["is_cold_start"]]
    warm_slice = hpmo_jobs[~hpmo_jobs["is_cold_start"]]
    cold_table = pd.DataFrame(
        [
            {
                "Segment": "Warm-History Jobs",
                "Jobs": len(warm_slice),
                "Failure Rate (%)": round(100.0 * warm_slice["job_failed"].mean(), 2) if len(warm_slice) else 0.0,
                "Avg Waste (GB)": round(float(warm_slice["wasted_mem_gb"].mean()), 2) if len(warm_slice) else 0.0,
            },
            {
                "Segment": "Cold-Start Jobs (Fallback)",
                "Jobs": len(cold_slice),
                "Failure Rate (%)": round(100.0 * cold_slice["job_failed"].mean(), 2) if len(cold_slice) else 0.0,
                "Avg Waste (GB)": round(float(cold_slice["wasted_mem_gb"].mean()), 2) if len(cold_slice) else 0.0,
            },
        ]
    )
    st.markdown("**Cold-Start vs. Warm-History Breakdown (HPMO-RAG):**")
    st.dataframe(cold_table, width="stretch", hide_index=True)


def render_models_tab(state: dict) -> None:
    """Tab 3: ChromaDB RAG evaluation, IN2P3 2024 overview, and 2-pipeline architecture."""
    st.subheader("ChromaDB RAG Prediction Quality & System Architecture")

    rag: RAGMemoryPredictor = state["rag"]
    eval_df = rag.evaluate_all(state["test_df"]).rename(
        columns={
            "model": "RAG Strategy",
            "mae_gb": "MAE (GB)",
            "rmse_gb": "RMSE (GB)",
            "r2": "R² Accuracy Score",
        }
    )
    eval_df["MAE (GB)"] = eval_df["MAE (GB)"].round(2)
    eval_df["RMSE (GB)"] = eval_df["RMSE (GB)"].round(2)
    eval_df["R² Accuracy Score"] = eval_df["R² Accuracy Score"].round(3)

    st.dataframe(eval_df[["RAG Strategy", "R² Accuracy Score", "MAE (GB)", "RMSE (GB)"]], width="stretch", hide_index=True)

    fig1 = FIG_DIR / "01_ml_model_comparison.png"
    fig4 = FIG_DIR / "04_sample_job_allocations.png"
    if not fig1.exists() or not fig4.exists():
        run_full_experiment()

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.image(str(fig1), caption="ChromaDB RAG Accuracy & Top Memory Drivers", width="stretch")
    with c2:
        st.image(str(fig4), caption="Sample IN2P3 Job Allocations: User vs. Raw RAG vs. HPMO-RAG", width="stretch")

    st.markdown("---")
    st.markdown("### HPMO-RAG Framework Architecture (Retrieve • Reason • Recommend)")
    s1, s2, s3, s4 = st.columns(4)
    s1.info("**1. Offline KB (IN2P3 2024)**\n\n10,000 stratified IN2P3 jobs converted into structured documents + metadata and indexed in **ChromaDB**.")
    s2.info("**2. Query & Retrieve**\n\nIncoming job profile is embedded with the same model to retrieve top-*k* similar jobs from ChromaDB.")
    s3.success("**3. Context / LLM Reasoning**\n\nSimilarity-weighted or Gemini LLM reasoning estimates peak RAM (`MaxRSS`) + uncertainty + risk.")
    s4.info("**4. Adaptive Grant & Simulator**\n\nApplies calibrated safety buffer + cold-start fallback, then evaluates wastage & OOM in HPMO Simulator.")


def main() -> None:
    st.set_page_config(
        page_title="HPMO-RAG — Smart HPC Memory Allocator",
        page_icon="🧠",
        layout="wide",
    )

    st.title("HPMO-RAG — Smart HPC Memory Allocator (IN2P3 2024)")
    st.caption(
        "Retrieval-Augmented Adaptive Memory Allocation Framework using ChromaDB & CC-IN2P3 2024 Traces  |  "
        "Acropolis Institute of Technology & Research (Dept. of IT)"
    )

    state = load_artifacts()

    tab_calc, tab_sim, tab_models = st.tabs(
        [
            "⚡ Smart RAG Calculator",
            "🔬 Policy Simulator & Trade-Off",
            "📊 RAG Architecture & Metrics",
        ]
    )

    with tab_calc:
        render_calculator_tab(state)
    with tab_sim:
        render_simulation_tab(state)
    with tab_models:
        render_models_tab(state)


if __name__ == "__main__":
    main()
