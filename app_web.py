"""HPMO Web Dashboard (Streamlit) — Simple, Interactive HPC Memory Allocator."""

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
    RawMLPolicy,
    UserRequestedPolicy,
)
from src.data_pipeline import load_and_split_dataset
from src.models import MemoryPredictorSuite
from src.plots import (
    plot_ml_models_and_features,
    plot_policy_comparison,
    plot_sample_jobs,
    plot_tradeoff_curve,
)
from src.simulator import compare_policies, simulate_policy

BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "data" / "slurm_jobs.csv"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
MODEL_DIR = OUT_DIR / "models"

COMMANDS = [
    "genome_assembly",
    "blast_align",
    "pytorch_train",
    "llm_infer",
    "cfd_sim",
    "molecular_dyn",
    "spark_etl",
    "montecarlo_sim",
    "rna_seq_novo",
]
PARTITIONS = ["compute", "highmem", "gpu", "debug"]
ACCOUNTS = ["bioinfo", "ai_lab", "physics", "analytics"]
CPU_OPTIONS = [2, 4, 8, 16, 32, 64]

PRESETS = {
    "Genome Assembly (Bioinfo)": ("user_005", "genome_assembly", "highmem", "bioinfo", 16, 240, 128),
    "PyTorch Training (AI Lab)": ("user_012", "pytorch_train", "gpu", "ai_lab", 8, 120, 64),
    "CFD Simulation (Physics)": ("user_008", "cfd_sim", "compute", "physics", 32, 480, 192),
    "New Student (Cold-Start)": ("new_student", "rna_seq_novo", "compute", "bioinfo", 8, 180, 96),
}


def run_full_experiment(csv_path: Path | None = None, weight: float = 12.0) -> dict:
    """Train models, calibrate HPMO, simulate all policies, and save outputs."""
    target_csv = csv_path or DATA_CSV
    splits = load_and_split_dataset(csv_path=target_csv, n_synthetic_jobs=7500, seed=42)
    suite = MemoryPredictorSuite(feature_cols=splits.feature_cols, seed=42)
    suite.fit(splits.train_df)

    model_eval_df = suite.evaluate_all(splits.test_df)
    feat_imp_df = suite.get_feature_importances("LightGBM")

    cal_preds, cal_unc = suite.predict_with_uncertainty(splits.cal_df)
    test_preds, test_unc = suite.predict_with_uncertainty(splits.test_df)

    hpmo = AdaptiveHPMOPolicy(
        failure_cost_weight=weight,
        uncertainty_weight=0.35,
        min_history=8,
        cold_start_quantile=0.94,
    ).fit(splits.cal_df, cal_preds, cal_unc)

    policies = [UserRequestedPolicy(), RawMLPolicy(), FixedMarginPolicy(0.25), hpmo]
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
            min_history=8,
            cold_start_quantile=0.94,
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

    suite.save(MODEL_DIR / "predictor_suite.joblib")
    runtime_bundle = {"policy": hpmo, "category_maps": splits.category_maps, "full_df": splits.full_df}
    joblib.dump(runtime_bundle, MODEL_DIR / "hpmo_runtime.joblib")

    plot_ml_models_and_features(model_eval_df, feat_imp_df, FIG_DIR / "01_ml_model_comparison.png")
    plot_policy_comparison(summary_df, FIG_DIR / "02_policy_comparison.png")
    plot_tradeoff_curve(sweep_df, weight, FIG_DIR / "03_tradeoff_curve.png")
    plot_sample_jobs(details_dict, FIG_DIR / "04_sample_job_allocations.png")

    return {
        "suite": suite,
        "runtime": runtime_bundle,
        "cal_df": splits.cal_df,
        "cal_preds": cal_preds,
        "cal_unc": cal_unc,
        "test_df": splits.test_df,
        "test_preds": test_preds,
        "test_unc": test_unc,
    }


@st.cache_resource(show_spinner="Loading HPMO LightGBM model...")
def load_artifacts() -> dict:
    """Load saved models and precompute calibration/test predictions."""
    suite_path = MODEL_DIR / "predictor_suite.joblib"
    runtime_path = MODEL_DIR / "hpmo_runtime.joblib"

    if not suite_path.exists() or not runtime_path.exists():
        return run_full_experiment()

    suite: MemoryPredictorSuite = joblib.load(suite_path)
    runtime_bundle: dict = joblib.load(runtime_path)
    full_df: pd.DataFrame = runtime_bundle["full_df"]
    n = len(full_df)
    cal_df = full_df.iloc[int(n * 0.60) : int(n * 0.80)].copy().reset_index(drop=True)
    test_df = full_df.iloc[int(n * 0.80) :].copy().reset_index(drop=True)

    cal_preds, cal_unc = suite.predict_with_uncertainty(cal_df)
    test_preds, test_unc = suite.predict_with_uncertainty(test_df)

    return {
        "suite": suite,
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
    """Construct a single-row feature frame compatible with MemoryPredictorSuite."""
    user_hist = full_df[full_df["user_id"] == user_id]["actual_max_rss_gb"]
    cmd_hist = full_df[full_df["command"] == command]["actual_max_rss_gb"]
    global_median = float(full_df["actual_max_rss_gb"].median())

    return pd.DataFrame(
        [
            {
                "user_id": user_id,
                "account": account,
                "partition": partition,
                "command": command,
                "req_cpus": float(req_cpus),
                "req_timelimit_min": float(req_time),
                "req_mem_gb": float(req_mem),
                "req_mem_per_cpu": float(req_mem) / req_cpus,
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


def apply_preset(preset_name: str) -> None:
    """Populate session state inputs from a quick preset."""
    u, cmd, part, acct, cpus, tmin, req = PRESETS[preset_name]
    st.session_state["calc_user"] = u
    st.session_state["calc_cmd"] = cmd
    st.session_state["calc_part"] = part
    st.session_state["calc_acct"] = acct
    st.session_state["calc_cpus"] = cpus
    st.session_state["calc_time"] = tmin
    st.session_state["calc_req_mem"] = req


def render_calculator_tab(state: dict) -> None:
    """Tab 1: Easy single-job RAM calculator."""
    if "calc_user" not in st.session_state:
        apply_preset("Genome Assembly (Bioinfo)")

    st.markdown("**Try a Quick Preset:**")
    p_cols = st.columns(len(PRESETS))
    for idx, name in enumerate(PRESETS):
        if p_cols[idx].button(name, width="stretch"):
            apply_preset(name)

    left_col, right_col = st.columns([5, 7], gap="large")

    with left_col:
        st.subheader("1. Enter Job Details")
        user_id = st.text_input(
            "User ID (try any new name like `new_student` for Cold-Start)",
            key="calc_user",
        )
        c1, c2 = st.columns(2)
        command = c1.selectbox("Program / Job Type", COMMANDS, key="calc_cmd")
        partition = c2.selectbox("Cluster Queue", PARTITIONS, key="calc_part")
        c3, c4 = st.columns(2)
        account = c3.selectbox("Department / Account", ACCOUNTS, key="calc_acct")
        req_cpus = c4.selectbox("CPUs Requested", CPU_OPTIONS, key="calc_cpus")
        c5, c6 = st.columns(2)
        req_time = c5.number_input("Time Limit (minutes)", min_value=15, max_value=2880, step=30, key="calc_time")
        req_mem = c6.number_input("User's Usual Request (GB)", min_value=2, max_value=512, step=4, key="calc_req_mem")

        weight = st.slider(
            "Safety vs. Saving Slider (Failure Cost Weight)",
            min_value=2,
            max_value=40,
            value=12,
            step=1,
            help="Lower saves more RAM; higher adds extra safety margin to prevent job crashes.",
        )
        mode_tag = "Aggressive RAM Saving" if weight < 6 else ("Balanced (Recommended)" if weight <= 18 else "Ultra Safe (Zero Crash)")
        st.caption(f"Current preference: **{mode_tag}** (Weight = {weight})")

    suite: MemoryPredictorSuite = state["suite"]
    runtime: dict = state["runtime"]
    full_df: pd.DataFrame = runtime["full_df"]
    category_maps: dict = runtime["category_maps"]

    policy = AdaptiveHPMOPolicy(
        failure_cost_weight=float(weight),
        uncertainty_weight=0.35,
        min_history=8,
        cold_start_quantile=0.94,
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

    pred_gb, unc_gb = suite.predict_with_uncertainty(job_df)
    alloc = policy.allocate(job_df, pred_gb, unc_gb)

    raw_pred = float(pred_gb[0])
    unc = float(unc_gb[0])
    margin = float(alloc.safety_margin_gb[0])
    final_grant = float(alloc.granted_mem_gb[0])
    is_cold = bool(alloc.is_cold_start[0])
    saved_gb = float(req_mem) - final_grant

    with right_col:
        st.subheader("2. HPMO Smart Memory Recommendation")
        m1, m2, m3 = st.columns(3)
        m1.metric("Recommended RAM Grant", f"{final_grant:.1f} GB")
        if saved_gb >= 0:
            pct = 100.0 * saved_gb / max(float(req_mem), 0.1)
            m2.metric("RAM Saved vs. User", f"{saved_gb:.1f} GB", f"{pct:.0f}% less")
        else:
            m2.metric("Extra Safety Added", f"+{-saved_gb:.1f} GB", "Prevents crash", delta_color="off")

        m3.metric(
            "Allocation Mode",
            "Cold-Start Fallback" if is_cold else "Adaptive Profile",
            "New user/job" if is_cold else "History matched",
            delta_color="off",
        )

        st.markdown("---")
        b1, b2, b3 = st.columns(3)
        b1.info(f"**User Asked For**\n\n### {float(req_mem):.1f} GB")
        b2.warning(f"**LightGBM Raw Guess**\n\n### {raw_pred:.1f} GB (±{unc:.1f})")
        b3.success(f"**Smart Safety Buffer**\n\n### +{margin:.1f} GB")

        mem_int = max(1, int(round(final_grant)))
        sbatch_cmd = f"sbatch --partition={partition} --cpus-per-task={int(req_cpus)} --mem={mem_int}G {command}.sh"
        st.markdown("**Ready-to-use Slurm Command (click copy icon on right):**")
        st.code(sbatch_cmd, language="bash")

        fig, ax = plt.subplots(figsize=(6.4, 2.4))
        labels = ["Proposed HPMO", "Raw AI Guess", "User Request"]
        vals = [final_grant, raw_pred, float(req_mem)]
        colors = ["#059669", "#d97706", "#64748b"]
        bars = ax.barh(labels, vals, color=colors, height=0.52)
        max_x = max(vals) * 1.25 if max(vals) > 0 else 10.0
        ax.set_xlim(0, max_x)
        ax.set_xlabel("Memory (GB)")
        ax.set_title("Comparison for This Job", fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(v + max_x * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.1f} GB", va="center", fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)


def render_simulation_tab(state: dict) -> None:
    """Tab 2: Interactive policy comparison & CSV upload."""
    st.subheader("Compare All 4 Allocation Policies on Identical Workload")
    st.write(
        "Adjust the trade-off slider below to see how **Proposed Adaptive HPMO** balances memory waste "
        "against job crash risk across 1,500 real-style test jobs, or upload your own Slurm CSV."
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
        uploaded = st.file_uploader("Optional: Upload Custom Slurm Job CSV", type=["csv"])
        if uploaded is not None and st.button("Train & Simulate Uploaded CSV", type="primary", width="stretch"):
            tmp_csv = Path(tempfile.gettempdir()) / "hpmo_uploaded_jobs.csv"
            tmp_csv.write_bytes(uploaded.getvalue())
            with st.spinner("Training ML models and running HPC simulation on uploaded CSV..."):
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
        min_history=8,
        cold_start_quantile=0.94,
    ).fit(state["cal_df"], state["cal_preds"], state["cal_unc"])

    policies = [UserRequestedPolicy(), RawMLPolicy(), FixedMarginPolicy(0.25), hpmo_live]
    summary_df, details_dict = compare_policies(test_df, test_preds, test_unc, policies)

    hpmo_row = summary_df[summary_df["policy"] == hpmo_live.name].iloc[0]
    raw_row = summary_df[summary_df["policy"].str.contains("Raw ML")].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("HPMO Waste Reduced vs. User", f"{hpmo_row['waste_reduction_vs_user_pct']:.1f}%")
    k2.metric(
        "HPMO Job Failure Rate",
        f"{hpmo_row['job_failure_rate_pct']:.2f}%",
        f"vs. {raw_row['job_failure_rate_pct']:.1f}% Raw ML",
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

    # Cold-start breakdown for the live weight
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
    st.markdown("**Cold-Start vs. Warm-History Breakdown (HPMO):**")
    st.dataframe(cold_table, width="stretch", hide_index=True)


def render_models_tab(state: dict) -> None:
    """Tab 3: ML predictor comparison, feature drivers, and block architecture."""
    st.subheader("ML Memory Prediction Models & System Architecture")

    suite: MemoryPredictorSuite = state["suite"]
    eval_df = suite.evaluate_all(state["test_df"]).rename(
        columns={
            "model": "ML Model",
            "mae_gb": "MAE (GB)",
            "rmse_gb": "RMSE (GB)",
            "r2": "R² Accuracy Score",
        }
    )
    eval_df["MAE (GB)"] = eval_df["MAE (GB)"].round(2)
    eval_df["RMSE (GB)"] = eval_df["RMSE (GB)"].round(2)
    eval_df["R² Accuracy Score"] = eval_df["R² Accuracy Score"].round(3)

    st.dataframe(eval_df[["ML Model", "R² Accuracy Score", "MAE (GB)", "RMSE (GB)"]], width="stretch", hide_index=True)

    fig1 = FIG_DIR / "01_ml_model_comparison.png"
    fig4 = FIG_DIR / "04_sample_job_allocations.png"
    if not fig1.exists() or not fig4.exists():
        run_full_experiment()

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.image(str(fig1), caption="ML Model Accuracy & Top Memory Drivers", width="stretch")
    with c2:
        st.image(str(fig4), caption="Sample Job Allocations: User vs. Raw ML vs. HPMO", width="stretch")

    st.markdown("---")
    st.markdown("### How HPMO Works (Block Architecture)")
    s1, s2, s3, s4 = st.columns(4)
    s1.info("**1. Historical Job Log**\n\nLeak-free Slurm `sacct` features (CPUs, command, user history, queue load).")
    s2.info("**2. ML Prediction**\n\nLightGBM predicts peak memory (`MaxRSS`) + Random Forest estimates uncertainty.")
    s3.success("**3. Adaptive Margin Engine**\n\nAdds data-driven safety buffer + tunable trade-off & cold-start fallback.")
    s4.info("**4. Simulated HPC Replay**\n\nEvaluates wastage, utilization, and OOM failures on identical workloads.")


def main() -> None:
    st.set_page_config(
        page_title="HPMO — Smart HPC Memory Allocator",
        page_icon="🧠",
        layout="wide",
    )

    st.title("HPMO — Smart HPC Memory Allocator")
    st.caption(
        "Machine Learning-Driven Adaptive Memory Allocation Framework for High-Performance Computing Systems  |  "
        "Acropolis Institute of Technology & Research (Dept. of IT)"
    )

    state = load_artifacts()

    tab_calc, tab_sim, tab_models = st.tabs(
        [
            "⚡ Smart RAM Calculator",
            "🔬 Policy Simulator & Trade-Off",
            "📊 ML Models & Architecture",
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
