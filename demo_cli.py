"""Interactive / CLI demo tool simulating a user submitting an IN2P3 Slurm job to HPMO-RAG."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_pipeline import assign_cpu_group, assign_ram_group
from src.rag_model import RAGMemoryPredictor


def build_single_job_row(
    user_id: str,
    command: str,
    partition: str,
    account: str,
    req_cpus: int,
    req_timelimit_min: int,
    req_mem_gb: float,
    runtime_bundle: dict,
    req_gpus: int = 0,
    el9: int = 0,
) -> pd.DataFrame:
    """Build submission-time job profile using past historical job logs."""
    full_df: pd.DataFrame = runtime_bundle["full_df"]
    category_maps: dict[str, dict[str, int]] = runtime_bundle["category_maps"]

    user_hist = full_df[full_df["user_id"] == user_id]["actual_max_rss_gb"]
    cmd_hist = full_df[full_df["command"] == command]["actual_max_rss_gb"]
    global_median = float(full_df["actual_max_rss_gb"].median())

    cpu_grp = str(assign_cpu_group(pd.Series([float(req_cpus)])).iloc[0])
    ram_grp = str(assign_ram_group(pd.Series([float(req_mem_gb)])).iloc[0])

    row = {
        "user_id": user_id,
        "account": account,
        "partition": partition,
        "command": command,
        "cpu_group": cpu_grp,
        "ram_group": ram_grp,
        "req_cpus": float(req_cpus),
        "req_gpus": float(req_gpus),
        "el9": float(el9),
        "req_timelimit_min": float(req_timelimit_min),
        "req_mem_gb": float(req_mem_gb),
        "req_mem_per_cpu": float(req_mem_gb) / max(req_cpus, 1),
        "log_req_mem": float(np.log1p(req_mem_gb)),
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
    return pd.DataFrame([row])


def explain_decision(
    job_df: pd.DataFrame,
    rag_model: RAGMemoryPredictor,
    hpmo_policy,
    use_llm: bool = False,
) -> None:
    """Retrieve similar ChromaDB jobs, reason, and display HPMO-RAG decision."""
    explanation = rag_model.explain_single_job(job_df, use_llm=use_llm)
    pred_arr = np.array([explanation.predicted_mem_gb], dtype=float)
    unc_arr = np.array([explanation.uncertainty_gb], dtype=float)
    alloc = hpmo_policy.allocate(job_df, pred_arr, unc_arr)

    user_req = float(job_df["req_mem_gb"].iloc[0])
    raw_pred = explanation.predicted_mem_gb
    unc = explanation.uncertainty_gb
    margin = float(alloc.safety_margin_gb[0])
    final_grant = float(alloc.granted_mem_gb[0])
    is_cold = bool(alloc.is_cold_start[0])

    print("\n--- HPMO-RAG Memory Allocation Decision ---")
    print(f"User / Workload       : {job_df['user_id'].iloc[0]} / {job_df['command'].iloc[0]} ({job_df['partition'].iloc[0]})")
    print(f"User Requested (sbatch): {user_req:.2f} GB")
    print(f"Reasoning Mode        : {explanation.reasoning_mode} (OOM Risk: {explanation.risk_level})")
    print(f"RAG Raw Estimate      : {raw_pred:.2f} GB  (Retrieval spread: ±{unc:.2f} GB)")
    print(f"Cold-Start Fallback?  : {'YES (new user/workload - safe cluster buffer)' if is_cold else 'NO (using historical error profile)'}")
    print(f"Adaptive Safety Buffer: +{margin:.2f} GB")
    print(f"Final HPMO-RAG Grant  : {final_grant:.2f} GB")
    saved = user_req - final_grant
    if saved >= -0.005:
        saved_disp = max(0.0, saved)
        print(f"Memory Saved vs User  : {saved_disp:.2f} GB ({100.0 * saved_disp / max(user_req, 0.1):.1f}% less waste!)")
    else:
        print(f"Extra Safety Added    : +{-saved:.2f} GB above user's request to prevent OOM crash.")
    print(f"RAG Reasoning         : {explanation.reasoning_summary}")
    print("Top Retrieved Similar Jobs from ChromaDB:")
    print(explanation.retrieved_jobs.head(5).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="HPMO-RAG single-job submission demo (IN2P3 2024).")
    parser.add_argument("--preset", action="store_true", help="Run built-in IN2P3 sample jobs without prompting.")
    parser.add_argument("--llm", action="store_true", help="Use Gemini LLM reasoning if GEMINI_API_KEY is set.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    rag_path = base_dir / "outputs" / "models" / "rag_predictor.joblib"
    runtime_path = base_dir / "outputs" / "models" / "hpmo_runtime.joblib"

    if not rag_path.exists() or not runtime_path.exists():
        raise FileNotFoundError("RAG artifacts not found. Run `python run_all.py` first.")

    rag_model: RAGMemoryPredictor = joblib.load(rag_path)
    rag_model.chroma_dir = str(base_dir / "outputs" / "chroma_db")
    runtime_bundle = joblib.load(runtime_path)
    hpmo_policy = runtime_bundle["policy"]
    use_llm = bool(args.llm or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))

    if args.preset:
        full_df: pd.DataFrame = runtime_bundle["full_df"]
        top_user = str(full_df["user_id"].value_counts().index[0])
        top_acct = str(full_df.loc[full_df["user_id"] == top_user, "account"].iloc[0])
        samples = [
            (top_user, "htc_1cpu_1-4gb", "htc", top_acct, 1, 600, 3.0),
            ("user0250", "hpc_17-32cpus_64-256gb", "hpc", "account013", 20, 1440, 70.3),
            ("brand_new_in2p3_user", "unseen_gpu_pipeline", "gpu", "account_new", 8, 240, 96.0),
        ]
        for s in samples:
            df = build_single_job_row(*s, runtime_bundle=runtime_bundle)
            explain_decision(df, rag_model, hpmo_policy, use_llm=use_llm)
        return

    print("HPMO-RAG Interactive Job RAM Predictor (press Enter for defaults)")
    user_id = input("User ID [user0137] (type new_user for Cold-Start): ").strip() or "user0137"
    partition = input("Cluster Partition (htc / hpc / gpu) [hpc]: ").strip() or "hpc"
    req_cpus = int(input("Requested CPUs [4]: ").strip() or "4")
    req_mem = float(input("User Requested RAM (GB) [32]: ").strip() or "32")
    req_timelimit = int(input("Requested Time (min) [600]: ").strip() or "600")

    cpu_grp = str(assign_cpu_group(pd.Series([float(req_cpus)])).iloc[0])
    ram_grp = str(assign_ram_group(pd.Series([float(req_mem)])).iloc[0])
    command = f"{partition}_{cpu_grp.replace(' ', '').lower()}_{ram_grp.replace(' ', '').lower()}"

    full_df: pd.DataFrame = runtime_bundle["full_df"]
    user_rows = full_df[full_df["user_id"] == user_id]
    account = str(user_rows["account"].iloc[0]) if not user_rows.empty else "account_default"

    df = build_single_job_row(
        user_id, command, partition, account, req_cpus, req_timelimit, req_mem, runtime_bundle
    )
    explain_decision(df, rag_model, hpmo_policy, use_llm=use_llm)


if __name__ == "__main__":
    main()
