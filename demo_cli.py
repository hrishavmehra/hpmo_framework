"""Interactive / CLI demo tool simulating a user submitting a Slurm job to HPMO."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def build_single_job_row(
    user_id: str,
    command: str,
    partition: str,
    account: str,
    req_cpus: int,
    req_timelimit_min: int,
    req_mem_gb: float,
    runtime_bundle: dict,
) -> pd.DataFrame:
    """Build submission-time feature vector using past historical job logs."""
    full_df: pd.DataFrame = runtime_bundle["full_df"]
    category_maps: dict[str, dict[str, int]] = runtime_bundle["category_maps"]

    user_hist = full_df[full_df["user_id"] == user_id]["actual_max_rss_gb"]
    cmd_hist = full_df[full_df["command"] == command]["actual_max_rss_gb"]
    global_median = float(full_df["actual_max_rss_gb"].median())

    row = {
        "user_id": user_id,
        "account": account,
        "partition": partition,
        "command": command,
        "req_cpus": float(req_cpus),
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
    suite,
    hpmo_policy,
) -> None:
    """Predict memory and display a clear comparison for the submitted job."""
    pred_gb, unc_gb = suite.predict_with_uncertainty(job_df)
    alloc = hpmo_policy.allocate(job_df, pred_gb, unc_gb)

    user_req = float(job_df["req_mem_gb"].iloc[0])
    raw_pred = float(pred_gb[0])
    unc = float(unc_gb[0])
    margin = float(alloc.safety_margin_gb[0])
    final_grant = float(alloc.granted_mem_gb[0])
    is_cold = bool(alloc.is_cold_start[0])

    print("\n--- HPMO Memory Allocation Decision ---")
    print(f"User / Job Type       : {job_df['user_id'].iloc[0]} / {job_df['command'].iloc[0]} ({job_df['partition'].iloc[0]})")
    print(f"User Requested (sbatch): {user_req:.2f} GB")
    print(f"Raw LightGBM Guess    : {raw_pred:.2f} GB  (Model uncertainty: ±{unc:.2f} GB)")
    print(f"Cold-Start Fallback?  : {'YES (new user/job type - safe cluster buffer)' if is_cold else 'NO (using historical error profile)'}")
    print(f"Adaptive Safety Buffer: +{margin:.2f} GB")
    print(f"Final HPMO Grant      : {final_grant:.2f} GB")
    saved = user_req - final_grant
    if saved > 0:
        print(f"Memory Saved vs User  : {saved:.2f} GB ({100.0 * saved / user_req:.1f}% less waste!)")
    else:
        print(f"Extra Safety Added    : +{-saved:.2f} GB above user's request to prevent OOM crash.")


def main() -> None:
    parser = argparse.ArgumentParser(description="HPMO single-job submission demo.")
    parser.add_argument("--preset", action="store_true", help="Run built-in sample jobs without prompting.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    suite_path = base_dir / "outputs" / "models" / "predictor_suite.joblib"
    runtime_path = base_dir / "outputs" / "models" / "hpmo_runtime.joblib"

    if not suite_path.exists() or not runtime_path.exists():
        raise FileNotFoundError("Models not found. Run `python run_all.py` first.")

    suite = joblib.load(suite_path)
    runtime_bundle = joblib.load(runtime_path)
    hpmo_policy = runtime_bundle["policy"]

    if args.preset:
        samples = [
            ("user_005", "genome_assembly", "highmem", "bioinfo", 16, 240, 128.0),
            ("user_012", "pytorch_train", "gpu", "ai_lab", 8, 120, 64.0),
            ("brand_new_student", "rna_seq_novo", "compute", "bioinfo", 8, 180, 96.0),
        ]
        for s in samples:
            df = build_single_job_row(*s, runtime_bundle=runtime_bundle)
            explain_decision(df, suite, hpmo_policy)
        return

    print("HPMO Interactive Job Submission Simulator (press Enter for defaults)")
    user_id = input("User ID [user_005]: ").strip() or "user_005"
    command = input("Command [genome_assembly]: ").strip() or "genome_assembly"
    partition = input("Partition [highmem]: ").strip() or "highmem"
    account = input("Account [bioinfo]: ").strip() or "bioinfo"
    req_cpus = int(input("Requested CPUs [16]: ").strip() or "16")
    req_timelimit = int(input("Requested Time (min) [240]: ").strip() or "240")
    req_mem = float(input("User Requested RAM (GB) [128]: ").strip() or "128")

    df = build_single_job_row(
        user_id, command, partition, account, req_cpus, req_timelimit, req_mem, runtime_bundle
    )
    explain_decision(df, suite, hpmo_policy)


if __name__ == "__main__":
    main()
