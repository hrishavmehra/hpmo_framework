"""Data generation, Slurm-log loading, causal feature engineering, and chronological splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


REQUIRED_RAW_COLUMNS = [
    "job_id",
    "user_id",
    "account",
    "partition",
    "command",
    "submit_time",
    "start_time",
    "req_cpus",
    "req_timelimit_min",
    "req_mem_gb",
    "actual_max_rss_gb",
]

FEATURE_COLUMNS = [
    "req_cpus",
    "req_timelimit_min",
    "req_mem_gb",
    "req_mem_per_cpu",
    "log_req_mem",
    "submit_hour",
    "day_of_week",
    "queue_load",
    "user_hist_count",
    "user_hist_mean_mem",
    "user_hist_std_mem",
    "cmd_hist_count",
    "cmd_hist_mean_mem",
    "cmd_hist_std_mem",
    "account_code",
    "partition_code",
    "command_code",
    "user_code",
]


@dataclass
class DatasetSplits:
    """Container for chronological train, calibration, and test splits."""

    full_df: pd.DataFrame
    train_df: pd.DataFrame
    cal_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_cols: list[str]
    category_maps: dict[str, dict[str, int]]


def _round_request_bucket(value_gb: float) -> float:
    """Simulate realistic user behavior of requesting coarse RAM buckets."""
    buckets = np.array([2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512], dtype=float)
    idx = np.searchsorted(buckets, value_gb, side="left")
    idx = min(idx, len(buckets) - 1)
    return float(buckets[idx])


def generate_slurm_trace(n_jobs: int = 7500, seed: int = 42, output_csv: Path | None = None) -> pd.DataFrame:
    """Generate a realistic Slurm sacct-style HPC job trace.

    Includes heterogeneous workloads, systematic user over-requesting, realistic
    unobserved memory variance (so raw ML predictions are noisy, ~R^2 0.72-0.82),
    and unseen cold-start users/job types in the final test period.
    """
    rng = np.random.default_rng(seed)

    # Command profiles: (account, base_gb, cpu_slope, noise_sigma_log, over_req_factor_range)
    warm_commands = {
        "genome_assembly": ("bioinfo", 10.0, 1.4, 0.42, (1.8, 3.8)),
        "blast_align": ("bioinfo", 5.0, 0.8, 0.25, (1.5, 3.0)),
        "pytorch_train": ("ai_lab", 12.0, 1.8, 0.22, (1.4, 2.5)),
        "llm_infer": ("ai_lab", 24.0, 1.2, 0.18, (1.3, 2.2)),
        "cfd_sim": ("physics", 14.0, 1.6, 0.30, (1.6, 3.2)),
        "molecular_dyn": ("physics", 6.0, 0.7, 0.20, (1.5, 2.8)),
        "spark_etl": ("analytics", 8.0, 1.1, 0.35, (1.7, 3.5)),
        "montecarlo_sim": ("analytics", 3.0, 0.5, 0.28, (1.6, 3.4)),
    }
    cold_start_command = ("rna_seq_novo", ("bioinfo", 18.0, 1.5, 0.36, (1.7, 3.2)))

    partitions = ["compute", "highmem", "gpu", "debug"]
    warm_users = [f"user_{i:03d}" for i in range(1, 39)]
    cold_users = [f"new_user_{i:02d}" for i in range(1, 8)]

    user_scale = {u: rng.uniform(0.75, 1.35) for u in warm_users + cold_users}
    user_caution = {u: rng.uniform(0.9, 1.4) for u in warm_users + cold_users}

    start_epoch = pd.Timestamp("2026-01-05 08:00:00")
    inter_arrivals_sec = rng.exponential(scale=240.0, size=n_jobs)
    submit_times = start_epoch + pd.to_timedelta(np.cumsum(inter_arrivals_sec), unit="s")

    cmd_names = list(warm_commands.keys())
    cmd_probs = np.array([0.16, 0.14, 0.15, 0.10, 0.13, 0.12, 0.12, 0.08])

    rows = []
    # Reserve last ~18% of timeline to occasionally introduce cold-start users/commands
    cold_start_idx = int(n_jobs * 0.82)

    for i in range(n_jobs):
        is_cold_period = i >= cold_start_idx
        if is_cold_period and rng.random() < 0.16:
            user = rng.choice(cold_users)
            if rng.random() < 0.45:
                cmd = cold_start_command[0]
                account, base_gb, cpu_slope, noise_sig, over_rng = cold_start_command[1]
            else:
                cmd = rng.choice(cmd_names, p=cmd_probs)
                account, base_gb, cpu_slope, noise_sig, over_rng = warm_commands[cmd]
        else:
            user = rng.choice(warm_users)
            cmd = rng.choice(cmd_names, p=cmd_probs)
            account, base_gb, cpu_slope, noise_sig, over_rng = warm_commands[cmd]

        if cmd in ("pytorch_train", "llm_infer"):
            partition = rng.choice(["gpu", "compute", "highmem"], p=[0.65, 0.25, 0.10])
        elif cmd in ("genome_assembly", "cfd_sim"):
            partition = rng.choice(["highmem", "compute", "debug"], p=[0.50, 0.42, 0.08])
        else:
            partition = rng.choice(partitions, p=[0.55, 0.20, 0.10, 0.15])

        req_cpus = int(rng.choice([2, 4, 8, 16, 32, 64], p=[0.12, 0.24, 0.28, 0.20, 0.11, 0.05]))
        req_timelimit_min = int(rng.choice([30, 60, 120, 240, 480, 720, 1440], p=[0.10, 0.20, 0.25, 0.20, 0.12, 0.08, 0.05]))

        # Latent dataset size factor correlated slightly with timelimit & partition
        partition_boost = 1.35 if partition == "highmem" else (0.70 if partition == "debug" else 1.0)
        time_factor = 1.0 + 0.18 * np.log1p(req_timelimit_min / 60.0)

        expected_mem = (base_gb + cpu_slope * req_cpus) * user_scale[user] * partition_boost * time_factor
        # Log-normal multiplicative noise creates realistic heavy-tailed HPC memory behavior
        actual_max_rss = expected_mem * float(np.exp(rng.normal(0.0, noise_sig)))
        actual_max_rss = float(np.clip(actual_max_rss, 0.8, 480.0))

        # Users over-request relative to their rough mental expectation (with occasional under-requests)
        pad = rng.uniform(*over_rng) * user_caution[user]
        user_guess = expected_mem * pad * rng.uniform(0.85, 1.25)
        req_mem = _round_request_bucket(max(2.0, user_guess))

        queue_wait = pd.Timedelta(seconds=int(rng.exponential(scale=180)))
        rows.append(
            {
                "job_id": 100001 + i,
                "user_id": user,
                "account": account,
                "partition": partition,
                "command": cmd,
                "submit_time": submit_times[i],
                "start_time": submit_times[i] + queue_wait,
                "req_cpus": req_cpus,
                "req_timelimit_min": req_timelimit_min,
                "req_mem_gb": round(req_mem, 2),
                "actual_max_rss_gb": round(actual_max_rss, 3),
            }
        )

    df = pd.DataFrame(rows)
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
    return df


def _add_causal_group_stats(df: pd.DataFrame, group_col: str, prefix: str) -> pd.DataFrame:
    """Compute strictly past-only count, mean, and std of actual_max_rss_gb per group."""
    df = df.copy()
    grouped = df.groupby(group_col, sort=False)["actual_max_rss_gb"]

    past_count = grouped.cumcount()
    past_sum = grouped.cumsum() - df["actual_max_rss_gb"]
    past_sq_sum = (df["actual_max_rss_gb"] ** 2).groupby(df[group_col], sort=False).cumsum() - (
        df["actual_max_rss_gb"] ** 2
    )

    global_median = float(df["actual_max_rss_gb"].iloc[: max(1, int(len(df) * 0.1))].median())

    past_mean = np.where(past_count > 0, past_sum / np.maximum(past_count, 1), global_median)
    variance = np.where(
        past_count > 1,
        np.maximum(0.0, (past_sq_sum - (past_sum ** 2) / np.maximum(past_count, 1)) / np.maximum(past_count - 1, 1)),
        0.0,
    )
    past_std = np.sqrt(variance)

    df[f"{prefix}_hist_count"] = past_count.astype(float)
    df[f"{prefix}_hist_mean_mem"] = past_mean
    df[f"{prefix}_hist_std_mem"] = past_std
    return df


def engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Clean Slurm-style job logs and construct causal submission-time features."""
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    clean = df.copy()
    clean["submit_time"] = pd.to_datetime(clean["submit_time"])
    clean["start_time"] = pd.to_datetime(clean["start_time"])
    clean = clean.dropna(subset=["req_mem_gb", "actual_max_rss_gb", "req_cpus"])
    clean = clean[(clean["req_mem_gb"] > 0) & (clean["actual_max_rss_gb"] > 0) & (clean["req_cpus"] > 0)]
    clean = clean.sort_values("submit_time").reset_index(drop=True)

    clean["req_mem_per_cpu"] = clean["req_mem_gb"] / clean["req_cpus"]
    clean["log_req_mem"] = np.log1p(clean["req_mem_gb"])
    clean["submit_hour"] = clean["submit_time"].dt.hour.astype(float)
    clean["day_of_week"] = clean["submit_time"].dt.dayofweek.astype(float)

    # Queue load: jobs submitted in the preceding 1 hour
    ts_ns = clean["submit_time"].astype("int64").to_numpy()
    one_hour_ns = int(3600 * 1e9)
    left_idx = np.searchsorted(ts_ns, ts_ns - one_hour_ns, side="left")
    clean["queue_load"] = (np.arange(len(clean)) - left_idx).astype(float)

    clean = _add_causal_group_stats(clean, "user_id", "user")
    clean = _add_causal_group_stats(clean, "command", "cmd")

    # Encode categorical columns using training slice categories (unknowns map to -1)
    train_end = int(len(clean) * 0.60)
    category_maps: dict[str, dict[str, int]] = {}
    for col, code_col in [
        ("account", "account_code"),
        ("partition", "partition_code"),
        ("command", "command_code"),
        ("user_id", "user_code"),
    ]:
        known = sorted(clean[col].iloc[:train_end].astype(str).unique())
        mapping = {val: idx for idx, val in enumerate(known)}
        category_maps[col] = mapping
        clean[code_col] = clean[col].astype(str).map(mapping).fillna(-1).astype(int)

    return clean, category_maps


def load_and_split_dataset(
    csv_path: Path | None = None,
    n_synthetic_jobs: int = 7500,
    seed: int = 42,
) -> DatasetSplits:
    """Load CSV (or generate synthetic trace), engineer features, and split chronologically."""
    if csv_path is not None and csv_path.exists():
        raw_df = pd.read_csv(csv_path)
    else:
        raw_df = generate_slurm_trace(n_jobs=n_synthetic_jobs, seed=seed, output_csv=csv_path)

    full_df, category_maps = engineer_features(raw_df)
    n = len(full_df)
    train_end = int(n * 0.60)
    cal_end = int(n * 0.80)

    train_df = full_df.iloc[:train_end].copy().reset_index(drop=True)
    cal_df = full_df.iloc[train_end:cal_end].copy().reset_index(drop=True)
    test_df = full_df.iloc[cal_end:].copy().reset_index(drop=True)

    return DatasetSplits(
        full_df=full_df,
        train_df=train_df,
        cal_df=cal_df,
        test_df=test_df,
        feature_cols=FEATURE_COLUMNS,
        category_maps=category_maps,
    )
