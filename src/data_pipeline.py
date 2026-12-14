"""IN2P3 2024 HPC workload loading, preprocessing, causal feature engineering, and chronological splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "in2p3_2024_10k.csv"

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
    "req_gpus",
    "req_timelimit_min",
    "req_mem_gb",
    "req_mem_per_cpu",
    "log_req_mem",
    "el9",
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
    """Container for chronological train (RAG KB), calibration, and test splits."""

    full_df: pd.DataFrame
    train_df: pd.DataFrame
    cal_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_cols: list[str]
    category_maps: dict[str, dict[str, int]]


def assign_cpu_group(cpus: pd.Series) -> pd.Series:
    """Bucket CPU counts into standard IN2P3 CPU tiers."""
    bins = [0, 1, 4, 8, 16, 32, 64, 10**9]
    labels = ["1 CPU", "2-4 CPUs", "5-8 CPUs", "9-16 CPUs", "17-32 CPUs", "33-64 CPUs", "65+ CPUs"]
    return pd.cut(cpus.astype(float), bins=bins, labels=labels).astype(str)


def assign_ram_group(ram_gb: pd.Series) -> pd.Series:
    """Bucket requested RAM (GB) into standard IN2P3 RAM tiers."""
    bins = [-1e-9, 1.0, 4.0, 16.0, 64.0, 256.0, 1e9]
    labels = ["0-1 GB", "1-4 GB", "4-16 GB", "16-64 GB", "64-256 GB", "256+ GB"]
    return pd.cut(ram_gb.astype(float), bins=bins, labels=labels).astype(str)


def normalize_raw_workload(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Accept either curated HPMO schema or raw IN2P3 2024 trace columns."""
    df = raw_df.copy()

    # Support raw IN2P3 column names if uploaded directly
    if "jobid" in df.columns and "job_id" not in df.columns:
        df = df.rename(
            columns={
                "jobid": "job_id",
                "user": "user_id",
                "alloccpus": "req_cpus",
                "allocgpus": "req_gpus",
            }
        )
    if "allocmem" in df.columns and "req_mem_gb" not in df.columns:
        df["req_mem_gb"] = df["allocmem"].astype(float) / 1024.0
    if "maxrss" in df.columns and "actual_max_rss_gb" not in df.columns:
        df["actual_max_rss_gb"] = df["maxrss"].astype(float) / 1024.0
    if "timelimit" in df.columns and "req_timelimit_min" not in df.columns:
        df["req_timelimit_min"] = df["timelimit"].astype(float) / 60.0
    if "submit" in df.columns and "submit_time" not in df.columns:
        df["submit_time"] = pd.to_datetime(df["submit"], unit="s")
    if "start" in df.columns and "start_time" not in df.columns:
        df["start_time"] = pd.to_datetime(df["start"], unit="s")

    if "req_cpus" in df.columns and "cpu_group" not in df.columns:
        df["cpu_group"] = assign_cpu_group(df["req_cpus"])
    if "req_mem_gb" in df.columns and "ram_group" not in df.columns:
        df["ram_group"] = assign_ram_group(df["req_mem_gb"])
    if "command" not in df.columns and {"partition", "cpu_group", "ram_group"}.issubset(df.columns):
        cpu_slug = df["cpu_group"].astype(str).str.replace(" ", "", regex=False).str.lower()
        ram_slug = df["ram_group"].astype(str).str.replace(" ", "", regex=False).str.lower()
        df["command"] = df["partition"].astype(str) + "_" + cpu_slug + "_" + ram_slug
    if "req_gpus" not in df.columns:
        df["req_gpus"] = 0
    if "el9" not in df.columns:
        df["el9"] = 0
    if "state" not in df.columns:
        df["state"] = "completed"

    return df


def _round_request_bucket(value_gb: float) -> float:
    """Round fallback memory request into realistic Slurm allocation buckets."""
    buckets = np.array([1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512], dtype=float)
    idx = np.searchsorted(buckets, value_gb, side="left")
    idx = min(idx, len(buckets) - 1)
    return float(buckets[idx])


def generate_fallback_trace(n_jobs: int = 2000, seed: int = 42, output_csv: Path | None = None) -> pd.DataFrame:
    """Generate a compact IN2P3-style fallback trace only if no CSV file is available."""
    rng = np.random.default_rng(seed)

    warm_profiles = {
        "htc_1cpu_1-4gb": ("account035", "htc", 1, 1.8, 0.25, (1.4, 2.8)),
        "htc_2-4cpus_4-16gb": ("account012", "htc", 4, 6.5, 0.30, (1.5, 3.0)),
        "htc_highmem_5-8cpus_16-64gb": ("account021", "htc_highmem", 8, 28.0, 0.32, (1.6, 3.2)),
        "hpc_9-16cpus_16-64gb": ("account044", "hpc", 16, 34.0, 0.28, (1.4, 2.6)),
        "gpu_2-4cpus_16-64gb": ("account018", "gpu", 4, 22.0, 0.22, (1.3, 2.3)),
    }
    cold_profile = ("hpc_33-64cpus_64-256gb", ("account070", "hpc", 32, 95.0, 0.35, (1.5, 2.9)))

    warm_users = [f"user{i:04d}" for i in range(1, 35)]
    cold_users = [f"newuser{i:03d}" for i in range(1, 7)]
    user_scale = {u: rng.uniform(0.75, 1.35) for u in warm_users + cold_users}

    start_epoch = pd.Timestamp("2024-08-01 00:00:00")
    inter_arrivals_sec = rng.exponential(scale=180.0, size=n_jobs)
    submit_times = start_epoch + pd.to_timedelta(np.cumsum(inter_arrivals_sec), unit="s")

    prof_names = list(warm_profiles.keys())
    prof_probs = np.array([0.38, 0.25, 0.14, 0.13, 0.10])

    rows = []
    cold_start_idx = int(n_jobs * 0.82)
    for i in range(n_jobs):
        if i >= cold_start_idx and rng.random() < 0.15:
            user = str(rng.choice(cold_users))
            if rng.random() < 0.45:
                cmd, (acct, part, cpus, base_gb, sig, over_rng) = cold_profile
            else:
                cmd = str(rng.choice(prof_names, p=prof_probs))
                acct, part, cpus, base_gb, sig, over_rng = warm_profiles[cmd]
        else:
            user = str(rng.choice(warm_users))
            cmd = str(rng.choice(prof_names, p=prof_probs))
            acct, part, cpus, base_gb, sig, over_rng = warm_profiles[cmd]

        req_timelimit_min = int(rng.choice([60, 120, 360, 600, 1440]))
        actual_gb = float(np.clip(base_gb * user_scale[user] * np.exp(rng.normal(0.0, sig)), 0.4, 480.0))
        pad = rng.uniform(*over_rng)
        req_gb = _round_request_bucket(max(1.0, base_gb * user_scale[user] * pad * rng.uniform(0.85, 1.25)))
        queue_wait = pd.Timedelta(seconds=int(rng.exponential(scale=60)))

        rows.append(
            {
                "job_id": 25800001 + i,
                "user_id": user,
                "account": acct,
                "partition": part,
                "command": cmd,
                "submit_time": submit_times[i],
                "start_time": submit_times[i] + queue_wait,
                "req_cpus": cpus,
                "req_gpus": 1 if part == "gpu" else 0,
                "req_timelimit_min": req_timelimit_min,
                "req_mem_gb": round(req_gb, 3),
                "actual_max_rss_gb": round(actual_gb, 3),
                "el9": int(rng.random() < 0.35),
                "state": "out_of_memory" if actual_gb > req_gb else "completed",
            }
        )

    df = normalize_raw_workload(pd.DataFrame(rows))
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
    """Clean workload logs and construct causal submission-time features + RAG metadata."""
    clean = normalize_raw_workload(df)
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in clean.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    clean["submit_time"] = pd.to_datetime(clean["submit_time"])
    clean["start_time"] = pd.to_datetime(clean["start_time"])
    clean = clean.dropna(subset=["req_mem_gb", "actual_max_rss_gb", "req_cpus"])
    clean = clean[(clean["req_mem_gb"] > 0) & (clean["actual_max_rss_gb"] > 0) & (clean["req_cpus"] > 0)]
    clean = clean.sort_values(["submit_time", "job_id"]).reset_index(drop=True)

    clean["req_cpus"] = clean["req_cpus"].astype(float)
    clean["req_gpus"] = clean["req_gpus"].astype(float)
    clean["el9"] = clean["el9"].astype(float)
    clean["req_timelimit_min"] = clean["req_timelimit_min"].astype(float)
    clean["req_mem_gb"] = clean["req_mem_gb"].astype(float)
    clean["actual_max_rss_gb"] = clean["actual_max_rss_gb"].astype(float)
    clean["req_mem_per_cpu"] = clean["req_mem_gb"] / clean["req_cpus"]
    clean["log_req_mem"] = np.log1p(clean["req_mem_gb"])
    clean["submit_hour"] = clean["submit_time"].dt.hour.astype(float)
    clean["day_of_week"] = clean["submit_time"].dt.dayofweek.astype(float)
    clean["cpu_group"] = assign_cpu_group(clean["req_cpus"])
    clean["ram_group"] = assign_ram_group(clean["req_mem_gb"])
    clean["utilization_pct"] = np.round(100.0 * clean["actual_max_rss_gb"] / clean["req_mem_gb"], 2)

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
    n_fallback_jobs: int = 2000,
    seed: int = 42,
    use_default_in2p3: bool = True,
) -> DatasetSplits:
    """Load IN2P3 2024 CSV (or custom CSV), engineer features, and split chronologically."""
    target = csv_path
    if target is None and use_default_in2p3 and DEFAULT_DATASET_PATH.exists():
        target = DEFAULT_DATASET_PATH

    if target is not None and target.exists():
        raw_df = pd.read_csv(target)
    else:
        raw_df = generate_fallback_trace(n_jobs=n_fallback_jobs, seed=seed, output_csv=target)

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
