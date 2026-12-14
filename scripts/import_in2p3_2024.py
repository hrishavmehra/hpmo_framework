"""Import and curate the 10,000 best stratified jobs from the IN2P3 2024 HPC dataset."""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_TAR = Path(__file__).resolve().parent.parent / "data" / "raw" / "08.tsv.tar.gz"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "in2p3_2024_10k.csv"

# Stratification targets matching the IN2P3 utilization-band breakdown (20% / 50% / 20% / 10%)
BAND_TARGETS = {
    "<50%": 2000,
    "50-80%": 5000,
    "80-100%": 2000,
    ">100%": 1000,
}


def _assign_cpu_group(cpus: pd.Series) -> pd.Series:
    bins = [0, 1, 4, 8, 16, 32, 64, 10**9]
    labels = ["1 CPU", "2-4 CPUs", "5-8 CPUs", "9-16 CPUs", "17-32 CPUs", "33-64 CPUs", "65+ CPUs"]
    return pd.cut(cpus, bins=bins, labels=labels).astype(str)


def _assign_ram_group(ram_gb: pd.Series) -> pd.Series:
    bins = [-1e-9, 1.0, 4.0, 16.0, 64.0, 256.0, 1e9]
    labels = ["0-1 GB", "1-4 GB", "4-16 GB", "16-64 GB", "64-256 GB", "256+ GB"]
    return pd.cut(ram_gb, bins=bins, labels=labels).astype(str)


def _assign_util_band(util_pct: pd.Series) -> pd.Series:
    conds = [
        util_pct < 50.0,
        (util_pct >= 50.0) & (util_pct < 80.0),
        (util_pct >= 80.0) & (util_pct <= 100.0),
        util_pct > 100.0,
    ]
    choices = ["<50%", "50-80%", "80-100%", ">100%"]
    return pd.Series(np.select(conds, choices, default="50-80%"), index=util_pct.index)


def curate_in2p3_10k(
    tar_path: Path = DEFAULT_TAR,
    output_csv: Path = DEFAULT_OUT,
    n_jobs: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    """Stream IN2P3 2024 .tsv.tar.gz and extract the 10,000 best stratified jobs."""
    if not tar_path.exists():
        raise FileNotFoundError(f"IN2P3 archive not found at {tar_path}")

    rng = np.random.default_rng(seed)
    usecols = [
        "jobid",
        "state",
        "account",
        "user",
        "partition",
        "submit",
        "start",
        "end",
        "timelimit",
        "elapsed",
        "allocmem",
        "maxrss",
        "alloccpus",
        "allocgpus",
        "started",
        "el9",
    ]

    clean_chunks: list[pd.DataFrame] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        tsv_member = next(m for m in tf.getmembers() if m.name.endswith(".tsv"))
        with tf.extractfile(tsv_member) as fh:
            for chunk in pd.read_csv(fh, sep="\t", usecols=usecols, chunksize=300_000):
                chunk = chunk.dropna(subset=["allocmem", "maxrss", "alloccpus", "submit", "start", "timelimit", "user", "account", "partition"])
                chunk = chunk[
                    (chunk["started"] == 1)
                    & (chunk["elapsed"] >= 30)
                    & (chunk["timelimit"] >= 60)
                    & (chunk["allocmem"] >= 256)
                    & (chunk["maxrss"] > 10)
                    & (chunk["alloccpus"] >= 1)
                    & (chunk["start"] >= chunk["submit"])
                    & (chunk["state"].isin(["completed", "out_of_memory", "timeout"]))
                ].copy()
                if chunk.empty:
                    continue

                util_pct = 100.0 * chunk["maxrss"] / chunk["allocmem"]
                # Keep realistic utilization range (filter extreme Slurm accounting glitches)
                chunk = chunk[(util_pct >= 1.0) & (util_pct <= 220.0)].copy()
                if chunk.empty:
                    continue

                chunk["utilization_pct"] = 100.0 * chunk["maxrss"] / chunk["allocmem"]
                chunk["req_mem_gb"] = chunk["allocmem"] / 1024.0
                chunk["actual_max_rss_gb"] = chunk["maxrss"] / 1024.0
                chunk["cpu_group"] = _assign_cpu_group(chunk["alloccpus"])
                chunk["ram_group"] = _assign_ram_group(chunk["req_mem_gb"])
                chunk["util_band"] = _assign_util_band(chunk["utilization_pct"])

                # Cap per-chunk rows per (util_band, partition, cpu_group, ram_group) so RAM stays tiny
                # while preserving rare multi-CPU / high-RAM / GPU / HPC classes across the whole month
                chunk["_rand"] = rng.random(len(chunk))
                chunk = chunk.sort_values("_rand")
                capped = chunk.groupby(["util_band", "partition", "cpu_group", "ram_group"], sort=False).head(400)
                clean_chunks.append(capped.drop(columns=["_rand"]))

    pool = pd.concat(clean_chunks, ignore_index=True)
    pool = pool.drop_duplicates(subset=["jobid"]).reset_index(drop=True)

    # Identify top active users vs occasional cold-start users
    user_counts = pool["user"].value_counts()
    active_users = set(user_counts[user_counts >= 15].index)

    # Scale band targets if n_jobs != 10000
    scale = n_jobs / 10000.0
    targets = {b: max(1, int(round(cnt * scale))) for b, cnt in BAND_TARGETS.items()}
    diff = n_jobs - sum(targets.values())
    targets["50-80%"] += diff

    sampled_parts: list[pd.DataFrame] = []
    for band, target_n in targets.items():
        sub = pool[pool["util_band"] == band].copy()
        if len(sub) <= target_n:
            sampled_parts.append(sub)
            continue

        # Balanced weights: encourage coverage across (partition, cpu_group, ram_group)
        # and slightly favor active users so calibration history is rich, while keeping cold-start tail
        strata = sub["partition"].astype(str) + "|" + sub["cpu_group"] + "|" + sub["ram_group"]
        strata_counts = strata.map(strata.value_counts())
        # Smooth inverse-frequency weight (power 0.65) gives diversity without starving common classes
        w = 1.0 / np.power(strata_counts.to_numpy(dtype=float), 0.65)
        w *= np.where(sub["user"].isin(active_users), 1.4, 0.7)
        w = w / w.sum()

        chosen_idx = rng.choice(sub.index.to_numpy(), size=target_n, replace=False, p=w)
        sampled_parts.append(sub.loc[chosen_idx])

    curated = pd.concat(sampled_parts, ignore_index=True)

    # Canonical HPMO schema
    curated["submit_time"] = pd.to_datetime(curated["submit"], unit="s")
    curated["start_time"] = pd.to_datetime(curated["start"], unit="s")
    curated["req_timelimit_min"] = np.round(curated["timelimit"] / 60.0, 2)
    curated["elapsed_min"] = np.round(curated["elapsed"] / 60.0, 2)
    curated["req_mem_gb"] = np.round(curated["req_mem_gb"], 3)
    curated["actual_max_rss_gb"] = np.round(curated["actual_max_rss_gb"], 3)
    curated["utilization_pct"] = np.round(curated["utilization_pct"], 2)

    # Meaningful workload profile identifier (`command`) combining partition + CPU tier + RAM tier
    cpu_slug = curated["cpu_group"].str.replace(" ", "", regex=False).str.lower()
    ram_slug = curated["ram_group"].str.replace(" ", "", regex=False).str.lower()
    curated["command"] = curated["partition"].astype(str) + "_" + cpu_slug + "_" + ram_slug

    curated = curated.rename(
        columns={
            "jobid": "job_id",
            "user": "user_id",
            "alloccpus": "req_cpus",
            "allocgpus": "req_gpus",
        }
    )

    cols_order = [
        "job_id",
        "user_id",
        "account",
        "partition",
        "command",
        "submit_time",
        "start_time",
        "req_cpus",
        "req_gpus",
        "req_timelimit_min",
        "elapsed_min",
        "req_mem_gb",
        "actual_max_rss_gb",
        "utilization_pct",
        "util_band",
        "cpu_group",
        "ram_group",
        "state",
        "el9",
    ]
    curated = curated[cols_order].sort_values(["submit_time", "job_id"]).reset_index(drop=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    curated.to_csv(output_csv, index=False)
    return curated


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate 10,000 best stratified jobs from IN2P3 2024.")
    parser.add_argument("--tar", type=Path, default=DEFAULT_TAR, help="Path to IN2P3 .tsv.tar.gz archive.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output CSV path.")
    parser.add_argument("--n-jobs", type=int, default=10000, help="Number of jobs to curate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    df = curate_in2p3_10k(tar_path=args.tar, output_csv=args.out, n_jobs=args.n_jobs, seed=args.seed)
    print(f"Saved {len(df)} curated IN2P3 2024 jobs to {args.out}")
    print("\nUtilization bands:\n", df["util_band"].value_counts().to_string())
    print("\nPartitions:\n", df["partition"].value_counts().to_string())
    print("\nCPU groups:\n", df["cpu_group"].value_counts().to_string())
    print("\nRAM groups:\n", df["ram_group"].value_counts().to_string())
    print(f"\nUnique users: {df['user_id'].nunique()}, Unique accounts: {df['account'].nunique()}, Unique workloads: {df['command'].nunique()}")


if __name__ == "__main__":
    main()
