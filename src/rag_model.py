"""ChromaDB-backed RAG framework for HPC job memory prediction and reasoning."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import register_embedding_function
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


_KV_FLOAT_PATTERN = re.compile(r"([A-Za-z0-9_]+):\s*([-+]?\d*\.?\d+)")
_KV_STR_PATTERN = re.compile(r"([A-Za-z0-9_]+):\s*([^|\n]+)")

NUMERIC_DOC_KEYS = [
    "CPUs",
    "GPUs",
    "TimeLimitMin",
    "RequestedRAM_GB",
    "MemPerCPU_GB",
    "EL9",
    "QueueLoad",
    "UserHistCount",
    "UserHistAvgRAM_GB",
    "UserHistStdRAM_GB",
    "WorkloadHistCount",
    "WorkloadHistAvgRAM_GB",
    "WorkloadHistStdRAM_GB",
]

CATEGORICAL_DOC_KEYS = [
    "Partition",
    "Account",
    "User",
    "Workload",
    "CPUGroup",
    "RAMGroup",
]

# Relative weighting for numeric attributes inside the hybrid ChromaDB vector
_NUMERIC_WEIGHTS = np.array(
    [
        1.55,  # CPUs
        0.60,  # GPUs
        0.55,  # TimeLimitMin
        2.65,  # RequestedRAM_GB
        1.35,  # MemPerCPU_GB
        0.30,  # EL9
        0.20,  # QueueLoad
        0.55,  # UserHistCount
        2.05,  # UserHistAvgRAM_GB
        0.45,  # UserHistStdRAM_GB
        0.50,  # WorkloadHistCount
        1.85,  # WorkloadHistAvgRAM_GB
        0.40,  # WorkloadHistStdRAM_GB
    ],
    dtype=float,
)

DRIVER_LABELS = {
    "RequestedRAM_GB": "req_mem_gb",
    "UserHistAvgRAM_GB": "user_hist_mean_mem",
    "WorkloadHistAvgRAM_GB": "cmd_hist_mean_mem",
    "MemPerCPU_GB": "req_mem_per_cpu",
    "CPUs": "req_cpus",
    "TimeLimitMin": "req_timelimit_min",
    "UserHistCount": "user_hist_count",
    "WorkloadHistCount": "cmd_hist_count",
    "UserHistStdRAM_GB": "user_hist_std_mem",
    "WorkloadHistStdRAM_GB": "cmd_hist_std_mem",
    "QueueLoad": "queue_load",
    "GPUs": "req_gpus",
    "EL9": "el9",
}


def build_job_document(row: pd.Series | dict[str, Any]) -> str:
    """Create a structured submission-time HPC job document (zero target leakage)."""
    req_cpus = float(row.get("req_cpus", 1.0))
    req_gpus = float(row.get("req_gpus", 0.0))
    req_time = float(row.get("req_timelimit_min", 60.0))
    req_mem = float(row.get("req_mem_gb", 4.0))
    mem_per_cpu = float(row.get("req_mem_per_cpu", req_mem / max(req_cpus, 1.0)))
    el9 = int(float(row.get("el9", 0)))
    queue_load = float(row.get("queue_load", 0.0))
    u_cnt = float(row.get("user_hist_count", 0.0))
    u_avg = float(row.get("user_hist_mean_mem", req_mem * 0.5))
    u_std = float(row.get("user_hist_std_mem", 0.0))
    c_cnt = float(row.get("cmd_hist_count", 0.0))
    c_avg = float(row.get("cmd_hist_mean_mem", req_mem * 0.5))
    c_std = float(row.get("cmd_hist_std_mem", 0.0))

    return (
        f"Partition: {row.get('partition', 'htc')} | "
        f"Account: {row.get('account', 'unknown')} | "
        f"User: {row.get('user_id', 'unknown')} | "
        f"Workload: {row.get('command', 'unknown')} | "
        f"CPUGroup: {row.get('cpu_group', '1 CPU')} | "
        f"RAMGroup: {row.get('ram_group', '1-4 GB')} | "
        f"CPUs: {req_cpus:.0f} | "
        f"GPUs: {req_gpus:.0f} | "
        f"TimeLimitMin: {req_time:.1f} | "
        f"RequestedRAM_GB: {req_mem:.3f} | "
        f"MemPerCPU_GB: {mem_per_cpu:.3f} | "
        f"EL9: {el9} | "
        f"QueueLoad: {queue_load:.0f} | "
        f"UserHistCount: {u_cnt:.0f} | "
        f"UserHistAvgRAM_GB: {u_avg:.3f} | "
        f"UserHistStdRAM_GB: {u_std:.3f} | "
        f"WorkloadHistCount: {c_cnt:.0f} | "
        f"WorkloadHistAvgRAM_GB: {c_avg:.3f} | "
        f"WorkloadHistStdRAM_GB: {c_std:.3f}"
    )


def build_job_documents(df: pd.DataFrame) -> list[str]:
    """Convert a DataFrame of HPC jobs into ChromaDB document strings."""
    return [build_job_document(row) for row in df.to_dict(orient="records")]


def build_job_metadata(row: dict[str, Any]) -> dict[str, str | int | float]:
    """Extract metadata stored alongside each ChromaDB document."""
    req_mem = float(row.get("req_mem_gb", 1.0))
    actual_mem = float(row.get("actual_max_rss_gb", 0.0))
    util_pct = float(row.get("utilization_pct", (100.0 * actual_mem / max(req_mem, 1e-6))))
    return {
        "job_id": int(row.get("job_id", 0)),
        "user_id": str(row.get("user_id", "unknown")),
        "account": str(row.get("account", "unknown")),
        "partition": str(row.get("partition", "htc")),
        "command": str(row.get("command", "unknown")),
        "cpu_group": str(row.get("cpu_group", "")),
        "ram_group": str(row.get("ram_group", "")),
        "req_cpus": float(row.get("req_cpus", 1.0)),
        "req_gpus": float(row.get("req_gpus", 0.0)),
        "req_timelimit_min": float(row.get("req_timelimit_min", 60.0)),
        "req_mem_gb": req_mem,
        "actual_max_rss_gb": actual_mem,
        "utilization_pct": util_pct,
        "user_hist_mean_mem": float(row.get("user_hist_mean_mem", 0.0)),
        "cmd_hist_mean_mem": float(row.get("cmd_hist_mean_mem", 0.0)),
        "el9": int(float(row.get("el9", 0))),
    }


@register_embedding_function
class HybridHPCEmbeddingFunction(EmbeddingFunction[Documents]):
    """ChromaDB embedding function combining standardized log-scale resource vectors + token hashing."""

    def __init__(
        self,
        means: list[float] | None = None,
        stds: list[float] | None = None,
        text_dim: int = 51,
    ) -> None:
        n_num = len(NUMERIC_DOC_KEYS)
        self.means = list(means) if means is not None else [0.0] * n_num
        self.stds = list(stds) if stds is not None else [1.0] * n_num
        self.text_dim = int(text_dim)

    @staticmethod
    def name() -> str:
        return "hpmo_hybrid_hpc_embedding"

    def default_space(self) -> str:
        return "cosine"

    def get_config(self) -> dict[str, Any]:
        return {
            "means": self.means,
            "stds": self.stds,
            "text_dim": self.text_dim,
        }

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "HybridHPCEmbeddingFunction":
        return HybridHPCEmbeddingFunction(
            means=config.get("means"),
            stds=config.get("stds"),
            text_dim=int(config.get("text_dim", 51)),
        )

    @classmethod
    def fit_from_documents(cls, docs: Documents, text_dim: int = 51) -> "HybridHPCEmbeddingFunction":
        """Compute log-feature mean and std from training job documents."""
        mat = np.vstack([cls._extract_numeric(doc) for doc in docs])
        means = np.mean(mat, axis=0)
        stds = np.where(np.std(mat, axis=0) > 1e-6, np.std(mat, axis=0), 1.0)
        return cls(means=means.tolist(), stds=stds.tolist(), text_dim=text_dim)

    @staticmethod
    def _extract_numeric(doc: str) -> np.ndarray:
        parsed = {k: float(v) for k, v in _KV_FLOAT_PATTERN.findall(doc)}
        vals = np.array([max(0.0, parsed.get(k, 0.0)) for k in NUMERIC_DOC_KEYS], dtype=float)
        return np.log1p(vals)

    def _extract_text_hash(self, doc: str) -> np.ndarray:
        vec = np.zeros(self.text_dim, dtype=float)
        str_pairs = dict(_KV_STR_PATTERN.findall(doc))
        token_weights = {
            "Partition": 1.35,
            "Account": 0.90,
            "User": 1.45,
            "Workload": 1.30,
            "CPUGroup": 0.85,
            "RAMGroup": 1.05,
        }
        for key in CATEGORICAL_DOC_KEYS:
            val = str_pairs.get(key, "").strip()
            if not val:
                continue
            token = f"{key}={val}".encode("utf-8")
            digest = hashlib.blake2b(token, digest_size=8).digest()
            h_int = int.from_bytes(digest, "little")
            idx = h_int % self.text_dim
            sign = 1.0 if ((h_int >> 8) & 1) == 0 else -1.0
            vec[idx] += sign * token_weights.get(key, 1.0)
        return vec

    def __call__(self, input: Documents) -> Embeddings:
        means = np.asarray(self.means, dtype=float)
        stds = np.asarray(self.stds, dtype=float)

        num_mat = np.vstack([self._extract_numeric(doc) for doc in input])
        num_norm = ((num_mat - means) / stds) * _NUMERIC_WEIGHTS
        txt_mat = np.vstack([self._extract_text_hash(doc) for doc in input]) * 0.45

        combined = np.hstack([num_norm, txt_mat])
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        combined = combined / norms
        return combined.astype(np.float32).tolist()


class GoogleGenAIEmbeddingFunction(EmbeddingFunction[Documents]):
    """Optional Google Embedding Model (via google-genai) for ChromaDB."""

    def __init__(self, api_key: str, model_name: str = "gemini-embedding-001") -> None:
        from google import genai

        self.api_key = api_key
        self.model_name = model_name
        self._client = genai.Client(api_key=api_key)

    @staticmethod
    def name() -> str:
        return "google_genai_embedding"

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "GoogleGenAIEmbeddingFunction":
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        return GoogleGenAIEmbeddingFunction(api_key=key, model_name=config.get("model_name", "gemini-embedding-001"))

    def __call__(self, input: Documents) -> Embeddings:
        vectors: list[list[float]] = []
        batch_size = 64
        for start in range(0, len(input), batch_size):
            batch = list(input[start : start + batch_size])
            resp = self._client.models.embed_content(model=self.model_name, contents=batch)
            for emb in resp.embeddings:
                vectors.append(list(emb.values))
        return vectors


@dataclass
class RAGJobExplanation:
    """Detailed single-job RAG prediction, uncertainty, retrieved jobs, and reasoning."""

    predicted_mem_gb: float
    uncertainty_gb: float
    reasoning_mode: str
    reasoning_summary: str
    risk_level: str
    retrieved_jobs: pd.DataFrame


class RAGMemoryPredictor:
    """End-to-end ChromaDB RAG framework replacing LightGBM for HPC memory prediction."""

    COLLECTION_NAME = "hpmo_hpc_jobs"

    def __init__(
        self,
        chroma_dir: Path | str | None = None,
        top_k: int = 12,
        seed: int = 42,
        embedding_backend: str = "local",
        google_api_key: str | None = None,
    ) -> None:
        self.chroma_dir = str(chroma_dir) if chroma_dir is not None else None
        self.top_k = int(top_k)
        self.seed = int(seed)
        self.embedding_backend = embedding_backend
        self.google_api_key = google_api_key

        self.embedding_config: dict[str, Any] = {}
        self.global_median_gb: float = 2.0
        self.kb_size: int = 0
        self.train_summary_: dict[str, Any] = {}
        self.driver_importances_: pd.DataFrame = pd.DataFrame()

        self._client: Any = None
        self._collection: Any = None
        self._embed_fn: EmbeddingFunction[Documents] | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_client"] = None
        state["_collection"] = None
        state["_embed_fn"] = None
        state["google_api_key"] = None  # Never serialize secrets into joblib files
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._client = None
        self._collection = None
        self._embed_fn = None

    def _get_embed_fn(self) -> EmbeddingFunction[Documents]:
        if self._embed_fn is not None:
            return self._embed_fn
        if self.embedding_backend == "google":
            key = self.google_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if key:
                self._embed_fn = GoogleGenAIEmbeddingFunction(api_key=key)
                return self._embed_fn
        self._embed_fn = HybridHPCEmbeddingFunction.build_from_config(self.embedding_config)
        return self._embed_fn

    def _ensure_collection(self, reset: bool = False) -> Any:
        if self._collection is not None and not reset:
            return self._collection

        if self.chroma_dir:
            db_path = Path(self.chroma_dir)
            if reset and db_path.exists():
                self._client = None
                self._collection = None
                shutil.rmtree(db_path, ignore_errors=True)
            db_path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(db_path))
        else:
            if self._client is None or reset:
                self._client = chromadb.EphemeralClient()

        embed_fn = self._get_embed_fn()
        if reset:
            try:
                self._client.delete_collection(self.COLLECTION_NAME)
            except Exception:
                pass
            self._collection = self._client.create_collection(
                name=self.COLLECTION_NAME,
                embedding_function=embed_fn,
                metadata={"hnsw:space": "cosine"},
            )
        else:
            self._collection = self._client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                embedding_function=embed_fn,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def fit(self, train_df: pd.DataFrame) -> "RAGMemoryPredictor":
        """Offline Pipeline: construct job documents, embed, and index into ChromaDB."""
        docs = build_job_documents(train_df)
        records = train_df.to_dict(orient="records")
        metadatas = [build_job_metadata(r) for r in records]
        ids = [f"job_{int(r.get('job_id', idx))}_{idx}" for idx, r in enumerate(records)]

        self.global_median_gb = float(train_df["actual_max_rss_gb"].median())
        self.kb_size = len(docs)

        if self.embedding_backend == "google" and (
            self.google_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        ):
            self._embed_fn = GoogleGenAIEmbeddingFunction(
                api_key=self.google_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
            )
            self.embedding_config = self._embed_fn.get_config()
        else:
            self._embed_fn = HybridHPCEmbeddingFunction.fit_from_documents(docs)
            self.embedding_config = self._embed_fn.get_config()

        collection = self._ensure_collection(reset=True)
        batch_size = 500
        for start in range(0, len(docs), batch_size):
            end = start + batch_size
            collection.add(
                ids=ids[start:end],
                documents=docs[start:end],
                metadatas=metadatas[start:end],
            )

        self.train_summary_ = {
            "kb_jobs": self.kb_size,
            "unique_users": int(train_df["user_id"].nunique()),
            "unique_accounts": int(train_df["account"].nunique()),
            "partitions": sorted(train_df["partition"].astype(str).unique().tolist()),
            "embedding_backend": self.embedding_backend,
        }
        self.driver_importances_ = self._compute_driver_importances(train_df)
        return self

    @staticmethod
    def _compute_driver_importances(train_df: pd.DataFrame) -> pd.DataFrame:
        """Estimate driver strength linking submission attributes to peak memory (MaxRSS)."""
        y_log = np.log1p(train_df["actual_max_rss_gb"].to_numpy(dtype=float))
        y_std = float(np.std(y_log))
        rows: list[dict[str, float | str]] = []
        for idx, doc_key in enumerate(NUMERIC_DOC_KEYS):
            col = DRIVER_LABELS[doc_key]
            if col not in train_df.columns:
                continue
            x = np.log1p(np.maximum(0.0, train_df[col].to_numpy(dtype=float)))
            x_std = float(np.std(x))
            if x_std > 1e-8 and y_std > 1e-8:
                corr = abs(float(np.corrcoef(x, y_log)[0, 1]))
            else:
                corr = 0.0
            # Combine empirical correlation with retrieval embedding weight
            score = 0.70 * corr + 0.30 * float(_NUMERIC_WEIGHTS[idx] / np.max(_NUMERIC_WEIGHTS))
            rows.append({"feature": col, "importance": score})

        imp_df = pd.DataFrame(rows)
        total = float(imp_df["importance"].sum())
        if total > 0:
            imp_df["importance"] = imp_df["importance"] / total
        return imp_df.sort_values("importance", ascending=False).reset_index(drop=True)

    def retrieve_batch(self, query_df: pd.DataFrame, top_k: int | None = None) -> dict[str, list[Any]]:
        """Query ChromaDB in batches and return documents, metadatas, and distances."""
        k = min(int(top_k or self.top_k), max(1, self.kb_size))
        collection = self._ensure_collection(reset=False)
        query_docs = build_job_documents(query_df)

        all_docs: list[list[str]] = []
        all_metas: list[list[dict[str, Any]]] = []
        all_dists: list[list[float]] = []

        batch_size = 256
        for start in range(0, len(query_docs), batch_size):
            res = collection.query(
                query_texts=query_docs[start : start + batch_size],
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )
            all_docs.extend(res["documents"])
            all_metas.extend(res["metadatas"])
            all_dists.extend(res["distances"])

        return {"documents": all_docs, "metadatas": all_metas, "distances": all_dists}

    def _reason_row(
        self,
        row: dict[str, Any],
        metas: list[dict[str, Any]],
        dists: list[float],
    ) -> tuple[float, float, float, float]:
        """Compute Top-1, Uniform-Mean (k=5), HPMO-RAG weighted prediction, and uncertainty."""
        if not metas:
            fallback = max(0.25, float(row.get("req_mem_gb", self.global_median_gb)) * 0.55)
            return fallback, fallback, fallback, max(0.25, fallback * 0.35)

        actuals = np.array([max(0.1, float(m["actual_max_rss_gb"])) for m in metas], dtype=float)
        req_mems = np.array([max(0.1, float(m["req_mem_gb"])) for m in metas], dtype=float)
        sims = np.array([max(0.01, 1.0 - float(d)) for d in dists], dtype=float)

        top1_pred = float(np.clip(actuals[0], 0.25, None))
        mean_k5_pred = float(np.clip(np.mean(actuals[: min(5, len(actuals))]), 0.25, None))

        # Domain affinity boosts for exact user / workload / partition / RAM tier matches
        q_user = str(row.get("user_id", ""))
        q_cmd = str(row.get("command", ""))
        q_part = str(row.get("partition", ""))
        q_ram_grp = str(row.get("ram_group", ""))
        q_req = max(0.1, float(row.get("req_mem_gb", 1.0)))

        affinities = np.ones(len(metas), dtype=float)
        for idx, m in enumerate(metas):
            if str(m.get("user_id", "")) == q_user:
                affinities[idx] *= 1.60
            if str(m.get("command", "")) == q_cmd:
                affinities[idx] *= 1.35
            elif str(m.get("partition", "")) == q_part:
                affinities[idx] *= 1.15
            if q_ram_grp and str(m.get("ram_group", "")) == q_ram_grp:
                affinities[idx] *= 1.25

        # Exponential similarity sharpness + affinity weighting
        weights = np.power(sims, 4.0) * affinities
        w_sum = float(np.sum(weights))
        weights = weights / w_sum if w_sum > 0 else np.full(len(metas), 1.0 / len(metas))

        # Utilization-aware scale projection: blend direct neighbor MaxRSS and req-scaled MaxRSS
        scale_ratios = np.clip(q_req / req_mems, 0.35, 2.8)
        scaled_actuals = actuals * np.power(scale_ratios, 0.72)

        # Weighted log-space reasoning + gentle blend with linear weighted mean for high-RAM accuracy
        log_pred = float(np.expm1(np.sum(weights * np.log1p(scaled_actuals))))
        lin_pred = float(np.sum(weights * scaled_actuals))
        rag_pred = float(np.clip(0.55 * log_pred + 0.45 * lin_pred, 0.1, None))

        # Uncertainty combines weighted neighbor spread + IQR
        weighted_var = float(np.sum(weights * np.square(scaled_actuals - lin_pred)))
        weighted_std = float(np.sqrt(max(0.0, weighted_var)))
        iqr = float(np.percentile(scaled_actuals, 75) - np.percentile(scaled_actuals, 25)) if len(scaled_actuals) >= 4 else weighted_std
        uncertainty = float(np.clip(0.65 * weighted_std + 0.35 * (iqr / 1.35), 0.1, None))

        return top1_pred, mean_k5_pred, rag_pred, uncertainty

    def _predict_strategies(self, df: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Run one batched ChromaDB retrieval pass and compute all 3 RAG strategies + uncertainty."""
        retrieved = self.retrieve_batch(df, top_k=self.top_k)
        records = df.to_dict(orient="records")

        top1 = np.zeros(len(records), dtype=float)
        mean5 = np.zeros(len(records), dtype=float)
        rag_w = np.zeros(len(records), dtype=float)
        unc = np.zeros(len(records), dtype=float)

        for i, row in enumerate(records):
            t1, m5, rw, u = self._reason_row(row, retrieved["metadatas"][i], retrieved["distances"][i])
            top1[i] = t1
            mean5[i] = m5
            rag_w[i] = rw
            unc[i] = u

        preds = {
            "RAG Top-1 Nearest": top1,
            "RAG Mean (k=5)": mean5,
            "HPMO-RAG (Weighted Context)": rag_w,
        }
        return preds, unc

    def predict(self, df: pd.DataFrame, strategy_name: str = "HPMO-RAG (Weighted Context)") -> np.ndarray:
        """Return memory predictions in GB for the requested RAG strategy."""
        preds, _ = self._predict_strategies(df)
        return preds[strategy_name]

    def predict_with_uncertainty(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return primary HPMO-RAG point predictions and retrieval-spread uncertainty (GB)."""
        preds, unc = self._predict_strategies(df)
        return preds["HPMO-RAG (Weighted Context)"], unc

    def evaluate_all(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """Evaluate all RAG retrieval/reasoning strategies on the held-out test workload."""
        y_true = test_df["actual_max_rss_gb"].to_numpy(dtype=float)
        preds, _ = self._predict_strategies(test_df)

        rows: list[dict[str, float | str]] = []
        for name, y_pred in preds.items():
            rows.append(
                {
                    "model": name,
                    "mae_gb": float(mean_absolute_error(y_true, y_pred)),
                    "rmse_gb": float(np.sqrt(mean_squared_error(y_true, y_pred))),
                    "r2": float(r2_score(y_true, y_pred)),
                }
            )
        return pd.DataFrame(rows).sort_values("r2", ascending=False).reset_index(drop=True)

    def get_feature_importances(self, _model_name: str | None = None) -> pd.DataFrame:
        """Return normalized RAG context driver importances."""
        return self.driver_importances_.copy()

    def explain_single_job(
        self,
        job_df: pd.DataFrame,
        use_llm: bool = False,
        gemini_api_key: str | None = None,
        llm_model: str = "gemini-2.5-flash",
    ) -> RAGJobExplanation:
        """Retrieve similar ChromaDB jobs and produce structured/LLM reasoning for one job."""
        retrieved = self.retrieve_batch(job_df, top_k=self.top_k)
        row = job_df.to_dict(orient="records")[0]
        metas = retrieved["metadatas"][0]
        dists = retrieved["distances"][0]

        _, _, rag_pred, unc = self._reason_row(row, metas, dists)

        neighbor_rows = []
        for rank, (m, d) in enumerate(zip(metas, dists), start=1):
            sim_pct = round(100.0 * max(0.0, 1.0 - float(d)), 1)
            neighbor_rows.append(
                {
                    "Rank": rank,
                    "Similarity (%)": sim_pct,
                    "Job ID": int(m["job_id"]),
                    "User": str(m["user_id"]),
                    "Partition": str(m["partition"]),
                    "Workload": str(m["command"]),
                    "CPUs": int(float(m["req_cpus"])),
                    "Requested (GB)": round(float(m["req_mem_gb"]), 2),
                    "Actual MaxRSS (GB)": round(float(m["actual_max_rss_gb"]), 2),
                    "Util (%)": round(float(m["utilization_pct"]), 1),
                }
            )
        neighbors_df = pd.DataFrame(neighbor_rows)

        high_util_count = int((neighbors_df["Util (%)"] > 85.0).sum()) if not neighbors_df.empty else 0
        oom_count = int((neighbors_df["Util (%)"] > 100.0).sum()) if not neighbors_df.empty else 0
        risk_level = "High" if oom_count >= 2 else ("Medium" if high_util_count >= 3 else "Low")

        reasoning_mode = "ChromaDB Weighted Context Reasoning"
        reasoning_summary = (
            f"Retrieved {len(neighbors_df)} similar IN2P3 jobs from ChromaDB "
            f"(top similarity {neighbors_df['Similarity (%)'].iloc[0]:.1f}%). "
            f"Neighbor actual MaxRSS spans {neighbors_df['Actual MaxRSS (GB)'].min():.2f}–"
            f"{neighbors_df['Actual MaxRSS (GB)'].max():.2f} GB "
            f"(weighted estimate {rag_pred:.2f} GB ± {unc:.2f} GB). "
            f"{oom_count} of {len(neighbors_df)} retrieved jobs exceeded their user request."
        )

        api_key = gemini_api_key or self.google_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if use_llm and api_key:
            try:
                llm_out = self._reason_with_gemini(row, neighbors_df, api_key=api_key, model_name=llm_model)
                rag_pred = float(np.clip(llm_out.get("predicted_max_rss_gb", rag_pred), 0.25, 1024.0))
                unc = float(np.clip(llm_out.get("uncertainty_gb", unc), 0.25, 256.0))
                risk_level = str(llm_out.get("risk_level", risk_level)).title()
                reasoning_summary = str(llm_out.get("reasoning", reasoning_summary))
                reasoning_mode = f"ChromaDB + Gemini LLM ({llm_model})"
            except Exception as exc:  # noqa: BLE001
                reasoning_summary += f" (Gemini LLM fallback used: {exc})"

        return RAGJobExplanation(
            predicted_mem_gb=rag_pred,
            uncertainty_gb=unc,
            reasoning_mode=reasoning_mode,
            reasoning_summary=reasoning_summary,
            risk_level=risk_level,
            retrieved_jobs=neighbors_df,
        )

    @staticmethod
    def _reason_with_gemini(
        job_row: dict[str, Any],
        neighbors_df: pd.DataFrame,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
    ) -> dict[str, Any]:
        """Call Google Gemini LLM to reason over retrieved ChromaDB jobs."""
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        context_table = neighbors_df.head(8).to_string(index=False)
        prompt = (
            "You are an HPC memory allocation expert for the CC-IN2P3 Slurm cluster.\n"
            "Predict the expected peak memory (actual MaxRSS in GB) and uncertainty (std in GB) "
            "for the incoming job using ONLY the retrieved historical similar jobs below.\n\n"
            f"Incoming Job:\n"
            f"- User: {job_row.get('user_id')} | Account: {job_row.get('account')} | Partition: {job_row.get('partition')}\n"
            f"- Workload: {job_row.get('command')} | CPUs: {job_row.get('req_cpus')} | GPUs: {job_row.get('req_gpus', 0)}\n"
            f"- Time Limit: {job_row.get('req_timelimit_min')} min | User Requested RAM: {job_row.get('req_mem_gb')} GB\n"
            f"- User Historical Avg RAM: {job_row.get('user_hist_mean_mem', 0):.2f} GB (n={job_row.get('user_hist_count', 0):.0f})\n\n"
            f"Top Retrieved Similar Jobs from ChromaDB:\n{context_table}\n\n"
            "Return strict JSON with keys: predicted_max_rss_gb (float), uncertainty_gb (float), "
            "risk_level ('Low'|'Medium'|'High'), reasoning (2 concise sentences)."
        )
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return json.loads(resp.text)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        import joblib

        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "RAGMemoryPredictor":
        import joblib

        return joblib.load(path)
