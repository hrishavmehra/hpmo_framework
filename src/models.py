"""RAG-based memory prediction interface for HPMO (replaces legacy LightGBM suite)."""

from __future__ import annotations

from dataclasses import dataclass

from .rag_model import (
    GoogleGenAIEmbeddingFunction,
    HybridHPCEmbeddingFunction,
    RAGJobExplanation,
    RAGMemoryPredictor,
    build_job_document,
    build_job_documents,
    build_job_metadata,
)


@dataclass
class ModelEvaluation:
    """Prediction accuracy metrics for a single RAG configuration."""

    model_name: str
    mae_gb: float
    rmse_gb: float
    r2: float


MemoryPredictorSuite = RAGMemoryPredictor

__all__ = [
    "GoogleGenAIEmbeddingFunction",
    "HybridHPCEmbeddingFunction",
    "MemoryPredictorSuite",
    "ModelEvaluation",
    "RAGJobExplanation",
    "RAGMemoryPredictor",
    "build_job_document",
    "build_job_documents",
    "build_job_metadata",
]
