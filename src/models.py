"""ML memory prediction models (Decision Tree, Random Forest, LightGBM)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor


@dataclass
class ModelEvaluation:
    """Prediction accuracy metrics for a single ML model."""

    model_name: str
    mae_gb: float
    rmse_gb: float
    r2: float


class MemoryPredictorSuite:
    """Trains Decision Tree, Random Forest, and LightGBM models to predict MaxRSS (GB)."""

    def __init__(self, feature_cols: list[str], seed: int = 42) -> None:
        self.feature_cols = feature_cols
        self.seed = seed
        self.models: dict[str, Any] = {
            "Decision Tree": DecisionTreeRegressor(
                max_depth=10,
                min_samples_leaf=12,
                random_state=seed,
            ),
            "Random Forest": RandomForestRegressor(
                n_estimators=120,
                max_depth=14,
                min_samples_leaf=6,
                n_jobs=-1,
                random_state=seed,
            ),
            "LightGBM": lgb.LGBMRegressor(
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_samples=20,
                random_state=seed,
                verbose=-1,
            ),
        }
        self.primary_model_name = "LightGBM"

    def fit(self, train_df: pd.DataFrame) -> None:
        """Fit all models on log1p(actual_max_rss_gb) to handle skewed memory distributions."""
        X_train = train_df[self.feature_cols]
        y_train_log = np.log1p(train_df["actual_max_rss_gb"].to_numpy())

        for model in self.models.values():
            model.fit(X_train, y_train_log)

    def predict(self, df: pd.DataFrame, model_name: str | None = None) -> np.ndarray:
        """Predict memory usage in GB (clamped >= 0.25 GB)."""
        name = model_name or self.primary_model_name
        X = df[self.feature_cols]
        preds_log = self.models[name].predict(X)
        return np.clip(np.expm1(preds_log), 0.25, None)

    def predict_with_uncertainty(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return LightGBM point predictions and per-job uncertainty estimate (GB).

        Uncertainty combines Random Forest cross-tree spread and model disagreement
        between LightGBM and Random Forest, reflecting confidence for each job.
        """
        X = df[self.feature_cols]
        lgb_pred = self.predict(df, "LightGBM")
        rf_model: RandomForestRegressor = self.models["Random Forest"]

        # Tree-level predictions in GB
        tree_preds = np.column_stack([np.expm1(tree.predict(X.to_numpy())) for tree in rf_model.estimators_])
        rf_std = np.std(tree_preds, axis=1)
        rf_mean = np.mean(tree_preds, axis=1)

        disagreement = np.abs(lgb_pred - rf_mean)
        uncertainty_gb = np.clip(0.7 * rf_std + 0.3 * disagreement, 0.25, None)
        return lgb_pred, uncertainty_gb

    def evaluate_all(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """Compute MAE, RMSE, and R^2 on the test set for all trained models."""
        y_true = test_df["actual_max_rss_gb"].to_numpy()
        rows: list[dict[str, float | str]] = []
        for name in self.models:
            y_pred = self.predict(test_df, name)
            mae = float(mean_absolute_error(y_true, y_pred))
            rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            r2 = float(r2_score(y_true, y_pred))
            rows.append({"model": name, "mae_gb": mae, "rmse_gb": rmse, "r2": r2})
        return pd.DataFrame(rows).sort_values("r2", ascending=False).reset_index(drop=True)

    def get_feature_importances(self, model_name: str = "LightGBM") -> pd.DataFrame:
        """Return normalized feature importances for identifying key memory drivers."""
        model = self.models[model_name]
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
        total = raw_imp.sum()
        norm_imp = raw_imp / total if total > 0 else raw_imp
        return (
            pd.DataFrame({"feature": self.feature_cols, "importance": norm_imp})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "MemoryPredictorSuite":
        return joblib.load(path)
