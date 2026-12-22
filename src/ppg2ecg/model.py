"""Regressors that predict the dynamic PPG-vs-ECG beat-time deviation."""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, feature_matrix

SEED = 42
DEFAULT_MODEL = "random_forest"
MODEL_NAMES = ("random_forest", "hgb", "ridge", "zero", "cnn", "calibrated")


def make_estimator(name: str = DEFAULT_MODEL, n_estimators: int = 100, n_jobs: int = -1):
    """Build a scikit-learn pipeline (median imputer + regressor).

    ``zero`` predicts no correction (uncorrected PRV baseline).
    """
    imputer = ("imputer", SimpleImputer(strategy="median"))
    if name == "random_forest":
        reg = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=5, max_features=0.5,
                                    n_jobs=n_jobs, random_state=SEED)
        return Pipeline([imputer, ("model", reg)])
    if name == "hgb":
        reg = HistGradientBoostingRegressor(max_iter=260, max_leaf_nodes=21, learning_rate=0.04,
                                            l2_regularization=0.05, random_state=SEED)
        return Pipeline([imputer, ("model", reg)])
    if name == "ridge":
        return Pipeline([imputer, ("scaler", StandardScaler()), ("model", RidgeCV(alphas=np.logspace(-3, 5, 40)))])
    if name == "zero":
        return None
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


class DeviationModel:
    """Fitted PPG IBI -> beat-time deviation regressor with save/load."""

    def __init__(self, name: str = DEFAULT_MODEL, features: list[str] | None = None, **estimator_kwargs):
        self.name = name
        self.estimator = make_estimator(name, **estimator_kwargs)
        self.feature_names = list(features or FEATURES)

    def fit(self, table: pd.DataFrame) -> "DeviationModel":
        if self.estimator is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.estimator.fit(table[self.feature_names].to_numpy(float), table["deviation_ms"].to_numpy(float))
        return self

    def predict_table(self, table: pd.DataFrame) -> np.ndarray:
        if self.estimator is None:
            return np.zeros(len(table))
        return np.asarray(self.estimator.predict(table[self.feature_names].to_numpy(float)), float)

    def predict_deviation(self, ppg_times_s: np.ndarray) -> np.ndarray:
        """Predicted deviation (ms) for each beat of one PPG segment."""
        if self.estimator is None:
            return np.zeros(len(ppg_times_s))
        return np.asarray(self.estimator.predict(feature_matrix(ppg_times_s, self.feature_names)), float)

    def save(self, path: str | Path, compress: int = 3) -> None:
        joblib.dump({"kind": "sklearn", "name": self.name, "estimator": self.estimator, "feature_names": self.feature_names,
                     "sklearn_version": sklearn.__version__}, path, compress=compress)

    @classmethod
    def load(cls, path: str | Path) -> "DeviationModel":
        blob = joblib.load(path)
        if blob.get("sklearn_version") != sklearn.__version__:
            warnings.warn(f"model saved with scikit-learn {blob.get('sklearn_version')}, "
                          f"running {sklearn.__version__}")
        obj = cls.__new__(cls)
        obj.name, obj.estimator, obj.feature_names = blob["name"], blob["estimator"], blob["feature_names"]
        return obj


def create_model(name: str = DEFAULT_MODEL, **kwargs):
    """``random_forest`` | ``hgb`` | ``ridge`` | ``zero`` (sklearn, handcrafted features), ``cnn`` (raw IBI
    sequence) or ``calibrated`` (linear in the IBI context with per-recording weights)."""
    if name == "cnn":
        from .cnn import CNNDeviationModel

        return CNNDeviationModel(**kwargs)
    if name == "calibrated":
        from .calibrated import CalibratedLinearModel

        return CalibratedLinearModel(**kwargs)
    return DeviationModel(name, **kwargs)


def load_model(path: str | Path):
    """Load a saved model: ``.joblib`` (sklearn), ``.pt`` (torch: CNN or calibrated) or ``.onnx`` (onnxruntime)."""
    suffix = Path(path).suffix
    if suffix == ".onnx":
        import onnxruntime as ort

        inputs = {i.name for i in ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).get_inputs()}
        if inputs == {"x", "z"}:
            from .calibrated import OnnxCalibratedModel

            return OnnxCalibratedModel(path)
        from .cnn import OnnxDeviationModel

        return OnnxDeviationModel(path)
    if suffix == ".pt":
        import torch

        kind = torch.load(path, map_location="cpu", weights_only=True).get("kind")
        if kind == "calibrated":
            from .calibrated import CalibratedLinearModel

            return CalibratedLinearModel.load(path)
        from .cnn import CNNDeviationModel

        return CNNDeviationModel.load(path)
    return DeviationModel.load(path)
