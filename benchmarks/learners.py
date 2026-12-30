"""The eight learners behind one interface: ``fit(recordings)`` and ``predict(recording) -> deviation of every pulse (ms)``."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import JOBS
from ppg2ecg.features import ALL_FEATURES, FEATURES, _columns
from ppg2ecg.networks import KINDS

SEED, MAX_BEATS = 42, 250_000
NAMES = {"ridge": "Ridge", "knn": "k-NN", "rf": "Random forest", "et": "Extra trees", "gb": "Gradient boosting",
         "hgb": "Histogram boosting", "cal": "Calibrated linear", "cnn": "Dilated CNN"}


def _estimator(name):
    fill = SimpleImputer(strategy="median")
    if name == "ridge":
        return make_pipeline(fill, StandardScaler(), RidgeCV(alphas=np.logspace(-3, 5, 40)))
    if name == "knn":
        return make_pipeline(fill, StandardScaler(), KNeighborsRegressor(n_neighbors=25, weights="distance", algorithm="brute", n_jobs=JOBS))
    trees = dict(min_samples_leaf=5, max_features=0.5, n_jobs=JOBS, random_state=SEED)
    return make_pipeline(fill, {
        "hgb": lambda: HistGradientBoostingRegressor(max_iter=260, max_leaf_nodes=21, learning_rate=0.04, l2_regularization=0.05, random_state=SEED),
        "gb": lambda: GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=SEED),
        "et": lambda: ExtraTreesRegressor(n_estimators=200, **trees),
        "rf": lambda: RandomForestRegressor(n_estimators=100, **trees)}[name]())


class FeatureLearner:
    """scikit-learn regressors on 21 interval features (random forest: 5), plus the shape of the pulse and its neighbours."""

    def __init__(self, name, shape):
        self.name, self.shape = name, shape

    def _x(self, t_s, shape):
        c = _columns(np.asarray(t_s, float))
        a = np.column_stack([c[k] for k in (FEATURES if self.name == "rf" else ALL_FEATURES)])
        if self.shape:
            a = np.c_[a, shape, np.r_[shape[:1] * np.nan, shape[:-1]], np.r_[shape[1:], shape[:1] * np.nan]]
        return a.astype(np.float32)

    def fit(self, recordings, sample_seed=0):
        X = np.concatenate([self._x(q.train.times_s[r], q.train.shape[r]) for q in recordings for r in q.runs])
        y = np.concatenate([q.deviation_ms[r] - np.median(q.deviation_ms[r]) for q in recordings for r in q.runs])
        if len(y) > MAX_BEATS and self.name != "ridge":
            i = np.random.default_rng(sample_seed).choice(len(y), MAX_BEATS, replace=False)
            X, y = X[i], y[i]
        self.model = _estimator(self.name).fit(X, y)
        return self

    def predict(self, q):
        return self.model.predict(self._x(q.train.continuous_s, q.train.shape))


class Network:
    """The CNN and the calibrated linear model, trained with the RMSSD term (weight 2) or without it (0)."""

    def __init__(self, name, shape, rmssd_weight=2.0, seed=SEED):
        self.model = KINDS[{"cnn": "cnn", "cal": "calibrated"}[name]](shape=shape, rmssd_weight=rmssd_weight, seed=seed)

    def fit(self, recordings, sample_seed=None):
        self.model.fit([q.example for q in recordings])
        return self

    def predict(self, q):
        return self.model.predict(q.train)


def make(name, shape, rmssd_weight=2.0, seed=SEED):
    return Network(name, shape, rmssd_weight, seed) if name in ("cnn", "cal") else FeatureLearner(name, shape)
