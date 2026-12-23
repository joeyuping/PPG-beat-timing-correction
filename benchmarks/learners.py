#!/usr/bin/env python3
"""Learners, training objective and ablations on the strict cohort (Table II, Fig. 1), and desktop cost (Table IV).

412 windows, one per patient; every model uses the same five patient-level folds. Out-of-fold predictions are cached
in results/models/oof. Models of the paper:
    feature learners (squared error)   ridge, kNN, histogram gradient boosting (BSN 2026), gradient boosting, extra trees,
                                       random forest on 21 features; random forest on 5 features
    cnn_w<l>, calibrated_w<l>          dilated CNN and calibrated linear model, Huber + l x RMSSD error (l = 2 default)
    ablation                           global_linear (one weight vector, RMSSD term); interaction_ridge (weights linear in
                                       the window statistics, squared error)

    python benchmarks/learners.py run          -> results/strict_by_window.csv, results/strict_summary.csv
    python benchmarks/learners.py features     random-forest ablation over 11 feature sets -> results/feature_sets.csv
    python benchmarks/learners.py cost         size and single-thread time -> results/desktop_cost.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import MODELS, RESULTS, SEED, make, show, strict_table
from ppg2ecg.calibrated import DEV_SCALE, CalibratedLinearModel, beat_inputs, descriptors
from ppg2ecg.evaluation import case_folds, out_of_fold, score_predictions
from ppg2ecg.features import ALL_FEATURES, CENTERED_COLS, IBI_COLS, TIME_COLS
from ppg2ecg.model import DeviationModel

WEIGHTS = (0, 0.5, 1, 2, 4)
INDICES = ["mean_hr_bpm", "sdnn_ms", "rmssd_ms", "pnn50_pct", "lf_power_ms2", "hf_power_ms2", "lf_hf_ratio"]
_c = lambda names: [f"raw_{n}_ms_centered" for n in names]  # noqa: E731
_r = lambda names: [f"raw_{n}_ms" for n in names]  # noqa: E731
CORE = ["prev", "next", "prev2", "next2"]
FEATURE_SETS = {
    "all 21": ALL_FEATURES,
    "no position (18)": IBI_COLS + CENTERED_COLS,
    "raw + position (12)": IBI_COLS + TIME_COLS,
    "centred + position (12)": CENTERED_COLS + TIME_COLS,
    "4 neighbours raw + centred + position (11)": _r(CORE) + _c(CORE) + TIME_COLS,
    "7 most important + position (10)": ["raw_next_ms_centered", "raw_next2_ms_centered", "raw_asym_next_minus_prev_ms",
                                         "raw_next_ms", "raw_prev_ms", "raw_diff_prev_ms_centered",
                                         "raw_prev_ms_centered"] + TIME_COLS,
    "4 centred neighbours + previous + position (8)": _c(CORE) + ["raw_prev_ms"] + TIME_COLS,
    "4 centred neighbours + position (7)": _c(CORE) + TIME_COLS,
    "2 centred neighbours + position (5)": _c(["prev", "next"]) + TIME_COLS,
    "4 centred neighbours + fraction (5)": _c(CORE) + ["time_frac"],
    "4 centred neighbours (4)": _c(CORE),
}


def sk(estimator, scaled=False):
    def factory():
        m = DeviationModel("ridge", features=ALL_FEATURES)
        m.estimator = Pipeline([("imputer", SimpleImputer(strategy="median"))]
                               + ([("scaler", StandardScaler())] if scaled else []) + [("model", estimator)])
        return m
    return factory


def forest(features, n):
    return DeviationModel("random_forest", features=features, n_estimators=n)


class GlobalLinear(CalibratedLinearModel):
    """The calibrated model without the hypernetwork: one weight vector for all windows (5 parameters)."""

    def fit(self, table):
        import torch
        import ppg2ecg.calibrated as c

        build = c.build_network

        def without_hyper(hidden):
            net = build(hidden)
            for p in net.hyper.parameters():
                p.requires_grad_(False)                      # the last layer starts at zero: w = w0
            return net

        c.build_network = without_hyper
        try:
            return super().fit(table)
        finally:
            c.build_network = build
            torch.set_num_threads(self.threads or 8)


class InteractionRidge:
    """Weights linear in the standardized window statistics, squared error, closed form (35 coefficients)."""

    def _design(self, t):
        z = np.r_[1.0, (descriptors(t) - self.mu) / self.sd]
        x = np.c_[beat_inputs(t), np.ones(len(t))]
        return np.einsum("bi,j->bij", x, z).reshape(len(t), -1)

    def fit(self, table):
        g = [(d.ppg_time_s.to_numpy(float), d.deviation_ms.to_numpy(float)) for _, d in table.groupby("case", sort=False)]
        Z = np.array([descriptors(t) for t, _ in g])
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        self.m = RidgeCV(alphas=np.logspace(-3, 4, 15), fit_intercept=False).fit(
            np.vstack([self._design(t) for t, _ in g]), np.concatenate([y for _, y in g]) / DEV_SCALE)
        return self

    def predict_table(self, table):
        out, t = np.zeros(len(table)), table.ppg_time_s.to_numpy(float)
        for idx in table.groupby("case", sort=False).indices.values():
            out[idx] = self.m.predict(self._design(t[idx])) * DEV_SCALE
        return out


SPECS = {
    "zero": lambda: DeviationModel("zero"),
    "ridge": lambda: DeviationModel("ridge", features=ALL_FEATURES),
    "knn": sk(KNeighborsRegressor(n_neighbors=25, weights="distance", n_jobs=-1), scaled=True),
    "hgb": lambda: make("hgb21"),
    "gradient_boosting": sk(GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                                      random_state=SEED)),
    "extra_trees": sk(ExtraTreesRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5, n_jobs=-1,
                                          random_state=SEED)),
    "random_forest_21": lambda: forest(ALL_FEATURES, 200),
    "random_forest_5": lambda: make("random_forest"),
    "global_linear": lambda: GlobalLinear(seed=SEED, threads=8),
    "interaction_ridge": InteractionRidge,
    **{f"{k}_w{w:g}": (lambda k=k, w=w: make(k, rmssd_weight=w)) for k in ("calibrated", "cnn") for w in WEIGHTS},
}


def oof(name, factory, table, folds):
    f = MODELS / "oof" / ("".join(c if c.isalnum() or c in "._" else "_" for c in name) + ".npy")
    if f.exists():
        return np.load(f)
    t0 = time.time()
    y = out_of_fold(table, factory, folds)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, y)
    print(f"  {name}: {time.time() - t0:.0f} s", flush=True)
    return y


def score_all(specs, table, folds) -> pd.DataFrame:
    """One row per window, model and post-processing (none: uncorrected only; clean; median3)."""
    d = pd.DataFrame([r for n, f in specs.items() for r in score_predictions(table, oof(n, f, table, folds), n, folds)])
    stage = {"learned_corrected_then_clean": "clean", "learned_corrected_then_adaptive_median3": "median3"}
    base = d[(d.model == "zero") & d.stage.isin(["raw_ppg", "clean_only", "adaptive_median3_only"])]
    base = base.assign(model="uncorrected", post=base.stage.map({"raw_ppg": "none", "clean_only": "clean",
                                                                 "adaptive_median3_only": "median3"}))
    d = d[(d.model != "zero") & d.stage.isin(stage)]
    d = pd.concat([base, d.assign(post=d.stage.map(stage))], ignore_index=True)
    keep = ["model", "post", "case", "fold", "n_beats", "beat_time_rmse_ms"] + [f"ecg_{i}" for i in INDICES] \
        + [f"err_{i}" for i in INDICES]
    return d[keep].rename(columns={"case": "window"})


def run():
    table = strict_table()
    d = score_all(SPECS, table, case_folds(table, 5))
    d.to_csv(RESULTS / "strict_by_window.csv", index=False, float_format="%.5g")
    ref = d[(d.model == "calibrated_w2") & (d.post == "clean")].set_index("window").err_rmssd_ms.abs()
    rows = []
    for (m, post), g in d.groupby(["model", "post"], sort=False):
        g = g.set_index("window").loc[ref.index]
        e = g.err_rmssd_ms.abs()
        rows.append({"model": m, "post": post, "n": len(g), "beat_time_rmse_ms": g.beat_time_rmse_ms.mean(),
                     **{f"mae_{i}": g[f"err_{i}"].abs().mean() for i in INDICES},
                     **{f"bias_{i}": g[f"err_{i}"].mean() for i in INDICES},
                     "p_vs_calibrated": wilcoxon(e, ref).pvalue if (e != ref).any() else np.nan})
    s = pd.DataFrame(rows)
    s.to_csv(RESULTS / "strict_summary.csv", index=False, float_format="%.6g")
    show(s.sort_values(["post", "mae_rmssd_ms"]).set_index(["model", "post"])[
        ["mae_mean_hr_bpm", "mae_sdnn_ms", "mae_rmssd_ms", "bias_rmssd_ms", "mae_hf_power_ms2", "mae_lf_hf_ratio",
         "beat_time_rmse_ms", "p_vs_calibrated"]], 3)


def features():
    table = strict_table()
    folds = case_folds(table, 5)
    d = score_all({f"rf | {k}": (lambda f=f: forest(f, 100)) for k, f in FEATURE_SETS.items()}, table, folds)
    s = d.assign(abs=d.err_rmssd_ms.abs()).groupby(["model", "post"], sort=False).agg(
        rmssd_mae=("abs", "mean"), rmssd_bias=("err_rmssd_ms", "mean"), beat_time_rmse_ms=("beat_time_rmse_ms", "mean"))
    s.to_csv(RESULTS / "feature_sets.csv", float_format="%.5g")
    show(s, 3)


def cost():
    import torch
    from ppg2ecg.model import load_model

    table = strict_table()
    windows = [g.ppg_time_s.to_numpy(float) for _, g in list(table.groupby("case", sort=False))[:100]]
    torch.set_num_threads(1)
    rows = []

    def add(name, n, path, m):
        m.predict_deviation(windows[0])
        ms = []
        for w in windows:
            t0 = time.perf_counter()
            for _ in range(3):
                m.predict_deviation(w)
            ms.append((time.perf_counter() - t0) / 3 * 1000)
        rows.append({"model": name, "parameters_or_nodes": n, "size_kb": os.path.getsize(path) / 1e3,
                     "median_ms_per_window": np.median(ms), "p95_ms": np.percentile(ms, 95)})

    d = MODELS / "cost"
    d.mkdir(parents=True, exist_ok=True)
    for k in ("calibrated", "cnn"):
        m = make(k).fit(table)
        m.export_onnx(d / f"{k}.onnx")
        torch.set_num_threads(1)
        add(k, sum(p.numel() for p in m.net.parameters()), d / f"{k}.onnx", load_model(d / f"{k}.onnx"))
    m = make("random_forest").fit(table)
    m.estimator.set_params(model__n_jobs=1)
    m.save(d / "rf.joblib")
    add("random_forest_5", sum(t.tree_.node_count for t in m.estimator.named_steps["model"].estimators_), d / "rf.joblib", m)
    s = pd.DataFrame(rows)
    s.to_csv(RESULTS / "desktop_cost.csv", index=False, float_format="%.4g")
    show(s.set_index("model"), 2)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    {"run": run, "features": features, "cost": cost}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
