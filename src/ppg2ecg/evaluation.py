"""Case-level cross-validation and HR/HRV scoring against the ECG reference."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .hrv import HRV_METRICS, compare_hrv
from .ibi import clean_and_smooth_ibi, clean_ibi, times_from_ibi
from .model import create_model

STAGES = ("raw_ppg", "clean_only", "adaptive_median3_only", "learned_corrected", "learned_corrected_then_clean",
          "learned_corrected_then_adaptive_median3")
BASELINE_STAGES = ("raw_ppg", "clean_only", "adaptive_median3_only")   # do not depend on the model


def stage_times(ppg_t: np.ndarray, yhat_ms: np.ndarray) -> dict[str, np.ndarray]:
    """PPG beat times for each processing stage of one segment."""
    corr_t = ppg_t - yhat_ms / 1000.0
    ibi, cibi = np.diff(ppg_t) * 1000.0, np.diff(corr_t) * 1000.0
    return {
        "raw_ppg": ppg_t,
        "clean_only": times_from_ibi(ppg_t[0], clean_ibi(ibi)),
        "adaptive_median3_only": times_from_ibi(ppg_t[0], clean_and_smooth_ibi(ibi)),
        "learned_corrected": corr_t,
        "learned_corrected_then_clean": times_from_ibi(corr_t[0], clean_ibi(cibi)),
        "learned_corrected_then_adaptive_median3": times_from_ibi(corr_t[0], clean_and_smooth_ibi(cibi)),
    }


def score_segment(g: pd.DataFrame, yhat_ms: np.ndarray) -> list[dict]:
    """HRV agreement and beat-timing residuals for every stage of one segment."""
    ecg_t = g["ecg_time_s"].to_numpy(float)
    ppg_t = g["ppg_time_s"].to_numpy(float)
    y = g["deviation_ms"].to_numpy(float)
    ecg_ibi = np.diff(ecg_t) * 1000.0
    rows = []
    for stage, t in stage_times(ppg_t, yhat_ms).items():
        ibi = np.diff(t) * 1000.0
        resid = (t - ecg_t) * 1000.0
        resid = resid - np.median(resid)  # constant pulse-arrival delay is irrelevant
        ibi_err = ibi - ecg_ibi
        row = {"case": g["case"].iloc[0], "stage": stage, "n_beats": len(g)}
        row.update(compare_hrv(ecg_t[1:], ecg_ibi, t[1:], ibi))
        row.update({
            "ibi_mae_ms": float(np.mean(np.abs(ibi_err))),
            "ibi_rmse_ms": float(np.sqrt(np.mean(ibi_err**2))),
            "beat_time_mae_ms": float(np.mean(np.abs(resid))),
            "beat_time_rmse_ms": float(np.sqrt(np.mean(resid**2))),
            "beat_time_p95_ms": float(np.percentile(np.abs(resid), 95)),
            "deviation_mae_ms": float(np.mean(np.abs(y - yhat_ms))),
            "deviation_rmse_ms": float(np.sqrt(np.mean((y - yhat_ms) ** 2))),
        })
        rows.append(row)
    return rows


def case_folds(table: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Fold id per row; subject-level GroupKFold (a patient's segments never span train and test).

    Groups by the ``subject`` column when present (VitalDB patient id), else by ``case`` (segment).
    """
    folds = np.full(len(table), -1)
    groups = table["subject" if "subject" in table.columns else "case"].to_numpy()
    for k, (_, te) in enumerate(GroupKFold(n_splits=n_splits).split(table, groups=groups)):
        folds[te] = k
    return folds


def out_of_fold(table: pd.DataFrame, factory, folds: np.ndarray) -> np.ndarray:
    """Out-of-fold predicted deviation; ``factory()`` returns a fresh unfitted model."""
    yhat = np.zeros(len(table))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        m = factory().fit(table[tr])
        yhat[te] = m.predict_table(table[te])
    return yhat


def score_predictions(table: pd.DataFrame, yhat: np.ndarray, label: str, folds: np.ndarray | None = None) -> list[dict]:
    rows = []
    for _, idx in table.groupby("case", sort=False).indices.items():
        for row in score_segment(table.iloc[idx], yhat[idx]):
            rows.append({"model": label, "fold": int(folds[idx[0]]) if folds is not None else -1, **row})
    return rows


def cross_validate(table: pd.DataFrame, models=("zero", "random_forest"), n_splits: int = 5,
                   verbose: bool = True, **model_kwargs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Case-level GroupKFold: train on 4/5 of the segments, score the held-out ones.

    ``models`` is a list of model names (see :func:`ppg2ecg.model.create_model`) or a dict
    ``{label: factory}``. Returns ``(per_case_metrics, predictions)``.
    """
    if not isinstance(models, dict):
        models = {n: (lambda n=n: create_model(n, **(model_kwargs if n == "random_forest" else {}))) for n in models}
    folds = case_folds(table, n_splits)
    metric_rows, preds = [], []
    for name, factory in models.items():
        t0 = time.time()
        yhat = out_of_fold(table, factory, folds)
        metric_rows += score_predictions(table, yhat, name, folds)
        preds.append(pd.DataFrame({"model": name, "case": table["case"], "beat_index": table["beat_index"],
                                   "fold": folds, "deviation_ms": table["deviation_ms"], "predicted_deviation_ms": yhat}))
        if verbose:
            print(f"  {name:14s} done in {time.time() - t0:6.1f} s")
    return pd.DataFrame(metric_rows), pd.concat(preds, ignore_index=True)


SERIES_METRICS = ["ibi_mae_ms", "ibi_rmse_ms", "beat_time_mae_ms", "beat_time_rmse_ms", "beat_time_p95_ms",
                  "deviation_mae_ms", "deviation_rmse_ms"]


def summarize(per_case: pd.DataFrame) -> pd.DataFrame:
    """Per model/stage: HRV metric MAE across segments (``<metric>_mae``) and mean series errors."""
    rows = []
    for (model, stage), g in per_case.groupby(["model", "stage"], sort=False):
        row = {"model": model, "stage": stage, "n_cases": g["case"].nunique()}
        for m in HRV_METRICS:
            row[f"{m}_mae"] = float(g[f"abs_err_{m}"].mean())
        for m in SERIES_METRICS:
            row[m] = float(g[m].mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    # Stages that don't depend on the model are identical for every model; keep one copy.
    shared = out["stage"].isin(BASELINE_STAGES)
    first = out[shared].drop_duplicates("stage").assign(model="-", deviation_mae_ms=np.nan, deviation_rmse_ms=np.nan)
    return pd.concat([first, out[~shared]], ignore_index=True)


def paired_comparison(per_case: pd.DataFrame, model_a: str, model_b: str,
                      stage: str = "learned_corrected_then_adaptive_median3") -> pd.DataFrame:
    """Per metric: MAE of A and B, % of segments where A's error is lower, Wilcoxon p-value."""
    from scipy.stats import wilcoxon

    a = per_case[(per_case.model == model_a) & (per_case.stage == stage)].set_index("case")
    b = per_case[(per_case.model == model_b) & (per_case.stage == stage)].set_index("case").loc[a.index]
    rows = []
    for m in [f"abs_err_{k}" for k in HRV_METRICS] + SERIES_METRICS:
        ea, eb = a[m].to_numpy(float), b[m].to_numpy(float)
        ok = np.isfinite(ea) & np.isfinite(eb)
        ea, eb = ea[ok], eb[ok]
        diff = ea - eb
        p = float(wilcoxon(ea, eb).pvalue) if np.any(diff != 0) else np.nan
        rows.append({"metric": m.removeprefix("abs_err_"), f"{model_a}": ea.mean(), f"{model_b}": eb.mean(),
                     "better": model_a if ea.mean() < eb.mean() else model_b,
                     f"{model_a}_win_rate_pct": 100.0 * np.mean(diff < 0), "wilcoxon_p": p})
    return pd.DataFrame(rows)
