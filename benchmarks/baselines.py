#!/usr/bin/env python3
"""Established PPG-only alternatives on the strict cohort, same segments and subject-level folds.

    kubios       beat-artifact correction of Lipponen & Tarvainen (NeuroKit2 signal_fixpeaks, method="Kubios")
                 applied to the PPG peak train, i.e. standard PRV cleaning before HRV analysis
    kubios+med3  the same followed by the adaptive median-3 used in this work
    direct_rf / direct_hgb
                 endpoint regression in the spirit of Xu et al.: predict the ECG-derived RMSSD (and SDNN, pNN50)
                 of a 300 s window directly from 13 window-level PRV descriptors. No beat sequence is produced.

    python benchmarks/baselines.py            -> results/baselines_by_window.csv
"""
from __future__ import annotations

import neurokit2 as nk
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from common import RESULTS, strict_table
from ppg2ecg.evaluation import case_folds
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.ibi import adaptive_med3, clean_and_smooth_ibi

TARGETS = ["rmssd_ms", "sdnn_ms", "pnn50_pct", "mean_hr_bpm"]


def window_descriptors(ibi: np.ndarray) -> dict:
    d = np.diff(ibi)
    q = lambda v, a, b: float(np.percentile(v, b) - np.percentile(v, a))  # noqa: E731
    ac = lambda v: float(np.corrcoef(v[:-1], v[1:])[0, 1]) if np.std(v) > 0 else 0.0  # noqa: E731
    return {"mean_ibi": ibi.mean(), "sdnn": ibi.std(ddof=1), "rmssd": np.sqrt(np.mean(d**2)), "sdsd": d.std(ddof=1),
            "pnn20": np.mean(np.abs(d) > 20) * 100, "pnn50": np.mean(np.abs(d) > 50) * 100, "iqr_ibi": q(ibi, 25, 75),
            "iqr_dibi": q(d, 25, 75), "mad_dibi": float(np.median(np.abs(d - np.median(d)))), "ac1_ibi": ac(ibi - ibi.mean()),
            "ac1_dibi": ac(d), "rmssd_over_sdnn": np.sqrt(np.mean(d**2)) / max(ibi.std(ddof=1), 1e-6),
            "med3_rmssd": np.sqrt(np.mean(np.diff(adaptive_med3(ibi)) ** 2))}


def main():
    table = strict_table()
    folds = case_folds(table, 5)
    rows, feats = [], []
    for case, idx in table.groupby("case", sort=False).indices.items():
        g = table.iloc[idx]
        fs = 500.0
        ecg_t, ppg_t = g.ecg_time_s.to_numpy(), g.ppg_time_s.to_numpy()
        ref = hrv_metrics(ecg_t[1:], np.diff(ecg_t) * 1000, frequency=True)
        raw_ibi = np.diff(ppg_t) * 1000
        _, kub = nk.signal_fixpeaks(np.round(ppg_t * fs).astype(int), sampling_rate=fs, iterative=True, method="Kubios")
        kub_t = np.asarray(kub, float) / fs
        kub_ibi = np.diff(kub_t) * 1000
        stages = {"kubios": (kub_t[1:], kub_ibi), "kubios+med3": (kub_t[1:], clean_and_smooth_ibi(kub_ibi))}
        for stage, (t, ibi) in stages.items():
            got = hrv_metrics(t, ibi, frequency=True)
            rows.append({"case": case, "subject": g.subject.iloc[0], "fold": folds[idx[0]], "stage": stage,
                         "n_beats_changed": int(abs(len(kub_t) - len(ppg_t))),
                         **{f"abs_err_{k}": abs(got[k] - ref[k]) for k in TARGETS + ["lf_hf_ratio", "hf_power_ms2"]}})
        feats.append({"case": case, "fold": folds[idx[0]], **window_descriptors(raw_ibi),
                      **{f"ecg_{k}": ref[k] for k in TARGETS}})
    F = pd.DataFrame(feats)
    X = F[[c for c in F.columns if c not in ("case", "fold") and not c.startswith("ecg_")]].to_numpy(float)
    for name, make in {"direct_rf": lambda: RandomForestRegressor(500, min_samples_leaf=3, random_state=42, n_jobs=-1),
                       "direct_hgb": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                                           random_state=42)}.items():
        pred = {k: np.zeros(len(F)) for k in TARGETS}
        for k in range(5):
            tr, te = F.fold.to_numpy() != k, F.fold.to_numpy() == k
            for tgt in TARGETS:
                y = F[f"ecg_{tgt}"].to_numpy(float)
                ylog = np.log1p(y) if tgt != "mean_hr_bpm" else y        # skewed HRV targets fitted in log space
                p = make().fit(X[tr], ylog[tr]).predict(X[te])
                pred[tgt][te] = np.expm1(p) if tgt != "mean_hr_bpm" else p
        for i, case in enumerate(F.case):
            rows.append({"case": case, "fold": F.fold[i], "stage": name,
                         **{f"abs_err_{t}": abs(pred[t][i] - F[f"ecg_{t}"][i]) for t in TARGETS}})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "baselines_by_window.csv", index=False, float_format="%.5g")
    s = d.groupby("stage")[[c for c in d.columns if c.startswith("abs_err_")]].mean()
    pd.set_option("display.width", 200)
    print(s.round(3).to_string())
    print("Kubios changed the beat count in", int((d[d.stage == 'kubios'].n_beats_changed > 0).sum()), "of", d.case.nunique(), "segments")


if __name__ == "__main__":
    main()
