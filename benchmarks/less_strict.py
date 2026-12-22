#!/usr/bin/env python3
"""Less strict VitalDB cohort (884 patients): patient-level five-fold cross-validation, scored end to end (Table III).

Training rows come from gap-free runs of paired beats (common.runs_table). Each held-out window is scored as on a
device: every PPG peak detected on the raw waveform (polarity from its skewness) goes through gap splitting,
correction and interval cleaning. Reference: normal-to-normal ECG intervals (common.nn_edit, plus both intervals
around every beat whose QRS correlates < 0.85 with the window's median template). Rhythm class: share of ECG
intervals excluded (sinus < 5 %, ectopy 5-20 %, irregular >= 20 %).

    python benchmarks/less_strict.py            -> results/less_strict_by_window.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import (BASELINES, JOBS, LESS, RESULTS, correct_beat_times, errors, fitted, hrv, less_strict_detections,
                    less_strict_folds, load_cohort, load_model, MODELS, nn_edit, runs_table, show)

KINDS = ("calibrated", "cnn")


def score(name, k):
    import torch
    torch.set_num_threads(1)
    fs, R, P, C = less_strict_detections(name)
    if len(R) < 60 or len(P) < 60:
        return []
    nn = nn_edit(np.diff(R) / fs * 1000)
    odd = ~(np.nan_to_num(C, nan=0.0) >= 0.85)
    nn[odd[1:] | odd[:-1]] = np.nan
    ref = hrv(R[1:] / fs, nn)
    info = {"window": name, "fold": k, "pct_edited": 100 * np.mean(~np.isfinite(nn)), "n_r": len(R), "n_p": len(P),
            "ecg_rmssd_ms": ref["rmssd_ms"], "ecg_sdnn_ms": ref["sdnn_ms"]}
    models = {**BASELINES, **{m: (load_model(MODELS / f"less_strict/{m}_f{k}.pt"), "clean") for m in KINDS}}
    t = P / fs
    return [{**info, "stage": s, **errors(hrv(t[1:], correct_beat_times(m, t, post=post).final_ibi_ms), ref)}
            for s, (m, post) in models.items()]


def main():
    segs = load_cohort(LESS)
    folds = less_strict_folds(segs)
    for k in range(5):
        train = runs_table([s for s, f in zip(segs, folds) if f != k])
        for m in KINDS:
            fitted(f"less_strict/{m}_f{k}", m, train)
        print(f"fold {k}: {train.case.nunique()} training runs", flush=True)
    rows = Parallel(n_jobs=JOBS)(delayed(score)(s.name, k) for s, k in zip(segs, folds))
    d = pd.DataFrame([r for x in rows for r in x])
    d["rhythm"] = pd.cut(d.pct_edited, [-1, 5, 20, 101], labels=["sinus", "ectopy", "irregular"])
    d.to_csv(RESULTS / "less_strict_by_window.csv", index=False, float_format="%.5g")
    report()


def report():
    d = pd.read_csv(RESULTS / "less_strict_by_window.csv")
    d["abs"] = d.err_rmssd_ms.abs()
    print(d.drop_duplicates("window").rhythm.value_counts().to_dict())
    g = d.groupby(["stage", "rhythm"])
    show(pd.concat({"median |err|": g["abs"].median().unstack(), "mean |err|": g["abs"].mean().unstack(),
                    "mean err": g.err_rmssd_ms.mean().unstack()}, axis=1))


if __name__ == "__main__":
    main()
