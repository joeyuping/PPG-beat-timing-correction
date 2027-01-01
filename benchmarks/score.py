#!/usr/bin/env python3
"""HRV of the ECG and of every corrected PPG, all by NeuroKit2, one row per recording and method.

    python benchmarks/score.py data/beats.npz predictions results/scores.csv.gz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from data import JOBS, load
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.ibi import adaptive_med3
from ppg2ecg.shape import edit_intervals, running_median

INDICES = dict(mean_hr_bpm="hr", sdnn_ms="sdnn", rmssd_ms="rmssd", lf_power_ms2="lf", hf_power_ms2="hf", lf_hf_ratio="lfhf")


def hrv(ibi_ms) -> dict:
    x = np.asarray(ibi_ms, float)
    f = np.isfinite(x)
    if f.sum() < 30:
        return dict.fromkeys(INDICES.values(), np.nan)
    h = hrv_metrics(np.cumsum(np.where(f, x, np.nanmedian(x))) / 1000, x)
    return {v: h[k] for k, v in INDICES.items()}


def rms(e):
    return np.sqrt(np.nanmean(np.clip(e, -150, 150) ** 2))


def beat_time_errors(p, y, d) -> dict:
    """RMS beat-time error (ms) without the slow delay: over all paired beats, and over those with both intervals used for HRV."""
    e = y - d
    e = e - running_median(e)
    k = np.r_[True, p.ok] & np.r_[p.ok, True] & np.isfinite(e)
    return dict(pos_rms=rms(e), pos_rms_used=rms(e[k]) if k.sum() > 30 else np.nan)


def matched_rmssd(ibi_ms, ecg_ibi_ms) -> dict:
    """RMSSD of both signals over the same pairs of successive intervals (ms)."""
    a, b = np.diff(edit_intervals(ibi_ms)), np.diff(edit_intervals(ecg_ibi_ms))
    k = np.isfinite(a) & np.isfinite(b)
    if k.sum() < 20:
        return dict(rmssd_same=np.nan, rmssd_same_ref=np.nan)
    return dict(rmssd_same=np.sqrt(np.mean(a[k] ** 2)), rmssd_same_ref=np.sqrt(np.mean(b[k] ** 2)))


def irregularity(ecg_ibi_ms) -> float:
    """Share of the ECG intervals that differ by more than 15% from the median of the 11 around them."""
    x = pd.Series(np.asarray(ecg_ibi_ms, float))
    return ((x / x.rolling(11, center=True, min_periods=3).median() - 1).abs().dropna() > 0.15).mean()


def score(q, predictions: dict) -> list[dict]:
    p, y = q.train, q.deviation_ms
    t = p.continuous_s * 1000
    ecg = edit_intervals(q.ecg_ibi_ms)
    base = dict(rec=q.name, set=q.set, sub=q.subject, act=q.activity, fold=q.fold, strict=q.strict, used=p.ok.mean(), irregular=irregularity(q.ecg_ibi_ms),
                **{f"{k}_ref": v for k, v in hrv(ecg).items()})
    i = q.r_index                                                            # the ECG interval under each pulse interval
    ecg_same = np.where((np.diff(i) == 1) & (i[:-1] >= 0), q.ecg_ibi_ms[np.clip(i[:-1], 0, len(q.ecg_ibi_ms) - 1)], np.nan)
    pair = np.isfinite(y[1:]) & np.isfinite(y[:-1]) & (np.diff(q.r_index) == 1) & p.ok
    rows = []
    for m, d in {"raw": np.zeros(len(t)), "median3": None, **predictions}.items():
        ibi = adaptive_med3(np.diff(t)) if d is None else np.diff(t - d)
        e = None if d is None else y - d
        rows.append({**base, "model": m, **hrv(edit_intervals(np.where(p.ok, ibi, np.nan))),
                     **matched_rmssd(np.where(p.ok, ibi, np.nan), ecg_same),
                     "int_rms": rms((ibi - (np.diff(p.times_s) * 1000 - np.diff(y)))[pair]) if pair.sum() > 30 else np.nan,
                     **({} if d is None else beat_time_errors(p, y, d))})
    return rows


def main(beats, predictions, out):
    P = {}
    for f in sorted(Path(predictions).glob("*.npz")):
        with np.load(f) as z:
            for n in z.files:
                P.setdefault(n, {})[f.stem] = z[n]
    rows = Parallel(JOBS)(delayed(score)(q, P.get(q.name, {})) for q in load(beats))
    d = pd.DataFrame(sum(rows, []))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False, float_format="%.5g")
    print(f"{out}: {d.rec.nunique()} recordings, {d.model.nunique()} methods")


if __name__ == "__main__":
    main(*sys.argv[1:4])
