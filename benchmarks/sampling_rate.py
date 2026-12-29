#!/usr/bin/env python3
"""PPG sampling rate: does the correction survive wearable rates (250 to 32 Hz)?

Each strict window's PPG waveform is resampled (polyphase, anti-aliased) to the target rate and peaks are
re-detected there, either at integer samples or refined by parabolic interpolation on the band-passed signal.
The ECG reference stays at 500 Hz. Each re-detected peak is matched to the stored beat within 60 ms; windows
where any stored beat finds no peak are dropped (counted).

Two model settings, patient-level 5-fold CV with the usual folds:
    trained@500   fold models trained at 500 Hz (common.strict_fold_models), applied at the target rate
    retrained     fold models retrained on beats detected at the target rate (parabolic refinement only)

    python benchmarks/sampling_rate.py            -> results/sampling_rate.csv
"""
from __future__ import annotations

from math import gcd

import numpy as np
import pandas as pd
from scipy import signal

from common import RESULTS, STRICT, strict_fold_models, strict_folds
from ppg2ecg.dataset import Segment, build_table, load_cohort, load_segment
from ppg2ecg.detection import bandpass, ppg_peak_candidates
from ppg2ecg.evaluation import score_predictions

RATES = (500, 250, 128, 64, 32)
RETRAIN = (250, 128, 64, 32)
KEEP_STAGES = ("raw_ppg", "clean_only", "adaptive_median3_only", "learned_corrected_then_clean",
               "learned_corrected_then_adaptive_median3")
US = 1e6   # segments are rebuilt on a microsecond grid so sub-sample peak times survive


def stored_polarity_peaks(seg) -> tuple[np.ndarray, str, float]:
    """Detector peak train (either polarity) that best agrees with the stored PPG peaks (+-20 ms)."""
    best = None
    for peaks, pol, _ in ppg_peak_candidates(seg.ppg, seg.fs):
        if len(peaks) == 0:
            continue
        j = np.clip(np.searchsorted(peaks, seg.ppg_peak_idx), 1, len(peaks) - 1)
        near = np.minimum(np.abs(peaks[j] - seg.ppg_peak_idx), np.abs(peaks[j - 1] - seg.ppg_peak_idx))
        agree = float(np.mean(near <= 0.02 * seg.fs))
        if best is None or agree > best[2]:
            best = (peaks, pol, agree)
    return best


def parabolic(y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    i = idx[(idx > 0) & (idx < len(y) - 1)]
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2 * b + c
    delta = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / den, 0.0)
    out = idx.astype(float)
    out[(idx > 0) & (idx < len(y) - 1)] = i + np.clip(delta, -0.5, 0.5)
    return out


def rebuilt(seg, pol: str, rate: int, interp: bool) -> Segment | None:
    x = seg.ppg
    if rate != int(seg.fs):
        g = gcd(rate, int(seg.fs))
        x = signal.resample_poly(x, rate // g, int(seg.fs) // g)
    peaks = next(p for p, name, _ in ppg_peak_candidates(x, rate) if name == pol)
    if interp:
        y = bandpass(x, 0.5, 8.0, rate) * (1.0 if pol == "as_recorded" else -1.0)
        t = parabolic(y, peaks) / rate
    else:
        t = peaks / rate
    ref = seg.ppg_times_s
    j = np.clip(np.searchsorted(t, ref), 1, len(t) - 1)
    pick = np.where(np.abs(t[j] - ref) < np.abs(t[j - 1] - ref), j, j - 1)
    if np.any(np.abs(t[pick] - ref) > 0.06) or len(np.unique(pick)) != len(pick):
        return None
    return Segment(name=seg.name, fs=US, ecg_r_idx=np.round(seg.ecg_times_s * US).astype(np.int64),
                   ppg_peak_idx=np.round(t[pick] * US).astype(np.int64), caseid=seg.caseid)


def main():
    segs = load_cohort(STRICT)
    base = build_table(segs)
    base_folds = strict_folds(base)
    fold_of = dict(zip(base.case, base_folds))
    trained500 = {k: strict_fold_models(base, base_folds, k) for k in range(5)}

    wave = [load_segment(STRICT / f"{s.name}.npz", load_waveforms=True) for s in segs]
    pols = [stored_polarity_peaks(w)[1] for w in wave]
    rows, kept = [], []
    for rate in RATES:
        for interp in (False, True):
            vs = [r for r in (rebuilt(w, p, rate, interp) for w, p in zip(wave, pols)) if r is not None]
            kept.append({"rate": rate, "interp": interp, "windows": len(vs), "of": len(wave)})
            print(kept[-1], flush=True)
            t = build_table(vs)
            folds = t.case.map(fold_of).to_numpy()
            settings = {"trained@500": lambda k: trained500[k]}
            if interp and rate in RETRAIN:
                settings["retrained"] = lambda k: strict_fold_models(t, folds, k, tag=f"fs{rate}_interp")
            for setting, get in settings.items():
                for k in range(5):
                    te = t[folds == k]
                    for name, m in get(k).items():
                        for r in score_predictions(te, m.predict_table(te), name):
                            if r["stage"] in KEEP_STAGES:
                                rows.append({"rate": rate, "interp": interp, "setting": setting, "fold": k, **r})
    d = pd.DataFrame(rows)
    base_rows = d[d.stage.isin(["raw_ppg", "clean_only", "adaptive_median3_only"]) & (d.model == "random_forest")
                  & (d.setting == "trained@500")].assign(model=lambda x: x.stage, setting="-")
    learned = d[d.stage == "learned_corrected_then_clean"]
    s = pd.concat([base_rows, learned]).groupby(["setting", "model", "interp", "rate"]).abs_err_rmssd_ms.mean()
    pd.set_option("display.width", 220, "display.float_format", "{:.2f}".format)
    print("\nRMSSD MAE (ms) by PPG sampling rate")
    print(s.unstack("rate").to_string())
    s.unstack("rate").to_csv(RESULTS / "sampling_rate.csv", float_format="%.5g")


if __name__ == "__main__":
    main()
