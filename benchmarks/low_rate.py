#!/usr/bin/env python3
"""Surgical PPG reduced to 125, 64 and 32 Hz, interpolated back to 500 Hz, pulses and shape measured again, corrected by
the networks that were trained at 500 Hz on the other patients.

    python benchmarks/low_rate.py models results/scores_low_rate.csv.gz       (models: the folder of train.py --save-models)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import resample_poly

from data import JOBS, ROOT, VITALDB, Recording
from ppg2ecg.detection import detect_ecg_r, detect_ppg_peaks, fill_nans
from ppg2ecg.networks import load_model
from ppg2ecg.pairing import VITALDB_DELAYS, estimate_delay, match_beats, qrs_similarity, reference_beats, subsample_peak
from ppg2ecg.shape import polarity, pulse_landmarks
from ppg2ecg.training import pair_recording
from score import score

RATES = {125: (1, 4), 64: (16, 125), 32: (8, 125)}


def job(w, models):
    with np.load(VITALDB / f"{w.window}.npz") as z:
        ecg, ppg, fs = np.asarray(z["ecg"], float), fill_nans(np.asarray(z["ppg"], float)), float(z["fs"])
    r_s, good, clean = reference_beats(ecg, detect_ecg_r(ecg, fs), fs)
    sim, amp = qrs_similarity(ecg, r_s, fs)
    rows = []
    for rate, (up, down) in RATES.items():
        x = resample_poly(resample_poly(ppg, up, down), down, up)[:len(ppg)]
        inv = polarity(x, fs) == "inverted"
        P = detect_ppg_peaks(x, fs, polarity="inverted" if inv else "as_recorded")
        if len(P) < 100:
            continue
        L = pulse_landmarks(x, P, fs, inv)
        t = subsample_peak(-x if inv else x, P) / fs
        i, j = match_beats(r_s, t, estimate_delay(r_s[good], t, VITALDB_DELAYS)[0])
        rec = pair_recording(t, L, r_s, i, j, good & (sim >= 0.9) & (amp > 0.5) & (amp < 2), interval_clean=clean)
        if rec is None:
            continue
        q = Recording(**vars(rec), name=f"surgery|{w.window}", set="surgery", subject=str(w.subject), fold=int(w.fold), strict=bool(w.strict))
        rows += [{"rate": rate, **r} for r in score(q, {k: m.predict(q.train) for k, m in models[q.fold].items()})]
    return rows


def main(models, out):
    M = {k: {t: load_model(Path(models) / f"{t}_f{k}.pt") for t in ("cal", "cal_shape", "cnn", "cnn_shape")} for k in range(5)}
    w = pd.read_csv(ROOT / "cohorts/surgery_windows.csv").dropna(subset=["fold"])
    rows = Parallel(JOBS)(delayed(job)(x, M) for x in list(w.itertuples(index=False)))
    pd.DataFrame(sum(rows, [])).to_csv(out, index=False, float_format="%.5g")


if __name__ == "__main__":
    main(*sys.argv[1:3])
