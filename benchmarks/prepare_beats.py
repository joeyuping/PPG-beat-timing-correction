#!/usr/bin/env python3
"""Raw recordings -> prepared beats of the three datasets, one .npz file.

    python benchmarks/prepare_beats.py data/beats.npz [surgery] [finger] [wrist]      (default: all three)

PPG2ECG_TIMING_POINT=slope (or half, foot) times every pulse at that point of its upstroke instead of its peak.
"""
import importlib
import os
import pickle
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import resample_poly

from data import DALIA, JOBS, PTT, ROOT, VITALDB, Recording, save
from ppg2ecg.detection import detect_ppg_peaks
from ppg2ecg.pairing import VITALDB_DELAYS, delay_in_range, match_beats, match_drifting
from ppg2ecg.quality import ppg_beat_quality
from ppg2ecg.shape import pulse_landmarks
from ppg2ecg.training import meets_criteria, pair_recording, prepare_recording


POINT = os.environ.get("PPG2ECG_TIMING_POINT", "peak")


# ------------------------------------------------------------------------------------------------------- surgery
def surgery_window(w):
    with np.load(VITALDB / f"{w.window}.npz") as z:
        rec, info = prepare_recording(z["ecg"], z["ppg"], float(z["fs"]), VITALDB_DELAYS, timing_point=POINT)
    if rec is None or not meets_criteria(info):                  # does not happen with the listed windows
        print(f"{w.window}: rejected ({info['why'] or 'criteria'})")
        return None
    return Recording(**vars(rec), name=f"surgery|{w.window}", set="surgery", subject=str(w.subject), fold=int(w.fold), strict=bool(w.strict))


def surgery():
    w = pd.read_csv(ROOT / "cohorts/surgery_windows.csv").dropna(subset=["fold"])
    return Parallel(JOBS)(delayed(surgery_window)(x) for x in w.itertuples())


# --------------------------------------------------------------------------------------------------- finger clip
def finger():
    """Pulse transit time dataset, distal channel. The signal falls as blood volume rises, so it is inverted. ECG and
    PPG come from one laboratory device, so the delay is a physiological one."""
    import wfdb

    def job(name):
        r = wfdb.rdrecord(str(PTT / name))
        fs, ppg = float(r.fs), r.p_signal[:, r.sig_name.index("pleth_2")].astype(float)
        r_s = np.asarray(wfdb.rdann(str(PTT / name), "atr").sample, int) / fs
        P = detect_ppg_peaks(ppg, fs, polarity="inverted")
        L = pulse_landmarks(ppg, P, fs, inverted=True)
        valid = ppg_beat_quality(-ppg, fs, P)[0].astype(bool) & np.isfinite(L["slope"])
        i, j = match_beats(r_s, P / fs, delay_in_range(r_s, P / fs), tol_s=0.15)
        rec = pair_recording(P / fs, L, r_s, i, j, np.ones(len(r_s), bool), valid, timing_point=POINT)
        s, act = name.split("_")
        return None if rec is None else Recording(**vars(rec), name=f"ptt|{name}|0", set="finger clip", subject=s, activity=act,
                                                  fold=(int(s[1:]) - 1) // 2)
    names = [n for n in (PTT / "RECORDS").read_text().split() if n != "s13_walk"]      # its ECG is flagged by the dataset
    return Parallel(JOBS)(delayed(job)(n) for n in names)


# --------------------------------------------------------------------------------------------------------- wrist
class ArraysOnly(pickle.Unpickler):
    """PPG-DaLiA ships pickles; load NumPy arrays and nothing else."""
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, mod, name):
        if (mod, name) not in self.OK:
            raise pickle.UnpicklingError(f"refusing {mod}.{name}")
        return getattr(importlib.import_module("numpy._core.multiarray" if mod == "numpy.core.multiarray" else mod), name)


def wrist_beats(bvp, fs=512):
    """64-Hz wrist PPG -> pulse times, landmarks and which pulses the quality check accepts. The Empatica E4 stores its
    signal upright: it rises quickly at each pulse and falls slowly. The skewness rule picks the wrong side here."""
    x = resample_poly(np.asarray(bvp, float), fs // 64, 1)
    P = detect_ppg_peaks(x, fs, polarity="as_recorded")
    L = pulse_landmarks(x, P, fs)
    return P / fs, L, ppg_beat_quality(x, fs, P)[0].astype(bool) & np.isfinite(L["slope"])


def wrist_windows(s, t, L, valid, r_s, length=300, timing_point=POINT):
    """Pair one subject's pulses with the R peaks (separate clocks) and cut the recording into windows."""
    v = np.flatnonzero(valid)
    i, j = match_drifting(r_s, t[v])
    j, out = v[j], []
    for t0 in np.arange(0, t[-1] - length, length):
        a, b = (t >= t0) & (t < t0 + length), (r_s >= t0) & (r_s < t0 + length)
        if a.sum() < 100 or b.sum() < 100:
            continue
        a0, b0, m = np.flatnonzero(a)[0], np.flatnonzero(b)[0], a[j] & b[i]
        rec = pair_recording(t[a], {k: q[a] for k, q in L.items()}, r_s[b], i[m] - b0, j[m] - a0, np.ones(b.sum(), bool), valid[a],
                             timing_point=timing_point)
        if rec is not None:
            out.append(Recording(**vars(rec), name=f"dalia|{s}|{int(t0)}", set="wrist", subject=s, activity="wrist",
                                 fold=(int(s[1:]) - 1) // 3))
    return out


def wrist():
    def job(s):
        with open(DALIA / s / f"{s}.pkl", "rb") as f:
            d = ArraysOnly(f, encoding="latin1").load()
        return wrist_windows(s, *wrist_beats(d["signal"]["wrist"]["BVP"][:, 0]), np.round(d["rpeaks"] / 700 * 512) / 512)
    return sum(Parallel(JOBS)(delayed(job)(f"S{k}") for k in range(1, 16)), [])


if __name__ == "__main__":
    out, which = sys.argv[1], sys.argv[2:] or ["surgery", "finger", "wrist"]
    recs = []
    for k in which:
        r = [x for x in {"surgery": surgery, "finger": finger, "wrist": wrist}[k]() if x is not None]
        print(f"{k}: {len(r)} recordings, {len({x.subject for x in r})} subjects, {sum(sum(map(len, x.runs)) for x in r):,} training beats", flush=True)
        recs += r
    save(out, recs)
