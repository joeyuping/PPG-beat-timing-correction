#!/usr/bin/env python3
"""PPG-DaLiA (15 adults, wrist PPG at 64 Hz, chest ECG, about 2.5 h of daily life) with the validity gate (Table III).

    prepare   PPG systolic peaks on the wrist PPG upsampled to 512 Hz, validity gate, pairing with the dataset's R peaks
    run       training regimes vitaldb / in-domain (five subject folds S1-3, S4-6, ...) / mixed, and the BSN pipeline;
              every corrector with interval cleaning and with adaptive median-3; 300-s and 120-s windows
    report    errors on the ECG intervals of the same beats as the accepted PPG intervals; windows with at least 10 %
              coverage; mean over subjects of the per-subject mean

    python benchmarks/wearable_dalia.py [prepare|run|report|all]      -> results/dalia_by_window.csv
"""
import importlib
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from common import (DALIA, LESS, MODELS, RESULTS, ZERO, Segment, correct_beat_times, fitted, hrv, load_cohort,
                    match_ppg_to_ecg, nn_edit, runs_table, show, strict_table)
from ppg2ecg.pipeline import process_ppg

FS_ECG, FS_PPG, FS = 700, 64, 512
SUBJECTS = [f"S{i}" for i in range(1, 16)]
FOLDS = [SUBJECTS[i:i + 3] for i in range(0, 15, 3)]
ACTIVITY = {0: "transient", 1: "sitting", 2: "stairs", 3: "soccer", 4: "cycling", 5: "driving", 6: "lunch",
            7: "walking", 8: "working"}
MIN_COVERAGE = 0.10
BEATS = MODELS / "dalia_beats"


class _ArraysOnly(pickle.Unpickler):
    """The dataset ships pickles; load NumPy arrays and nothing else."""
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, mod, name):
        if (mod, name) not in self.OK:
            raise pickle.UnpicklingError(f"refusing {mod}.{name}")
        return getattr(importlib.import_module("numpy._core.multiarray" if mod == "numpy.core.multiarray" else mod), name)


def prepare():
    BEATS.mkdir(parents=True, exist_ok=True)
    for s in SUBJECTS:
        with open(DALIA / s / f"{s}.pkl", "rb") as f:
            d = _ArraysOnly(f, encoding="latin1").load()
        R = np.round(d["rpeaks"] / FS_ECG * FS).astype(int)
        res = process_ppg(ZERO, resample_poly(d["signal"]["wrist"]["BVP"][:, 0], FS // FS_PPG, 1), FS, post="none")
        P, valid = np.round(res.ppg_times_s * FS).astype(int), res.valid
        # the two devices have separate clocks: find the lag at which most R peaks have an accepted PPG peak within 60 ms
        lags, Pv = np.arange(-FS, FS, 2), P[valid]
        hits = [np.sum(np.searchsorted(Pv, R + L + 30, "right") > np.searchsorted(Pv, R + L, "left")) for L in lags]
        shift = int(lags[int(np.argmax(hits))]) - int(0.25 * FS)
        pairs = match_ppg_to_ecg(R, Pv - shift, FS)
        pairs[:, 1] += shift
        np.savez(BEATS / f"{s}.npz", R=R, P=P, valid=valid, pairs=pairs, activity=d["activity"][:, 0])
        print(f"{s}: {len(R)} R peaks, {len(P)} PPG peaks, {valid.mean():.0%} accepted, {len(pairs)} pairs", flush=True)


def rmssd_sdnn(ibi, m):
    d = np.diff(np.where(m, ibi, np.nan))
    d = d[np.isfinite(d)]
    return (float(np.sqrt(np.mean(d**2))) if len(d) >= 10 else np.nan,
            float(np.std(ibi[m], ddof=1)) if m.sum() >= 10 else np.nan)


def score(s, z, models, t0, t1):
    R, P = z["R"] / FS, z["P"] / FS
    pair = dict(zip(z["pairs"][:, 1].tolist(), z["pairs"][:, 0].tolist()))
    r = R[(R >= t0) & (R < t1)]
    sel = (P >= t0) & (P < t1)
    p, ok = P[sel], z["valid"][sel]
    ref = hrv(r[1:], nn_edit(np.diff(r) * 1000))
    a = z["activity"][int(t0 * 4):int(t1 * 4)].astype(int)
    a = a[a > 0]
    info = {"subject": s, "t0": t0, "minutes": (t1 - t0) / 60, "ecg_hr": ref["mean_hr_bpm"], "ecg_sdnn": ref["sdnn_ms"],
            "ecg_rmssd": ref["rmssd_ms"], "activity": ACTIVITY[int(np.bincount(a).argmax())] if len(a) else "transient"}
    ecg = nn_edit(np.diff(np.array([pair.get(int(x), np.nan) for x in z["P"][sel]], float) / FS) * 1000)
    rows, common = [], None
    for name, (m, post) in models.items():
        ibi = correct_beat_times(m, p, post=post, valid=ok).final_ibi_ms
        if common is None:                                  # first entry: uncorrected
            common = np.isfinite(ibi) & np.isfinite(ecg)
            info["coverage"] = float(np.nansum(ibi) / 1000 / (t1 - t0))
        keep = common & np.isfinite(ibi)
        (er, es), (pr, ps) = rmssd_sdnn(ecg, keep), rmssd_sdnn(ibi, keep)
        rows.append({**info, "stage": name, "err_rmssd_ms": pr - er, "err_sdnn_ms": ps - es})
    return rows


def run():
    beats = {s: dict(np.load(BEATS / f"{s}.npz")) for s in SUBJECTS}
    segs = {s: Segment(name=s, fs=FS, ecg_r_idx=z["pairs"][:, 0], ppg_peak_idx=z["pairs"][:, 1]) for s, z in beats.items()}
    vitaldb = runs_table(load_cohort(LESS))
    shared = {"vitaldb|calibrated": fitted("less_strict/calibrated_all", "calibrated", vitaldb),
              "vitaldb|cnn": fitted("less_strict/cnn_all", "cnn", vitaldb),
              "bsn|hgb21": fitted("strict/hgb21_all", "hgb21", strict_table())}
    rows = []
    for k, test in enumerate(FOLDS):
        train = runs_table([segs[s] for s in SUBJECTS if s not in test])
        both = pd.concat([vitaldb[train.columns], train], ignore_index=True)
        fold = {f"{reg}|{m}": fitted(f"dalia/{reg}_{m}_f{k}", m, t)
                for reg, t in (("in-domain", train), ("mixed", both)) for m in ("calibrated", "cnn")}
        models = {"clean_only": (ZERO, "clean"), "median3_only": (ZERO, "median3")}
        for n, m in {**shared, **fold}.items():
            models[n], models[f"{n}+median3"] = (m, "clean"), (m, "median3")
        for s in test:
            end = beats[s]["R"][-1] / FS
            for sec in (300, 120):
                for t0 in np.arange(0, end - sec + 1e-9, sec):
                    rows += score(s, beats[s], models, t0, t0 + sec)
        print(f"fold {k}: tested on {test}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "dalia_by_window.csv", index=False, float_format="%.5g")


def summary(minutes=5) -> pd.DataFrame:
    d = pd.read_csv(RESULTS / "dalia_by_window.csv")
    d = d[(d.minutes == minutes) & (d.coverage >= MIN_COVERAGE)]
    d = d.assign(abs_rmssd=d.err_rmssd_ms.abs(), abs_sdnn=d.err_sdnn_ms.abs())
    out = d.groupby(["stage", "subject"])[["abs_rmssd", "err_rmssd_ms", "abs_sdnn"]].mean().groupby("stage").mean()
    out.attrs["n"] = int((d.stage == "clean_only").sum())
    return out


def report():
    d = pd.read_csv(RESULTS / "dalia_by_window.csv")
    u = d[(d.stage == "clean_only") & (d.minutes == 5)]
    print(f"gate: mean coverage {u.coverage.mean():.0%} of {len(u)} five-minute windows, {(u.coverage == 0).sum()} with none")
    for minutes in (5, 2):
        s = summary(minutes)
        print(f"\n{minutes}-min windows with >= {MIN_COVERAGE:.0%} coverage: {s.attrs['n']}")
        show(s)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for step in ("prepare", "run", "report") if what == "all" else (what,):
        {"prepare": prepare, "run": run, "report": report}[step]()
