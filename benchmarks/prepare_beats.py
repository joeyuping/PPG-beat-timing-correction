#!/usr/bin/env python3
"""Beat times of all four cohorts in one file, the input of systematic_run.py.

    python benchmarks/prepare_beats.py [data/beats.npz]

Folders of the cohorts: see common.py. Keys are "cohort|recording|field"; indices are samples at 500 Hz (dalia: 512 Hz).
    strict  R, P       paired ECG R peaks and PPG peaks of the clean window
            Pskew      all PPG peaks, polarity from the waveform skewness
    less    R, P       paired beats (training)
            dR, dP, C  all detected R peaks and PPG peaks, and each QRS's correlation with the window's template (scoring)
    ptt     R, dP      annotated R peaks, all PPG peaks;  pairs: (R, P) of the paired beats
    dalia   R, P       R peaks, all PPG peaks;  valid: accepted by the validity gate;  pairs: (R, P) of the paired beats
"""
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import wearable_dalia
from common import (JOBS, LESS, STRICT, detect_ppg_peaks, less_strict_detections, load_cohort, load_segment, polarity,
                    ptt_records)


def strict(seg):
    s = load_segment(STRICT / f"{seg.name}.npz", load_waveforms=True)
    ppg = np.nan_to_num(s.ppg, nan=float(np.nanmedian(s.ppg)))
    return {"R": s.ecg_r_idx, "P": s.ppg_peak_idx, "Pskew": detect_ppg_peaks(ppg, s.fs, polarity=polarity(ppg, s.fs))}


def less(seg):
    _, R, P, C = less_strict_detections(seg.name)
    return {"R": seg.ecg_r_idx, "P": seg.ppg_peak_idx, "dR": R, "dP": P, "C": C}


def main(out):
    d = {}

    def add(cohort, names, recs):
        for n, r in zip(names, recs):
            for f, x in r.items():
                x = np.asarray(x)
                d[f"{cohort}|{n}|{f}"] = x if x.dtype == bool else x.astype(np.float32 if x.dtype.kind == "f" and f == "C" else np.int32)
        print(f"{cohort}: {len(names)} recordings", flush=True)

    for cohort, folder, f in (("strict", STRICT, strict), ("less", LESS, less)):
        segs = load_cohort(folder)
        add(cohort, [s.name for s in segs], Parallel(n_jobs=JOBS)(delayed(f)(s) for s in segs))
    p = ptt_records()
    add("ptt", list(p), [{"R": r["R"], "dP": r["peaks"], "pairs": np.c_[r["seg"].ecg_r_idx, r["seg"].ppg_peak_idx]} for r in p.values()])
    if not all((wearable_dalia.BEATS / f"{s}.npz").exists() for s in wearable_dalia.SUBJECTS):
        wearable_dalia.prepare()
    z = [np.load(wearable_dalia.BEATS / f"{s}.npz") for s in wearable_dalia.SUBJECTS]
    add("dalia", wearable_dalia.SUBJECTS, [{f: x[f] for f in ("R", "P", "valid", "pairs")} for x in z])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **d)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/beats.npz")
