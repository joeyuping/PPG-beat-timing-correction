#!/usr/bin/env python3
"""Waveform validity gate (ppg2ecg.quality) and noise removal versus correction (Supplementary S6 and S7).

    calibrate  derive ppg2ecg.quality.PPG_RULES from the 40 clean windows in cohorts/gate_calibration_windows.txt
    accept     share of 8-s segments accepted: clean VitalDB windows of other patients, wearable recordings by activity,
               synthetic noise, and signals that are not PPG (accelerometer axes, ECG)
    injection  30 % of clean held-out windows replaced by noise blocks (10-30 s, twice the PPG's SD): RMSSD error of
               the held-out calibrated model without and with the gate
    stages     wearable dataset: cleaning, median-3, gate and correction (trained on VitalDB; leave one subject out),
               alone and combined

    python benchmarks/gate.py [calibrate|test]      -> results/gate_{accept,injection,stages}.csv
(run less_strict.py and wearable_ptt.py first: their models and rhythm labels are reused)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import (JOBS, LESS, MODELS, PTT, PTT_CHANNEL, PTT_EXCLUDE, RESULTS, ZERO, Segment, bandpass, correct_beat_times,
                    detect_ppg_peaks, less_strict_detections, load_cohort, load_model, load_segment, match_ppg_to_ecg, nn_edit, show,
                    upright)
from ppg2ecg import quality as Q
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.ibi import clean_ibi_nan

FS = 500.0
KINDS = ("white", "pink", "brown", "bp0.5-8", "bp0.7-3", "bp1-2", "bp1-3", "clipped", "flat")


def noise(kind, n, rng):
    w = rng.normal(size=n)
    return {"white": lambda: w, "pink": lambda: bandpass(w, 0.05, 40, FS) + np.cumsum(rng.normal(size=n)) * 0.02,
            "brown": lambda: np.cumsum(w), "bp0.5-8": lambda: bandpass(w, 0.5, 8, FS),
            "bp0.7-3": lambda: bandpass(w, 0.7, 3, FS), "bp1-2": lambda: bandpass(w, 1, 2, FS),
            "bp1-3": lambda: bandpass(w, 1, 3, FS), "clipped": lambda: np.clip(bandpass(w, 0.5, 8, FS) * 5, -1, 1),
            "flat": lambda: 0.01 * w}[kind]()


def accept(x):
    pk = detect_ppg_peaks(x, FS, polarity="as_recorded")
    valid, seg = Q.ppg_beat_quality(x, FS, pk)
    return float(seg.ok.mean())


def rmssd(model, t, valid=None, post="clean"):
    return correct_beat_times(model, t, post=post, valid=valid).hrv()["rmssd_ms"]


def reference(R):
    return hrv_metrics(R[1:] / FS, clean_ibi_nan(np.diff(R) / FS * 1000)[0], frequency=False)["rmssd_ms"]


CALIBRATION = (Path(__file__).resolve().parents[1] / "cohorts" / "gate_calibration_windows.txt").read_text().split()


def clean_windows():
    """(window, fold) of sinus windows (< 2 % edited ECG intervals, PPG and R-peak counts within 1 %) from patients
    not used to calibrate the gate, in random order."""
    subject = {s.name: s.subject for s in load_cohort(LESS, one_per_subject=False)}
    used = {subject[n] for n in CALIBRATION}
    d = pd.read_csv(RESULTS / "less_strict_by_window.csv").drop_duplicates("window").sort_values("window")
    d = d[(d.pct_edited < 2) & ((d.n_p - d.n_r).abs() <= 0.01 * d.n_r) & ~d.window.map(subject).isin(used)]
    return d.sample(frac=1, random_state=0)[["window", "fold"]].to_records(index=False)


def segment_features(name):
    x = upright(load_segment(LESS / f"{name}.npz", load_waveforms=True).ppg, FS)
    return Q.ppg_sqi(x, FS, detect_ppg_peaks(x, FS, polarity="as_recorded"))


def calibrate(target=0.97):
    """Per-feature bound at the q-th (lower) or (1 - q)-th (upper) percentile, with the largest q that still accepts
    >= target of the segments; never stricter than ``limit``."""
    limit = {"tmpl_corr": 0.90, "ac_peak": 0.30, "spec_conc": 0.30, "harm_ratio": 0.02, "duty": 0.15, "hr_agree": 0.15,
             "clip_frac": 0.05, "ibi_cv": 0.25}
    X = pd.concat(Parallel(n_jobs=JOBS)(delayed(segment_features)(n) for n in CALIBRATION))
    X = X.dropna(subset=list(limit))
    for q in np.arange(0.0, 0.031, 0.0025):
        r = {f: ((None, max(float(X[f].quantile(1 - q)), v)) if f in ("hr_agree", "clip_frac", "ibi_cv")
                 else (min(float(X[f].quantile(q)), v), None)) for f, v in limit.items()}
        if Q.valid_segments(X, r).mean() < target:
            break
        best = r
    for f in best:
        print(f"{f:10s} derived {best[f]}   shipped {Q.PPG_RULES[f]}")


def vitaldb_accept(name):
    return {"src": "clean VitalDB", "kind": "PPG", "accept": accept(upright(load_segment(LESS / f"{name}.npz", load_waveforms=True).ppg, FS))}


def ecg_as_ppg(name):
    return {"src": "ECG as PPG", "kind": "other", "accept": accept(upright(load_segment(LESS / f"{name}.npz", load_waveforms=True).ecg, FS))}


def noise_accept(kind, i):
    return {"src": kind, "kind": "noise", "accept": accept(noise(kind, int(300 * FS), np.random.default_rng([i, KINDS.index(kind)])))}


def injection(name, fold):
    rng = np.random.default_rng(int(name[4:8]))
    x = upright(load_segment(LESS / f"{name}.npz", load_waveforms=True).ppg, FS)
    sd, n, y, mask = np.std(bandpass(x, 0.5, 8, FS)), len(x), x.copy(), np.zeros(len(x), bool)
    while mask.mean() < 0.3:
        L = int(rng.uniform(10, 30) * FS)
        a = int(rng.uniform(0, n - L))
        nz = noise(rng.choice(["white", "bp0.5-8", "pink"]), L, rng)
        y[a:a + L] = np.median(x) + nz / np.std(nz) * sd * 2
        mask[a:a + L] = True
    R = less_strict_detections(name)[1]
    ref = hrv_metrics(R[1:] / FS, nn_edit(np.diff(R) / FS * 1000), frequency=False)["rmssd_ms"]
    m = load_model(MODELS / f"less_strict/calibrated_f{fold}.pt")
    p0, p1 = (detect_ppg_peaks(s, FS, polarity="as_recorded") for s in (x, y))
    v = Q.ppg_beat_quality(y, FS, p1)[0]
    e = {"clean": rmssd(m, p0 / FS), "noise": rmssd(m, p1 / FS), "noise+gate": rmssd(m, p1 / FS, v)}
    return {"window": name, "ref": ref, **{f"err_{k}": g - ref for k, g in e.items()},
            "noise_kept": v[mask[p1]].mean(), "clean_kept": v[~mask[p1]].mean()}


def wearable_record(rec):
    import wfdb
    r = wfdb.rdrecord(str(PTT / rec))
    R = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
    x = -r.p_signal[:, r.sig_name.index(PTT_CHANNEL)]
    pk = detect_ppg_peaks(x, FS, polarity="as_recorded")
    valid, seg = Q.ppg_beat_quality(x, FS, pk)
    pairs = match_ppg_to_ecg(R, pk, FS)
    acc = [{"src": f"accelerometer, {rec.split('_')[1]}", "kind": "other",
            "accept": accept(upright(r.p_signal[:, r.sig_name.index(a)], FS))} for a in ("a_x", "a_y", "a_z")]
    acc.append({"src": f"wearable, {rec.split('_')[1]}", "kind": "PPG", "accept": float(seg.ok.mean())})
    return rec, {"R": R, "t": pk / FS, "valid": valid,
                 "seg": Segment(name=rec, fs=FS, ecg_r_idx=pairs[:, 0], ppg_peak_idx=pairs[:, 1])}, acc


def stages(s, recs, vit):
    loso = load_model(MODELS / f"ptt/calibrated_without_{s}.pt")
    rows = []
    for k, v in recs.items():
        if k.split("_")[0] != s:
            continue
        ref = reference(v["R"])
        for name, m, post in (("uncorrected", ZERO, "none"), ("cleaning", ZERO, "clean"), ("median-3", ZERO, "median3"),
                              ("VitalDB", vit, "clean"), ("VitalDB + median-3", vit, "median3"),
                              ("in-domain", loso, "clean"), ("in-domain + median-3", loso, "median3")):
            for gate in (False, True):
                rows.append({"record": k, "activity": k.split("_")[1], "stage": name, "gate": gate, "ref": ref,
                             "err": rmssd(m, v["t"], v["valid"] if gate else None, post) - ref,
                             "kept": float(v["valid"].mean()) if gate else 1.0})
    return rows


def test():
    w = clean_windows()
    names = [r for r in (PTT / "RECORDS").read_text().split() if r not in PTT_EXCLUDE]
    with Parallel(n_jobs=JOBS) as par:
        A = par([delayed(vitaldb_accept)(n) for n, _ in w[:100]] + [delayed(ecg_as_ppg)(n) for n, _ in w[:40]]
                + [delayed(noise_accept)(k, i) for k in KINDS for i in range(8)])
        W = par(delayed(wearable_record)(n) for n in names)
        A += [a for _, _, acc in W for a in acc]
        pd.DataFrame(A).to_csv(RESULTS / "gate_accept.csv", index=False, float_format="%.5g")
        pd.DataFrame(par(delayed(injection)(n, k) for n, k in w[100:140])).to_csv(RESULTS / "gate_injection.csv", index=False, float_format="%.5g")
        recs = {n: d for n, d, _ in W}
        vit = load_model(MODELS / "less_strict/calibrated_all.pt")
        S = par(delayed(stages)(s, recs, vit) for s in sorted({n.split("_")[0] for n in names}))
    pd.DataFrame([r for x in S for r in x]).to_csv(RESULTS / "gate_stages.csv", index=False, float_format="%.5g")
    report()


def report():
    a = pd.read_csv(RESULTS / "gate_accept.csv")
    show(a.groupby(["kind", "src"]).accept.agg(["count", "mean", "median"]), 3)
    i = pd.read_csv(RESULTS / "gate_injection.csv")
    e = i.filter(like="err_")
    print(f"\nnoise injection, {len(i)} windows; beats kept in noise {i.noise_kept.mean():.1%}, elsewhere {i.clean_kept.mean():.1%}")
    show(pd.DataFrame({"median |err|": e.abs().median(), "mean |err|": e.abs().mean(), "median err": e.median()}))
    s = pd.read_csv(RESULTS / "gate_stages.csv")
    s["abs"] = s.err.abs()
    ok = s.pivot_table(index="record", columns=["stage", "gate"], values="err").dropna().index
    for label, d in (("all recordings", s), ("recordings scored at every stage", s[s.record.isin(ok)])):
        g = d.groupby(["stage", "gate", "activity"], sort=False)
        print("\n" + label)
        show(pd.concat({"median |err|": g["abs"].median().unstack(), "median err": g.err.median().unstack(),
                        "n": g.err.count().unstack()}, axis=1))


if __name__ == "__main__":
    {"calibrate": calibrate, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "test"]()
