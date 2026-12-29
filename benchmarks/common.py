"""Shared settings, data access, training and scoring for the experiments of the paper.

Environment variables (all optional):
    PPG2ECG_STRICT       strict VitalDB cohort          (default data/strict_clean427)
    PPG2ECG_LESS_STRICT  less strict VitalDB cohort     (default data/less_strict)
    PPG2ECG_PTT          PhysioNet Pulse Transit Time PPG dataset (default data/pulse_transit_time_ppg)
    PPG2ECG_DALIA        PPG-DaLiA, folder PPG_FieldStudy (default data/PPG_FieldStudy)
    PPG2ECG_RESULTS      where results and cached models go (default results)
    PPG2ECG_JOBS         parallel workers (default: half the cores)
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("PPG2ECG_ONE_PER_SUBJECT", "1")      # one window per VitalDB patient, as in the paper

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.model_selection import GroupKFold

from ppg2ecg.calibrated import CalibratedLinearModel
from ppg2ecg.cnn import CNNDeviationModel
from ppg2ecg.dataset import Segment, build_table, load_cohort, load_segment
from ppg2ecg.detection import bandpass, detect_ecg_r, detect_ppg_peaks, fill_nans, match_ppg_to_ecg
from ppg2ecg.evaluation import case_folds
from ppg2ecg.features import ALL_FEATURES
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.ibi import clean_ibi_nan
from ppg2ecg.model import DeviationModel, load_model
from ppg2ecg.pipeline import MIN_RUN, correct_beat_times, split_runs

STRICT = Path(os.environ.get("PPG2ECG_STRICT", "data/strict_clean427"))
LESS = Path(os.environ.get("PPG2ECG_LESS_STRICT", "data/less_strict"))
PTT = Path(os.environ.get("PPG2ECG_PTT", "data/pulse_transit_time_ppg"))
DALIA = Path(os.environ.get("PPG2ECG_DALIA", "data/PPG_FieldStudy"))
RESULTS = Path(os.environ.get("PPG2ECG_RESULTS", "results"))
MODELS = RESULTS / "models"                                # cached trained models (git-ignored)
JOBS = int(os.environ.get("PPG2ECG_JOBS", max(1, (os.cpu_count() or 2) // 2)))
SEED, THREADS = 42, 8
ZERO = DeviationModel("zero")                              # predicts no correction
METRICS = ("rmssd_ms", "sdnn_ms", "mean_hr_bpm")
PTT_CHANNEL, PTT_EXCLUDE = "pleth_2", {"s13_walk"}         # distal channel; the dataset flags the ECG of s13_walk


# ------------------------------------------------------------------------------------------------------- models
def make(kind: str, threads: int = THREADS, **kw):
    if kind == "calibrated":
        return CalibratedLinearModel(seed=SEED, threads=threads, **kw)
    if kind == "cnn":
        return CNNDeviationModel(seed=SEED, threads=threads, **kw)
    if kind == "random_forest":
        return DeviationModel("random_forest", n_estimators=100)          # 5 features
    if kind == "hgb21":
        return DeviationModel("hgb", features=ALL_FEATURES)               # the BSN 2026 model
    raise ValueError(kind)


def fitted(name: str, kind: str, table: pd.DataFrame, **kw):
    """``make(kind).fit(table)``, cached as models/<name>."""
    path = MODELS / f"{name}{'.pt' if kind in ('calibrated', 'cnn') else '.joblib'}"
    if path.exists():
        return load_model(path)
    m = make(kind, **kw).fit(table)
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(path)
    return m


def strict_table() -> pd.DataFrame:
    return build_table(load_cohort(STRICT))


def strict_fold_models(table, folds, k, tag="fs500", kinds=("calibrated", "cnn", "random_forest")) -> dict:
    """Models trained on every strict-cohort fold except ``k``."""
    return {kind: fitted(f"strict/{tag}/{kind}_f{k}", kind, table[folds != k]) for kind in kinds}


def paper_folds(cohort, names):
    """The paper's fold of each window (cohorts/folds.csv), or None if a window is not listed there. GroupKFold deals out equal
    groups differently in different scikit-learn versions, so recomputed folds would not match the paper."""
    f = pd.read_csv(Path(__file__).resolve().parents[1] / "cohorts" / "folds.csv").query("cohort == @cohort").set_index("window").fold
    k = f.reindex(names)
    return None if k.isna().any() else k.to_numpy(int)


def strict_folds(table) -> np.ndarray:
    """Fold per beat of the strict cohort's table."""
    k = paper_folds("strict", table.case)
    return case_folds(table, 5) if k is None else k


def less_strict_folds(segs) -> np.ndarray:
    k = paper_folds("less_strict", [s.name for s in segs])
    if k is not None:
        return k
    folds = np.zeros(len(segs), int)
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        folds[te] = k
    return folds


def runs_table(segs) -> pd.DataFrame:
    """Training rows from recordings with gaps: contiguous PPG runs, cut again wherever the ECG interval is flagged as
    an artifact, at least MIN_RUN beats each."""
    parts = []
    for seg in segs:
        tp, te = seg.ppg_times_s, seg.ecg_times_s
        run_id = split_runs(tp, MIN_RUN)
        for r in np.unique(run_id[run_id >= 0]):
            idx = np.flatnonzero(run_id == r)
            ok = clean_ibi_nan(np.diff(te[idx]) * 1000.0)[1]
            bounds = np.r_[0, np.flatnonzero(~ok) + 1, len(idx)]
            for k, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
                sub = idx[lo:hi]
                if len(sub) < MIN_RUN:
                    continue
                delay = (tp[sub] - te[sub]) * 1000.0
                parts.append(pd.DataFrame({"case": f"{seg.name}_r{r}_{k}", "beat_index": np.arange(len(sub)),
                                           "ecg_time_s": te[sub], "ppg_time_s": tp[sub],
                                           "deviation_ms": delay - np.median(delay)}))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------------------------- PPG-only polarity
def polarity(ppg, fs) -> str:
    """Orientation in which the band-passed PPG is positively skewed (sharp systolic peaks up)."""
    y = bandpass(ppg, 0.5, 8.0, fs)
    return "as_recorded" if skew(y[np.isfinite(y)]) > 0 else "inverted"


def upright(ppg, fs) -> np.ndarray:
    x = np.nan_to_num(ppg, nan=float(np.nanmedian(ppg)))
    return x if polarity(x, fs) == "as_recorded" else -x


# ------------------------------------------------------------------------------------------- normal-to-normal ECG
def nn_edit(ibi, tol=0.20, tol_lo=0.10, nsig=4.0, k=11, k_scale=91) -> np.ndarray:
    """NaN for intervals outside 300-2000 ms, > tol from the centred k-interval median, or > tol_lo from it and > nsig
    robust local SDs (scale from the surrounding k_scale intervals)."""
    x = np.asarray(ibi, float).copy()
    ok = np.isfinite(x) & (x >= 300) & (x <= 2000)
    med = pd.Series(np.where(ok, x, np.nan)).rolling(k, center=True, min_periods=3).median().to_numpy()
    dev = np.abs(x - med)
    s = 1.4826 * pd.Series(np.where(ok, dev, np.nan)).rolling(k_scale, center=True, min_periods=11).median().to_numpy()
    with np.errstate(invalid="ignore"):
        bad = ~ok | (dev > tol * med) | ((dev > tol_lo * med) & (dev > nsig * s))
    x[bad] = np.nan
    return x


def qrs_corr(ecg, R, fs, half=0.06) -> np.ndarray:
    """Pearson r of each beat's QRS (5-30 Hz, +-half s) with the window's median QRS template."""
    y = bandpass(fill_nans(np.asarray(ecg, float)), 5.0, 30.0, fs)
    h = int(half * fs)
    ok = (R - h >= 0) & (R + h < len(y))
    W = np.array([y[r - h: r + h] for r in R[ok]])
    r = np.full(len(R), np.nan)
    if len(W) < 10:
        return r
    t = np.median(W, axis=0)
    Wc, tc = W - W.mean(1, keepdims=True), t - t.mean()
    r[ok] = (Wc @ tc) / (np.linalg.norm(Wc, axis=1) * np.linalg.norm(tc) + 1e-12)
    return r


def less_strict_detections(name) -> tuple:
    """(fs, R peaks, PPG peaks, QRS correlation) detected on the raw waveforms of a less strict window; cached."""
    f = MODELS / "detections" / f"{name}.npz"
    if f.exists():
        z = np.load(f)
        return float(z["fs"]), z["R"], z["P"], z["C"]
    s = load_segment(LESS / f"{name}.npz", load_waveforms=True)
    ppg = np.nan_to_num(s.ppg, nan=float(np.nanmedian(s.ppg)))
    R = detect_ecg_r(s.ecg, s.fs)
    P = detect_ppg_peaks(ppg, s.fs, polarity=polarity(ppg, s.fs))
    C = qrs_corr(s.ecg, R, s.fs)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, fs=s.fs, R=R, P=P, C=C)
    return s.fs, R, P, C


# ------------------------------------------------------------------------------------------- end-to-end scoring
def hrv(times, ibi) -> dict:
    h = hrv_metrics(times, ibi, frequency=False)
    return {m: h.get(m, np.nan) for m in METRICS}


def errors(got: dict, ref: dict) -> dict:
    return {f"err_{m}": got[m] - ref[m] for m in METRICS}


def e2e_rows(info: dict, peaks, r_peaks, fs, models: dict) -> list[dict]:
    """All detected PPG peaks -> gap splitting -> correction -> post-processing -> HRV, against the annotated R peaks
    (intervals flagged by the artifact cleaner removed). ``models``: label -> (model, post-processing)."""
    ref = hrv(r_peaks[1:] / fs, clean_ibi_nan(np.diff(r_peaks / fs) * 1000.0)[0])
    return [{**info, "stage": k, **{f"ecg_{m}": ref[m] for m in METRICS},
             **errors(correct_beat_times(m, peaks / fs, post=post).hrv(), ref)} for k, (m, post) in models.items()]


BASELINES = {"raw_ppg": (ZERO, "none"), "clean_only": (ZERO, "clean"), "median3_only": (ZERO, "median3")}


# --------------------------------------------------------------------------------------------- wearable (PTT) data
def ptt_records() -> dict:
    """{record: fs, R (annotated R peaks), peaks (PPG systolic peaks), seg (paired beats)}. The reflectance signal falls
    as blood volume rises, so every record is inverted."""
    import wfdb

    out = {}
    for rec in [r for r in (PTT / "RECORDS").read_text().split() if r not in PTT_EXCLUDE]:
        r = wfdb.rdrecord(str(PTT / rec))
        fs = float(r.fs)
        R = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
        pk = detect_ppg_peaks(r.p_signal[:, r.sig_name.index(PTT_CHANNEL)], fs, polarity="inverted")
        pairs = match_ppg_to_ecg(R, pk, fs)
        out[rec] = {"fs": fs, "R": R, "peaks": pk,
                    "seg": Segment(name=rec, fs=fs, ecg_r_idx=pairs[:, 0], ppg_peak_idx=pairs[:, 1])}
    return out


def show(df, nd=2):
    with pd.option_context("display.width", 240, "display.max_columns", 40, "display.max_rows", 200,
                           "display.float_format", ("{:." + str(nd) + "f}").format):
        print(df.to_string(), flush=True)
