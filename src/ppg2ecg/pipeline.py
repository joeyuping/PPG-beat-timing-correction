"""PPG-only inference: PPG waveform or beat times -> ECG-like beat times, IBIs and HRV.

Waveform input (process_ppg) runs a validity gate first (ppg2ecg.quality): 8 s segments that do not look like a PPG
waveform (pure noise, a loose sensor, a flat or clipped signal) are rejected and their beats are treated like a
detection gap: excluded, and runs are split there. Beat-time input (correct_beat_times) takes an optional
``valid`` mask for the same purpose.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .detection import detect_ppg_peaks
from .hrv import hrv_metrics, neurokit_input
from .ibi import postprocess_ibi, times_from_ibi
from .quality import ppg_beat_quality

WINDOW_S = 300.0  # the model was trained on 300 s segments
MIN_RUN = 30      # contiguous runs shorter than this are not corrected and excluded from HRV
GAP_HI, GAP_LO = 1.6, 0.5  # an IBI above/below this multiple of the median IBI is a gap (missed/extra beat)


def split_runs(ppg_times_s: np.ndarray, min_run: int = MIN_RUN, gap_hi: float = GAP_HI,
               gap_lo: float = GAP_LO, valid: np.ndarray | None = None) -> np.ndarray:
    """Run id per beat: contiguous stretches without detection gaps, from PPG intervals only.

    A gap is an IBI > ``gap_hi`` x or < ``gap_lo`` x the median IBI (a missed or extra beat). ``valid``
    (optional, per beat): beats marked False (e.g. rejected by the validity gate) belong to no run and split the
    runs around them; the median IBI is taken over intervals between valid beats only.
    Beats in runs shorter than ``min_run`` get run id -1.
    """
    t = np.asarray(ppg_times_s, float)
    run_id = np.full(len(t), -1, dtype=int)
    if len(t) < 2:
        return run_id
    ok = np.ones(len(t), bool) if valid is None else np.asarray(valid, bool)
    ibi = np.diff(t) * 1000.0
    both = ok[1:] & ok[:-1]
    if not both.any():
        return run_id
    med = np.median(ibi[both])
    cut = (ibi > gap_hi * med) | (ibi < gap_lo * med) | ~both
    brk = np.flatnonzero(cut)
    bounds = np.r_[0, brk + 1, len(t)]
    k = 0
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if hi - lo >= min_run and ok[lo:hi].all():
            run_id[lo:hi] = k
            k += 1
    return run_id


@dataclass
class CorrectionResult:
    ppg_times_s: np.ndarray        # input PPG beat times
    deviation_ms: np.ndarray       # predicted dynamic deviation per beat (NaN outside usable runs)
    corrected_times_s: np.ndarray  # after learned correction (raw time outside usable runs)
    final_times_s: np.ndarray      # after correction + post-processing, per run (NaN outside runs)
    final_ibi_ms: np.ndarray       # final_ibi_ms[i] = interval between beats i and i+1; NaN across gaps
    run_id: np.ndarray             # contiguous run per beat, -1 = excluded (run too short, or invalid)
    valid: np.ndarray | None = None        # per beat: passed the waveform validity gate (None: no gate run)
    quality: pd.DataFrame | None = None    # per 8 s segment: gate features and decision (``ok``)

    def beats(self) -> pd.DataFrame:
        valid = np.ones(len(self.ppg_times_s), bool) if self.valid is None else self.valid
        return pd.DataFrame({
            "ppg_time_s": self.ppg_times_s,
            "valid": valid,
            "run_id": self.run_id,
            "predicted_deviation_ms": self.deviation_ms,
            "corrected_time_s": self.corrected_times_s,
            "final_time_s": self.final_times_s,
            "final_ibi_ms": np.r_[np.nan, self.final_ibi_ms],
        })

    def hrv(self) -> dict:
        """HR/HRV from within-run intervals only; no successive difference spans a gap."""
        return hrv_metrics(self.ppg_times_s[1:], self.final_ibi_ms)

    def neurokit(self) -> dict | None:
        """The corrected intervals in NeuroKit2's input format, ``{"RRI": ms, "RRI_Time": s}``, for any NeuroKit2 HRV
        function (``nk.hrv_time``, ``nk.hrv_frequency``, ``nk.hrv_nonlinear``, ``nk.hrv``)::

            res = correct_beat_times(model, ppg_times_s)
            nk.hrv_time(res.neurokit())

        Intervals outside usable runs are left out and the time stamps mark the gaps, so NeuroKit2 takes no
        successive difference across a gap. ``None`` if no interval is usable. Nonlinear indices were not validated.
        """
        return neurokit_input(self.ppg_times_s[1:], self.final_ibi_ms)

    def coverage(self) -> float:
        """Fraction of the recording (first to last PPG beat) covered by the corrected intervals."""
        span = (self.ppg_times_s[-1] - self.ppg_times_s[0]) * 1000.0 if len(self.ppg_times_s) > 1 else 0.0
        return float(np.nansum(self.final_ibi_ms) / span) if span > 0 else 0.0


def window_ids(ppg_times_s: np.ndarray, window_s: float = WINDOW_S) -> np.ndarray:
    """Window id per beat: the run cut into ~``window_s`` windows of equal duration."""
    t = np.asarray(ppg_times_s, float)
    if len(t) == 0:
        return np.zeros(0, int)
    n_win = max(1, int(round((t[-1] - t[0]) / window_s)))
    edges = np.linspace(t[0], t[-1], n_win + 1)
    return np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n_win - 1)


def predict_deviation_windowed(model, ppg_times_s: np.ndarray, window_s: float = WINDOW_S) -> np.ndarray:
    """Predict deviations in consecutive ~``window_s`` windows (matching the training segment length)."""
    t = np.asarray(ppg_times_s, float)
    win_id = window_ids(t, window_s)
    out = np.zeros(len(t))
    for w in np.unique(win_id):
        m = win_id == w
        if m.sum() >= 3:
            out[m] = model.predict_deviation(t[m])
    return out


def correct_beat_times(model, ppg_times_s: np.ndarray, post: str = "clean", window_s: float = WINDOW_S,
                       min_run: int = MIN_RUN, smooth: bool | None = None,
                       valid: np.ndarray | None = None) -> CorrectionResult:
    """Split at detection gaps, then per contiguous run: learned correction and IBI post-processing.

    ``valid`` (optional, per beat): beats marked False are excluded and split the runs (see :func:`split_runs`).

    ``post``: ``"clean"`` (artifact cleaning, the default), ``"median3"`` (cleaning + adaptive median-3) or
    ``"none"``. ``smooth`` is the older switch: ``True`` means ``"median3"``, ``False`` means ``"none"``.
    """
    if smooth is not None:
        post = "median3" if smooth else "none"
    t = np.asarray(ppg_times_s, float)
    n = len(t)
    run_id = split_runs(t, min_run, valid=valid)
    dev = np.full(n, np.nan)
    corr_t = t.copy()
    final_t = np.full(n, np.nan)
    final_ibi = np.full(max(n - 1, 0), np.nan)
    for r in np.unique(run_id[run_id >= 0]):
        idx = np.flatnonzero(run_id == r)
        tr = t[idx]
        d = predict_deviation_windowed(model, tr, window_s)
        c = tr - d / 1000.0
        ibi = np.diff(c) * 1000.0
        if len(ibi) >= 3:
            ibi = postprocess_ibi(ibi, post)
        dev[idx], corr_t[idx] = d, c
        final_t[idx] = times_from_ibi(c[0], ibi)
        final_ibi[idx[:-1]] = ibi
    return CorrectionResult(t, dev, corr_t, final_t, final_ibi, run_id,
                            valid=None if valid is None else np.asarray(valid, bool))


def process_ppg(model, ppg: np.ndarray, fs: float, post: str = "clean", polarity: str = "auto",
                smooth: bool | None = None, gate: bool = True, gate_rules: dict | None = None) -> CorrectionResult:
    """Detect systolic peaks in a raw PPG waveform and return ECG-like beat timing.

    ``polarity``: ``"auto"``, ``"as_recorded"`` (systolic peaks up) or ``"inverted"``; see
    :func:`ppg2ecg.detection.detect_ppg_peaks`. ``post`` and ``smooth``: see :func:`correct_beat_times`.
    ``gate`` (default on): run the waveform validity gate first and exclude beats in segments that are not PPG
    (:func:`ppg2ecg.quality.ppg_beat_quality`; ``gate_rules`` overrides its acceptance ranges). A recording
    shorter than one gate segment (8 s) has no valid beats.
    """
    x = np.asarray(ppg, float)
    peaks, pol = detect_ppg_peaks(x, fs, return_polarity=True, polarity=polarity)
    valid = quality = None
    if gate:
        valid, quality = ppg_beat_quality(-x if pol == "inverted" else x, fs, peaks, rules=gate_rules)
    res = correct_beat_times(model, peaks / fs, post=post, smooth=smooth, valid=valid)
    res.quality = quality
    return res
