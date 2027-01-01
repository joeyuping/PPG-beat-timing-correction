"""PPG only -> corrected beat times and HRV."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from .detection import detect_ppg_peaks, fill_nans
from .hrv import hrv_metrics
from .quality import ppg_beat_quality
from .shape import LANDMARKS, edit_intervals, polarity, pulse_landmarks, pulse_train

WINDOW_S = 300.0                                                 # the models were trained on five-minute recordings


@dataclass
class Result:
    """Corrected intervals; one row of :attr:`beats` per pulse that was kept."""
    beats: pd.DataFrame            # time_s, deviation_ms, ibi_ms (corrected interval since the previous pulse; NaN: not used)
    raw_beats: int                 # number of detected pulses
    quality: pd.DataFrame | None = field(default=None, repr=False)

    def hrv(self) -> dict:
        """HR and HRV of the corrected intervals, by NeuroKit2. No difference spans a gap."""
        return hrv_metrics(*self._series("ibi_ms"))

    def prv(self) -> dict:
        """The same without the correction."""
        return hrv_metrics(*self._series("raw_ibi_ms"))

    def _series(self, col):
        x = self.beats[col].to_numpy(float)
        fill = np.nanmedian(x) if np.isfinite(x).any() else 0.0
        return np.cumsum(np.where(np.isfinite(x), x, fill)) / 1000, x

    def coverage(self) -> float:
        """Share of the recording that the corrected intervals cover."""
        t = self.beats.time_s.to_numpy()
        return float(np.nansum(self.beats.ibi_ms) / 1000 / (t[-1] - t[0])) if len(t) > 1 else 0.0


def _windows(t_s, window_s):
    n = max(1, int(round((t_s[-1] - t_s[0]) / window_s))) if len(t_s) else 0
    edges = np.linspace(t_s[0], t_s[-1], n + 1) if n else []
    return np.clip(np.searchsorted(edges, t_s, side="right") - 1, 0, n - 1) if n else np.zeros(0, int)


def _correct(model, t_s, landmarks, valid, window_s, timing_point="peak"):
    parts, w = [], _windows(t_s, window_s)
    for k in np.unique(w):
        m = w == k
        p = pulse_train(t_s[m], {a: v[m] for a, v in landmarks.items()}, valid[m], timing_point=timing_point)
        if p is None:
            continue
        c = p.continuous_s * 1000
        d = model.predict(p) if model is not None else np.zeros(len(c))
        ibi, raw = (edit_intervals(np.where(p.ok, np.diff(x), np.nan)) for x in (c - d, c))
        parts.append(pd.DataFrame({"time_s": p.times_s, "deviation_ms": d, "ibi_ms": np.r_[np.nan, ibi], "raw_ibi_ms": np.r_[np.nan, raw]}))
    cols = ["time_s", "deviation_ms", "ibi_ms", "raw_ibi_ms"]
    return Result(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols, dtype=float), len(t_s))


def correct_ppg(model, ppg, fs: float, ppg_polarity: str = "auto", gate: bool = False, window_s: float = WINDOW_S,
                timing_point: str | None = None) -> Result:
    """Correct a PPG waveform. Pulses are timed at the point that the model was trained on (without a model, at the peak),
    unless ``timing_point`` says otherwise: "peak", "half", "slope" (steepest upstroke, better on wearables) or "foot".

    ``ppg_polarity``: ``"auto"`` (from the waveform's skewness), ``"as_recorded"`` (systolic peaks up) or ``"inverted"``; set
    it if known. ``gate``: also reject pulses in 8-s segments that do not look like a PPG (use it for wrist and motion data).
    Signals below 250 Hz are interpolated first.
    """
    x = fill_nans(np.asarray(ppg, float))
    if fs < 250:
        up = int(np.ceil(500 / fs))
        x, fs = resample_poly(x, up, 1), fs * up
    pol = polarity(x, fs) if ppg_polarity == "auto" else ppg_polarity
    peaks = detect_ppg_peaks(x, fs, polarity=pol)
    L = pulse_landmarks(x, peaks, fs, pol == "inverted")
    valid, quality = np.isfinite(L["slope"]), None
    if gate:
        v, quality = ppg_beat_quality(-x if pol == "inverted" else x, fs, peaks)
        valid &= np.asarray(v, bool)
    res = _correct(model, peaks / fs, L, valid, window_s, timing_point or getattr(model, "timing_point", "peak"))
    res.quality = quality
    return res


def correct_beats(model, times_s, valid=None, window_s: float = WINDOW_S) -> Result:
    """Correct pulse times when there is no waveform. Needs a model trained on intervals only."""
    if model is not None and model.shape:
        raise ValueError("this model needs the PPG waveform; use calibrated_intervals or cnn_intervals for pulse times")
    t = np.asarray(times_s, float)
    nan = {k: np.full(len(t), np.nan) for k in LANDMARKS}
    return _correct(model, t, nan, np.ones(len(t), bool) if valid is None else np.asarray(valid, bool), window_s)
