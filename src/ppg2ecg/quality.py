"""Waveform validity gate: is this segment a PPG (or ECG) waveform at all? Run before anything else.

Per sliding segment (default 8 s, step 2 s), from the waveform and the detected peaks in that segment only:

PPG (band-passed 0.5-8 Hz, systolic peaks up)
    tmpl_corr    mean Pearson r of each beat (peak-aligned, -0.4..+0.6 x median IBI, resampled) with the segment's
                 median beat template                                     (consistent pulse shape)
    ac_peak      highest normalised autocorrelation at lags 0.3-2 s        (periodicity)
    hr_agree     |beat rate from peaks - rate from autocorrelation lag| / rate, allowing the lag to be half or
                 double the period (dicrotic notch)                          (peaks follow the periodicity)
    spec_conc    share of 0.5-8 Hz power within +-0.2 Hz of the beat-rate fundamental and its 2nd/3rd harmonic
    harm_ratio   power at 2nd + 3rd harmonic / power at the fundamental: an asymmetric pulse has harmonics, a
                 narrow-band oscillation at a heart-rate frequency does not
    duty         median pulse width at half prominence / IBI: a pressure pulse is broad (~0.3-0.5), a QRS or a
                 motion transient narrow
    (skewness, Elgendi's PPG index, was tried and dropped: its sign depends on sensor type and polarity; on the
    wearable reflectance PPG the correctly oriented pulse is negatively skewed)
    clip_frac    share of raw samples at the segment's min or max value (saturation / flat line)
    ibi_cv       coefficient of variation of the peak intervals
ECG (band-passed 5-30 Hz around R peaks)
    tmpl_corr    QRS (+-60 ms) template correlation
    kurt         kurtosis of the band-passed segment (QRS spikes: high)
    ac_peak, hr_agree, clip_frac as above

A segment is valid if every feature lies inside the acceptance range (calibrated on clean VitalDB recordings, see
benchmarks/gate.py) and so did the previous segment. A beat is
valid if the first segment covering it is valid, so each beat is decided at most seg_s after it: causal, with a
fixed latency of seg_s. Entry points: ppg_beat_quality / ecg_beat_quality; ppg2ecg.pipeline.process_ppg runs the
PPG gate before beat correction by default (gate=True).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.signal import peak_widths
from scipy.stats import kurtosis

from .detection import bandpass, fill_nans

# Acceptance ranges (lo, hi), calibrated on 40 clean VitalDB windows with the previous-segment confirmation; tests on
# other patients, wearable recordings, synthetic noise and non-PPG signals: benchmarks/gate.py
PPG_RULES = {"tmpl_corr": (0.728, None), "ac_peak": (0.268, None), "hr_agree": (None, 0.335),
             "spec_conc": (0.219, None), "harm_ratio": (0.020, None), "duty": (0.15, None), "clip_frac": (None, 0.070),
             "ibi_cv": (None, 0.324)}
ECG_RULES = {"tmpl_corr": (0.90, None), "kurt": (3.0, None), "ac_peak": (0.30, None), "hr_agree": (None, 0.15),
             "clip_frac": (None, 0.05)}


def _segments(n, fs, seg_s, step_s):
    L, S = int(seg_s * fs), int(step_s * fs)
    return [(s, s + L) for s in range(0, max(n - L, 0) + 1, S)]


def _autocorr(y, fs, lo=0.3, hi=2.0):
    y = y - y.mean()
    n = len(y)
    f = np.fft.rfft(y, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / (ac[0] + 1e-12)
    a, b = int(lo * fs), min(int(hi * fs), n - 1)
    if b <= a:
        return np.nan, np.nan
    k = a + int(np.argmax(ac[a:b]))
    return float(ac[k]), k / fs


def _spectrum(y, fs, f0):
    """(share of 0.5-8 Hz power at f0 and 2 f0, 3 f0; harmonic / fundamental power ratio)."""
    if not np.isfinite(f0) or f0 <= 0:
        return np.nan, np.nan
    P = np.abs(np.fft.rfft((y - y.mean()) * np.hanning(len(y)))) ** 2
    f = np.fft.rfftfreq(len(y), 1 / fs)
    band = (f >= 0.5) & (f <= 8)
    at = {h: band & (np.abs(f - h * f0) <= 0.2) for h in (1, 2, 3)}
    near = at[1] | at[2] | at[3]
    return (float(P[near].sum() / (P[band].sum() + 1e-12)),
            float((P[at[2]].sum() + P[at[3]].sum()) / (P[at[1]].sum() + 1e-12)))


def _rate_agree(rate_pk, lag):
    if not (np.isfinite(rate_pk) and lag):
        return np.nan
    return float(min(abs(rate_pk - k / lag) / rate_pk for k in (0.5, 1.0, 2.0)))


def _tmpl_corr(y, peaks, lo, hi):
    W = [y[p - lo: p + hi] for p in peaks if p - lo >= 0 and p + hi <= len(y)]
    if len(W) < 4:
        return np.nan
    W = np.array(W)
    t = np.median(W, axis=0)
    Wc, tc = W - W.mean(1, keepdims=True), t - t.mean()
    r = (Wc @ tc) / (np.linalg.norm(Wc, axis=1) * np.linalg.norm(tc) + 1e-12)
    return float(np.mean(r))


def ppg_sqi(ppg, fs, peaks, seg_s=8.0, step_s=2.0) -> pd.DataFrame:
    """Per-segment PPG validity features. ``peaks``: systolic peak indices on the whole recording."""
    raw = fill_nans(np.asarray(ppg, float))
    y = bandpass(raw, 0.5, 8.0, fs)
    peaks = np.asarray(peaks, int)
    rows = []
    for s, e in _segments(len(y), fs, seg_s, step_s):
        ys, pk = y[s:e], peaks[(peaks >= s) & (peaks < e)] - s
        row = {"start": s, "end": e, "n_peaks": len(pk)}
        acp, lag = _autocorr(ys, fs)
        row["ac_peak"] = acp
        ibi = np.diff(pk) / fs
        rate_pk = 1 / np.median(ibi) if len(ibi) else np.nan
        row["hr_agree"] = _rate_agree(rate_pk, lag)
        row["spec_conc"], row["harm_ratio"] = _spectrum(ys, fs, rate_pk)
        if len(pk) >= 3:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = peak_widths(ys, pk, rel_height=0.5)[0]
            row["duty"] = float(np.median(w) / np.median(np.diff(pk)))
        else:
            row["duty"] = np.nan
        row["ibi_cv"] = float(np.std(ibi) / np.mean(ibi)) if len(ibi) > 2 else np.nan
        if len(ibi):
            m = np.median(ibi) * fs
            row["tmpl_corr"] = _tmpl_corr(ys, pk, int(0.4 * m), int(0.6 * m))
        else:
            row["tmpl_corr"] = np.nan
        r = raw[s:e]
        row["clip_frac"] = float(np.mean((r >= r.max()) | (r <= r.min()))) if np.ptp(r) > 0 else 1.0
        rows.append(row)
    return pd.DataFrame(rows)


def ecg_sqi(ecg, fs, rpeaks, seg_s=8.0, step_s=2.0) -> pd.DataFrame:
    raw = fill_nans(np.asarray(ecg, float))
    y = bandpass(raw, 5.0, 30.0, fs)
    rpeaks = np.asarray(rpeaks, int)
    rows = []
    for s, e in _segments(len(y), fs, seg_s, step_s):
        ys, pk = y[s:e], rpeaks[(rpeaks >= s) & (rpeaks < e)] - s
        row = {"start": s, "end": e, "n_peaks": len(pk), "kurt": float(kurtosis(ys))}
        env = bandpass(np.abs(ys), 0.5, 8.0, fs) if len(ys) > 3 * fs else ys
        acp, lag = _autocorr(env, fs)
        row["ac_peak"] = acp
        ibi = np.diff(pk) / fs
        rate_pk = 1 / np.median(ibi) if len(ibi) else np.nan
        row["hr_agree"] = _rate_agree(rate_pk, lag)
        row["tmpl_corr"] = _tmpl_corr(ys, pk, int(0.06 * fs), int(0.06 * fs))
        r = raw[s:e]
        row["clip_frac"] = float(np.mean((r >= r.max()) | (r <= r.min()))) if np.ptp(r) > 0 else 1.0
        rows.append(row)
    return pd.DataFrame(rows)


def valid_segments(sqi: pd.DataFrame, rules: dict, confirm: bool = True) -> np.ndarray:
    """Segments passing every rule; with ``confirm`` (default) the previous segment must pass too (causal
    persistence: isolated noise segments that happen to look periodic are rejected; costs 1-3 % of clean data)."""
    ok = np.ones(len(sqi), bool)
    for k, (lo, hi) in rules.items():
        v = sqi[k].to_numpy(float)
        good = np.isfinite(v)
        if lo is not None:
            good &= v >= lo
        if hi is not None:
            good &= v <= hi
        ok &= good
    if confirm:
        ok = ok & np.r_[False, ok[:-1]]
    return ok


def beat_validity(peaks, sqi: pd.DataFrame, ok: np.ndarray) -> np.ndarray:
    """Per peak: valid if the first segment that fully covers it (decided seg_s after its start) is valid.
    Peaks not covered by any segment (recording shorter than seg_s, or the last < step_s) are invalid."""
    peaks = np.asarray(peaks, int)
    out = np.zeros(len(peaks), bool)
    if len(sqi) == 0 or len(peaks) == 0:
        return out
    starts, ends = sqi.start.to_numpy(), sqi.end.to_numpy()      # both increasing
    j = np.searchsorted(ends, peaks, side="right")                 # first segment ending after the peak
    has = j < len(ends)
    has[has] &= starts[j[has]] <= peaks[has]
    out[has] = np.asarray(ok, bool)[j[has]]
    return out


def ppg_beat_quality(ppg, fs, peaks, rules: dict | None = None, seg_s=8.0, step_s=2.0, confirm=True):
    """Validity gate for PPG beats: ``(valid per peak, per-segment features with an ``ok`` column)``.

    ``ppg`` must be oriented with systolic peaks up (flip it if the peaks were detected on the inverted signal).
    """
    sqi = ppg_sqi(ppg, fs, peaks, seg_s, step_s)
    ok = valid_segments(sqi, PPG_RULES if rules is None else rules, confirm) if len(sqi) else np.zeros(0, bool)
    return beat_validity(peaks, sqi, ok), sqi.assign(ok=ok)


def ecg_beat_quality(ecg, fs, rpeaks, rules: dict | None = None, seg_s=8.0, step_s=2.0, confirm=True):
    """Validity gate for ECG R peaks: ``(valid per peak, per-segment features with an ``ok`` column)``."""
    sqi = ecg_sqi(ecg, fs, rpeaks, seg_s, step_s)
    ok = valid_segments(sqi, ECG_RULES if rules is None else rules, confirm) if len(sqi) else np.zeros(0, bool)
    return beat_validity(rpeaks, sqi, ok), sqi.assign(ok=ok)
