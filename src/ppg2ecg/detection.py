"""ECG R-peak and PPG systolic-peak detection."""
from __future__ import annotations

import numpy as np
from scipy import signal


def fill_nans(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if np.isfinite(x).all():
        return x
    idx = np.arange(len(x))
    good = np.isfinite(x)
    if good.sum() < 2:
        return np.zeros_like(x)
    y = x.copy()
    y[~good] = np.interp(idx[~good], idx[good], x[good])
    return y


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if mad > 1e-12 else np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-12:
        scale = 1.0
    return (x - med) / scale


def bandpass(x: np.ndarray, lo: float, hi: float, fs: float, order: int = 3) -> np.ndarray:
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, fill_nans(x))


def detect_ecg_r(ecg: np.ndarray, fs: float) -> np.ndarray:
    """ECG R peaks: NeuroKit2 ``ecg_clean`` + ``ecg_peaks`` with a 300 ms de-duplication pass."""
    import neurokit2 as nk

    raw = fill_nans(ecg)
    try:
        clean = nk.ecg_clean(raw, sampling_rate=fs, method="neurokit")
        _signals, info = nk.ecg_peaks(clean, sampling_rate=fs, method="neurokit", correct_artifacts=False)
        peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=int)
    except Exception:
        return np.array([], dtype=int)
    peaks = peaks[(peaks >= 0) & (peaks < len(raw))]
    if len(peaks) <= 1:
        return peaks
    keep = [int(peaks[0])]
    min_sep = int(0.30 * fs)
    clean_z = robust_z(clean)
    for p in peaks[1:]:
        if p - keep[-1] >= min_sep:
            keep.append(int(p))
        elif abs(clean_z[p]) > abs(clean_z[keep[-1]]):
            keep[-1] = int(p)
    return np.array(keep, dtype=int)


def ppg_peak_candidates(ppg: np.ndarray, fs: float) -> list[tuple[np.ndarray, str, float]]:
    """Systolic-peak trains for both PPG polarities: ``[(peaks, polarity, score), ...]``.

    Band-pass 0.5-8 Hz, robust z-score, then ``scipy.signal.find_peaks`` with
    prominence/distance/width constraints; score = ``n_peaks + 0.25 * median_prominence``.
    """
    ybase = bandpass(ppg, 0.5, 8.0, fs, order=3)
    out = []
    for sign, name in ((1.0, "as_recorded"), (-1.0, "inverted")):
        y = robust_z(sign * ybase)
        prom = max(0.45, float(np.nanpercentile(np.abs(y), 75)) * 0.35)
        peaks, props = signal.find_peaks(
            y, distance=int(0.35 * fs), prominence=prom, width=(int(0.04 * fs), int(0.80 * fs))
        )
        prominences = props.get("prominences", np.array([], dtype=float))
        score = len(peaks) + 0.25 * float(np.nanmedian(prominences)) if len(peaks) else -1e9
        out.append((peaks.astype(int), name, float(score)))
    return out


def detect_ppg_peaks(ppg: np.ndarray, fs: float, return_polarity: bool = False, polarity: str = "auto"):
    """PPG systolic peaks from PPG only (no ECG).

    ``polarity="auto"`` takes the higher-scoring orientation of
    :func:`ppg_peak_candidates`; this can pick the trough train on inverted
    signals whose pulses are nearly symmetric. If the sensor's orientation is
    known, pass ``"as_recorded"`` (systolic peaks point up) or ``"inverted"``.
    """
    cands = ppg_peak_candidates(ppg, fs)
    if polarity == "auto":
        peaks, pol, _ = max(cands, key=lambda c: c[2])
    else:
        peaks, pol, _ = next(c for c in cands if c[1] == polarity)
    return (peaks, pol) if return_polarity else peaks
