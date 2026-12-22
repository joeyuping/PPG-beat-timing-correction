"""ECG R-peak and PPG systolic-peak detection, and ECG->PPG beat matching."""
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


def match_ppg_to_ecg(ecg_peaks: np.ndarray, ppg_peaks: np.ndarray, fs: float,
                     min_delay_s: float = 0.10, max_delay_s: float = 0.55) -> np.ndarray:
    """Pair each PPG peak with the preceding ECG R peak if the delay is plausible.

    Returns an ``(n, 2)`` int array of ``(ecg_idx, ppg_idx)``; each ECG beat is
    used at most once (earliest PPG peak wins).
    """
    if len(ecg_peaks) == 0 or len(ppg_peaks) == 0:
        return np.empty((0, 2), dtype=int)
    pairs = []
    j = 0
    for pp in ppg_peaks:
        while j + 1 < len(ecg_peaks) and ecg_peaks[j + 1] < pp:
            j += 1
        dt = (pp - ecg_peaks[j]) / fs
        if min_delay_s <= dt <= max_delay_s:
            pairs.append((ecg_peaks[j], pp))
    out, seen = [], set()
    for ep, pp in pairs:
        if ep not in seen:
            out.append((ep, pp))
            seen.add(ep)
    return np.array(out, dtype=int).reshape(-1, 2)


def exact_match_ppg_to_ecg(ecg_peaks: np.ndarray, ppg_peaks: np.ndarray, fs: float,
                           min_pairs: int = 60, max_unmatched: int = 2) -> np.ndarray:
    """Strict one-to-one matching used for the clean training cohort.

    Every ECG and PPG detection inside the matched span must participate in the
    match; at most ``max_unmatched`` unused detections per signal are allowed and
    only outside the span (segment boundaries). Returns an empty array otherwise.
    """
    empty = np.empty((0, 2), dtype=int)
    if len(ecg_peaks) == 0 or len(ppg_peaks) == 0:
        return empty
    pairs = match_ppg_to_ecg(ecg_peaks, ppg_peaks, fs)
    if len(pairs) < min_pairs:
        return empty
    if len(np.unique(pairs[:, 0])) != len(pairs) or len(np.unique(pairs[:, 1])) != len(pairs):
        return empty
    used_ecg = set(map(int, pairs[:, 0]))
    used_ppg = set(map(int, pairs[:, 1]))
    unused_ecg = [int(x) for x in ecg_peaks if int(x) not in used_ecg]
    unused_ppg = [int(x) for x in ppg_peaks if int(x) not in used_ppg]
    if len(unused_ecg) > max_unmatched or len(unused_ppg) > max_unmatched:
        return empty
    first = int(min(pairs[0, 0], pairs[0, 1]))
    last = int(max(pairs[-1, 0], pairs[-1, 1]))
    if any(first <= x <= last for x in unused_ecg + unused_ppg):
        return empty
    return pairs
