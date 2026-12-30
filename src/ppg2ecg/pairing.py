"""Reference beats from the ECG, and the pairing of each pulse with the heartbeat that caused it.

The delay between a heartbeat and its pulse in a recording can exceed half a cardiac cycle: on the patient monitors of
VitalDB the PPG lags the ECG by a median of 0.79 s. Pairing each pulse with the closest preceding R peak then often picks
the next heartbeat. Here one delay is estimated per recording, and pulses are paired one to one around it.
Used for training and scoring only; the correction itself never needs an ECG.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

# where the delays of clearly decidable VitalDB recordings lie: (centre s, spread s, weight)
VITALDB_DELAYS = ((0.78, 0.06, 0.88), (1.07, 0.05, 0.08), (0.35, 0.08, 0.04))


def nearest(times: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Index of the entry of sorted ``times`` nearest to each ``t``."""
    j = np.clip(np.searchsorted(times, t), 1, len(times) - 1)
    return np.where(np.abs(times[j - 1] - t) < np.abs(times[j] - t), j - 1, j)


def subsample_peak(y: np.ndarray, i) -> np.ndarray:
    """Position of the maximum near sample ``i``, by a parabola through three samples."""
    i = np.clip(i, 1, len(y) - 2)
    a, b, c = y[i - 1], y[i], y[i + 1]
    d = a - 2 * b + c
    flat = np.abs(d) <= 1e-12
    return i + np.where(flat, 0, np.clip(0.5 * (a - c) / np.where(flat, 1, d), -0.5, 0.5))


def match_beats(r_s: np.ndarray, p_s: np.ndarray, delay_s: float, tol_s: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one index pairs ``(i, j)`` with ``|p_s[j] - r_s[i] - delay_s| < tol_s``; the closer R peak wins."""
    j = nearest(p_s, r_s + delay_s)
    e = np.abs(p_s[j] - r_s - delay_s)
    i = np.flatnonzero(e < tol_s)
    j, e = j[i], e[i]
    if len(i) == 0:
        return i, j
    order = np.lexsort((e, j))
    keep = np.zeros(len(j), bool)
    keep[order[np.r_[True, np.diff(j[order]) > 0]]] = True
    return i[keep], j[keep]


def _delay_evidence(r_s, p_s, delay_s):
    """(refined delay, matched share, spread of interval differences in ms, correlation of the intervals) at one delay."""
    i, j = match_beats(r_s, p_s, delay_s)
    if len(i) < 40:
        return None
    delay_s = np.median(p_s[j] - r_s[i])
    i, j = match_beats(r_s, p_s, delay_s)
    both = (np.diff(i) == 1) & (np.diff(j) == 1)
    if both.sum() < 30:
        return None
    x, y = np.diff(r_s[i])[both] * 1000, np.diff(p_s[j])[both] * 1000

    def fast(v):
        return np.clip(v - pd.Series(v).rolling(11, center=True, min_periods=3).median().to_numpy(), -250, 250)

    a, b = fast(x), fast(y)
    r = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.0
    return delay_s, len(i) / len(r_s), 1.4826 * np.median(np.abs(y - x - np.median(y - x))) + 0.5, np.nan_to_num(r)


def estimate_delay(r_s: np.ndarray, p_s: np.ndarray, expected=VITALDB_DELAYS, n_eff: float = 12) -> tuple[float, float, float]:
    """The heartbeat-to-pulse delay of a recording: ``(delay s, interval correlation, margin over the next best)``.

    Every constant delay from 0.05 to 1.45 s is tried. A delay scores by how well PPG and ECG intervals agree, how steady
    it is, how many beats it matches, and how it fits ``expected`` (delays typical of the device; ``None``: no preference).
    """
    found = {}
    for d0 in np.arange(0.05, 1.45, 0.04):
        q = _delay_evidence(r_s, p_s, d0)
        if q is not None:
            found[round(q[0] / 0.06)] = q
    if not found:
        return np.nan, np.nan, np.nan
    c = np.array(list(found.values()))
    prior = 1.0 if expected is None else sum(w * np.exp(-0.5 * ((c[:, 0] - m) / s) ** 2) / s for m, s, w in expected) + 1e-3
    score = np.log(prior) + n_eff * (np.arctanh(np.clip(c[:, 3], -0.98, 0.98)) - np.log(c[:, 2])) + 40 * np.log(c[:, 1])
    order = np.argsort(-score)
    best = c[order[0]]
    other = [k for k in order[1:] if abs(c[k, 0] - best[0]) > 0.2]
    return best[0], best[3], (score[order[0]] - score[other[0]] if other else np.inf)


def delay_in_range(r_s: np.ndarray, p_s: np.ndarray, low: float = 0.2, high: float = 0.5) -> float:
    """The delay for a sensor without a processing lag, where only physiological delays are possible: the one between
    ``low`` and ``high`` at which most R peaks have a pulse within 30 ms."""
    d = np.arange(low, high + 0.001, 0.01)
    return float(d[np.argmax([np.mean(np.abs(p_s[nearest(p_s, r_s + x)] - r_s - x) < 0.03) for x in d])])


def reference_beats(ecg: np.ndarray, r_idx: np.ndarray, fs: float, min_corr: float = 0.85, noise_max: float = 0.45):
    """Check every detected R peak against the recording's own QRS template (ECG only).

    Returns ``(r_s, good, clean)``: beat times in s, moved to the template and refined below one sample; whether each beat
    looks like a QRS complex; and whether each interval is free of other QRS-sized deflections. A beat is added only where
    one is clearly missing in the middle of a double interval.
    """
    y = sosfiltfilt(butter(3, [5, 30], "bandpass", fs=fs, output="sos"), np.nan_to_num(np.asarray(ecg, float)))
    h = int(0.06 * fs)
    R = np.asarray(r_idx, int)
    R = R[(R - h >= 0) & (R + h < len(y))]
    if len(R) < 30:
        return R / fs, np.zeros(len(R), bool), np.zeros(max(len(R) - 1, 0), bool)
    W = np.array([y[r - h:r + h + 1] for r in R])
    T = np.median(W, 0)
    for _ in range(3):                                           # template: median of the beats that agree with it best
        a, b = W - W.mean(1, keepdims=True), T - T.mean()
        c = a @ b / (np.linalg.norm(a, axis=1) * np.linalg.norm(b) + 1e-12)
        T = np.median(W[c > np.quantile(c, 0.4)], 0)
    b = T - T.mean()
    nT, n = np.linalg.norm(b), len(b)
    m = np.convolve(y, np.ones(n) / n, "same")
    v = np.sqrt(np.maximum(np.convolve(y**2, np.ones(n), "same") - n * m**2, 1e-12))
    ncc, amp = np.convolve(y, b[::-1], "same") / (v * nT), v / nT
    k = int(0.12 * fs)
    out, good = [], []
    for r in R:                                                  # move each mark to the best position within 120 ms
        lo, hi = max(r - k, 0), min(r + k + 1, len(y))
        s = ncc[lo:hi] * ((amp[lo:hi] > 0.4) & (amp[lo:hi] < 2.5))
        out.append(lo + int(np.argmax(s)) if s.max() >= min_corr else r)
        good.append(s.max() >= min_corr)
    out, good = np.array(out), np.array(good)
    o = np.argsort(out, kind="stable")
    out, good = out[o], good[o]
    keep = np.r_[True, np.diff(out) > 0.25 * fs]
    out, good = out[keep], good[keep]
    d = np.diff(out)
    pair = good[1:] & good[:-1]
    med = np.median(d[pair]) if pair.sum() > 10 else np.median(d)
    add = []
    for i in np.flatnonzero(pair & (d > 1.6 * med) & (d < 2.5 * med)):
        lo, hi = out[i] + int(0.35 * d[i]), out[i] + int(0.65 * d[i])
        q = lo + int(np.argmax(ncc[lo:hi]))
        if ncc[q] >= 0.93 and 0.6 < amp[q] < 1.6:
            add.append(q)
    if add:
        out, good = np.r_[out, add], np.r_[good, np.ones(len(add), bool)]
        o = np.argsort(out)
        out, good = out[o], good[o]
    env, top, p0 = np.abs(y), np.abs(T).max(), int(0.08 * fs)
    rest = np.array([env[i + p0:max(j - p0, i + p0 + 1)].max() / top for i, j in zip(out[:-1], out[1:])])
    pair = good[1:] & good[:-1]
    base = np.median(rest[pair]) if pair.sum() > 10 else np.median(rest)
    clean = (rest < max(noise_max, 1.6 * base)) & pair           # a tall T wave raises the recording's own baseline
    up = 1 if np.median(y[out[good]]) > 0 else -1                # refine to the top of the filtered R wave
    q = np.array([max(r - 10, 1) + int(np.argmax(up * y[max(r - 10, 1):r + 11])) for r in out])
    t = subsample_peak(up * y, q) / fs
    return np.where(np.abs(t - out / fs) < 0.02, t, out / fs), good, clean


def qrs_similarity(ecg: np.ndarray, r_s: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Correlation of each QRS complex (1-40 Hz) with the recording's template, and its amplitude relative to the median.
    The paper uses beats with a correlation of at least 0.9 and 0.5 to 2 times the amplitude."""
    y = sosfiltfilt(butter(3, [1, 40], "bandpass", fs=fs, output="sos"), np.nan_to_num(np.asarray(ecg, float)))
    k = np.round(np.asarray(r_s) * fs).astype(int)
    h, edge = int(0.05 * fs), int(0.05 * fs) + int(0.25 * fs)
    ok = (k > edge) & (k < len(y) - edge)
    S = np.zeros((len(k), 2 * h + 1))
    if ok.any():
        S[ok] = np.array([y[q - h:q + h + 1] for q in k[ok]])
    S -= S.mean(1, keepdims=True)
    U = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
    t = np.median(U[ok], 0)
    for _ in range(3):
        c = U @ t / (np.linalg.norm(t) + 1e-9)
        g = ok & (c >= np.percentile(c[ok], 40))
        t = np.median(U[g], 0)
    amp = S @ t / (t @ t)
    return U @ t / (np.linalg.norm(t) + 1e-9), amp / np.median(amp[g])


# ------------------------------------------------------------------ devices with separate clocks (PPG-DaLiA)
_GRID = np.round(np.arange(-1, 4.501, 0.05), 2)


def drifting_offset(r_s: np.ndarray, p_s: np.ndarray, step_s: float = 60.0, penalty: float = 1.2) -> tuple[np.ndarray, np.ndarray]:
    """Pulse-behind-heartbeat offset of every minute when the two devices drift: the smooth path through the offsets at
    which the PPG and ECG intervals of each minute correlate best. Returns (minute starts, offsets), both in s."""
    def fast(v):
        return np.clip(v - pd.Series(v).rolling(21, center=True, min_periods=3).median().to_numpy(), -250, 250)

    def minute(a):
        r, p = r_s[(r_s >= a) & (r_s < a + step_s)], p_s[(p_s > a - 3) & (p_s < a + step_s + 6)]
        if len(r) < 25 or len(p) < 25:
            return np.zeros(len(_GRID))
        x, y, s = fast(np.diff(r) * 1000), fast(np.diff(p) * 1000), []
        for d in _GRID:
            j = nearest(p, r + d)
            e = np.abs(p[j] - r - d) < 0.25
            u = e[1:] & e[:-1] & (np.diff(j) == 1)
            c = np.corrcoef(x[u], y[j[:-1][u]])[0, 1] if u.sum() >= 15 else 0.0
            s.append(np.arctanh(np.clip(np.nan_to_num(c), -0.97, 0.97)) * np.sqrt(u.sum() / 3))
        return np.array(s)

    starts = np.arange(0, r_s[-1] - step_s, step_s)
    S = np.array([minute(a) for a in starts])
    cost = penalty * np.abs(_GRID[:, None] - _GRID[None]) / 0.05
    best, back = S[0].copy(), np.zeros(S.shape, int)
    for t in range(1, len(S)):                                   # dynamic programming (Viterbi)
        q = best[None] - cost
        back[t] = q.argmax(1)
        best = q.max(1) + S[t]
    path = [int(best.argmax())]
    for t in range(len(S) - 1, 0, -1):
        path.append(back[t][path[-1]])
    return starts, _GRID[np.array(path[::-1])]


def match_drifting(r_s: np.ndarray, p_s: np.ndarray, tol_s: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one pairs for two devices whose clocks drift apart. The offset of :func:`drifting_offset` is centred on the
    beats themselves (running median over 61 beats, three passes) before ``tol_s`` is applied."""
    starts, off = drifting_offset(r_s, p_s)
    off = np.interp(r_s, starts + 30, off)
    for _ in range(3):
        j = nearest(p_s, r_s + off)
        e = p_s[j] - r_s - off
        e = pd.Series(np.where(np.abs(e) < 0.35, e, np.nan))
        off = off + e.rolling(61, center=True, min_periods=10).median().interpolate(limit_direction="both").fillna(0).to_numpy()
    return match_beats(r_s + off, p_s, 0.0, tol_s)
