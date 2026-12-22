"""Inter-beat-interval (IBI) artifact cleaning and smoothing.

All IBIs are in milliseconds. NaN marks a removed/unknown interval.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PHYS_MIN_IBI_MS = 250.0
PHYS_MAX_IBI_MS = 2000.0


def _windows(x: np.ndarray, window: int) -> np.ndarray:
    """(n, window) centred windows of x, NaN beyond the ends (a truncated window at the edges)."""
    half = window // 2
    pad = np.concatenate([np.full(half, np.nan), x, np.full(window - 1 - half, np.nan)])
    return np.lib.stride_tricks.sliding_window_view(pad, window)


def _row_nanmedian(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median of the finite entries of each row (NaN if none) and the number of finite entries.

    Same value as np.median of the row's finite entries: the middle element, or the mean of the two middle ones."""
    s = np.sort(w, axis=1)                                   # NaN sorts last
    k = np.isfinite(w).sum(axis=1)
    rows = np.arange(len(w))
    lo, hi = np.maximum(k - 1, 0) // 2, np.maximum(k, 1) // 2
    with np.errstate(invalid="ignore"):
        med = (s[rows, lo] + s[rows, hi]) / 2
    med[k == 0] = np.nan
    return med, k


def rolling_nanmedian(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.full(0, np.nan)
    return _row_nanmedian(_windows(x, window))[0]


def robust_local_sigma(resid: np.ndarray, window: int) -> np.ndarray:
    """Rolling 1.4826*MAD of residuals, falling back to the global MAD."""
    resid = np.asarray(resid, float)
    out = np.full(len(resid), np.nan)
    if len(resid):
        w = _windows(resid, window)
        med, k = _row_nanmedian(w)
        mad, _ = _row_nanmedian(np.abs(w - med[:, None]))
        ok = k >= 4
        out[ok] = np.maximum(1.4826 * mad[ok], 1e-6)
    ok = np.isfinite(out)
    if not ok.all():
        vals = resid[np.isfinite(resid)]
        if len(vals):
            med = np.median(vals)
            out[~ok] = max(1.4826 * np.median(np.abs(vals - med)), 1e-6)
        else:
            out[~ok] = 1.0
    return out


def isolated_reversal_mask(x: np.ndarray, keep: np.ndarray, min_jump_ms: float = 120.0) -> np.ndarray:
    """Flag single-beat impulses whose two neighbours agree with each other."""
    x = np.asarray(x, float)
    bad = np.zeros(len(x), dtype=bool)
    if len(x) < 3:
        return bad
    keep = np.asarray(keep, bool)
    a, b, c = x[:-2], x[1:-1], x[2:]
    ok = keep[:-2] & keep[1:-1] & keep[2:] & np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    with np.errstate(invalid="ignore"):
        local = (a + c) / 2
        hit = (np.abs(c - a) < np.maximum(80.0, 0.18 * local)) & (np.abs(b - 0.5 * (a + c)) > np.maximum(min_jump_ms, 0.22 * local))
    bad[1:-1] = ok & hit
    return bad


def clean_ibi_nan(ibi_ms: np.ndarray, window: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Remove artifact intervals.

    Three rules: physiological range (250-2000 ms), a Hampel-style rolling
    median test with threshold ``max(90 ms, 5*sigma, 0.22*local_median)``, and
    an isolated-reversal (one-beat impulse) test.

    Returns ``(cleaned, keep)`` where removed intervals are NaN in ``cleaned``.
    """
    x = np.asarray(ibi_ms, float)
    finite = np.isfinite(x)
    phys_keep = finite & (x >= PHYS_MIN_IBI_MS) & (x <= PHYS_MAX_IBI_MS)
    x_for_med = x.copy()
    x_for_med[~phys_keep] = np.nan
    med = rolling_nanmedian(x_for_med, window)
    resid = x - med
    sigma = robust_local_sigma(resid, window)
    fallback_med = np.nanmedian(x_for_med) if np.isfinite(x_for_med).any() else 800.0
    threshold = np.maximum.reduce([
        np.full(len(x), 90.0),
        5.0 * sigma,
        0.22 * np.where(np.isfinite(med), med, fallback_med),
    ])
    hampel_bad = phys_keep & np.isfinite(resid) & (np.abs(resid) > threshold)
    keep_stage = phys_keep & ~hampel_bad
    reversal_bad = isolated_reversal_mask(x, keep_stage)
    keep = keep_stage & ~reversal_bad
    cleaned = x.copy()
    cleaned[~keep] = np.nan
    return cleaned, keep


def interp_internal_nans(x: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaNs (edges are held at the nearest valid value)."""
    x = np.asarray(x, float).copy()
    idx = np.arange(len(x))
    good = np.isfinite(x)
    if good.sum() == 0:
        return x
    if good.sum() == 1:
        x[~good] = x[good][0]
        return x
    x[~good] = np.interp(idx[~good], idx[good], x[good])
    return x


def centered_med3(x: np.ndarray) -> np.ndarray:
    s = pd.Series(x, dtype="float64")
    return s.rolling(3, center=True, min_periods=1).median().to_numpy(float)


def adaptive_med3(x: np.ndarray, low_ms: float = 4.0, high_ms: float = 18.0) -> np.ndarray:
    """Adaptive centred median-3 smoother (``median3_adaptive_4_18ms``).

    An interval is left untouched if it is within ``low_ms`` of its local
    3-point median, fully replaced by the median beyond ``high_ms``, and
    linearly blended in between.
    """
    x = np.asarray(x, float)
    m = centered_med3(x)
    dev = np.abs(x - m)
    alpha = np.clip((dev - low_ms) / (high_ms - low_ms), 0.0, 1.0)
    return (1.0 - alpha) * x + alpha * m


def clean_ibi(ibi_ms: np.ndarray) -> np.ndarray:
    """Artifact-clean and interpolate removed intervals; no smoothing."""
    cleaned, _ = clean_ibi_nan(ibi_ms)
    return interp_internal_nans(cleaned)


def clean_and_smooth_ibi(ibi_ms: np.ndarray, low_ms: float = 4.0, high_ms: float = 18.0) -> np.ndarray:
    """Artifact-clean, interpolate removed intervals, then adaptive median-3."""
    return adaptive_med3(clean_ibi(ibi_ms), low_ms, high_ms)


POST_MODES = ("none", "clean", "median3")


def postprocess_ibi(ibi_ms: np.ndarray, post: str = "clean") -> np.ndarray:
    """IBI post-processing after correction: ``none``, ``clean`` (artifact cleaning only) or ``median3``
    (cleaning, then adaptive median-3)."""
    if post == "none":
        return np.asarray(ibi_ms, float)
    if post == "clean":
        return clean_ibi(ibi_ms)
    if post == "median3":
        return clean_and_smooth_ibi(ibi_ms)
    raise ValueError(f"post must be one of {POST_MODES}, got {post!r}")


def times_from_ibi(t0_s: float, ibi_ms: np.ndarray) -> np.ndarray:
    """Rebuild beat times from a first beat time and a sequence of IBIs."""
    return np.r_[t0_s, t0_s + np.cumsum(np.asarray(ibi_ms, float)) / 1000.0]
