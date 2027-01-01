"""Pulse shape and pulse-train cleaning, from the PPG alone.

For every systolic peak: foot, half-height point, steepest upstroke, amplitude, width. Six measures per pulse enter the
models (:data:`SHAPE`), each as the deviation from its 31-beat running median.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from .detection import bandpass, fill_nans
from .pairing import subsample_peak

SHAPE = ("half", "slope", "foot", "log_amplitude", "width", "baseline")   # first three: ms relative to the peak
LANDMARKS = ("peak", "half", "slope", "foot", "amp", "rise", "base", "width")


def polarity(ppg: np.ndarray, fs: float) -> str:
    """Orientation in which the band-passed PPG is positively skewed (sharp systolic peaks up)."""
    from scipy.stats import skew

    y = bandpass(ppg, 0.5, 8.0, fs)
    return "as_recorded" if skew(y[np.isfinite(y)]) > 0 else "inverted"


def pulse_landmarks(ppg: np.ndarray, peaks: np.ndarray, fs: float, inverted: bool = False) -> dict[str, np.ndarray]:
    """Landmarks of each pulse on the 12-Hz low-passed PPG (NaN where the pulse has no usable upstroke).

    ``peak, half, slope, foot``: times in s (half: half height on the upstroke; slope: steepest point; foot: where the
    tangent there meets the level of the minimum before the peak); ``amp, base``: foot-to-peak height and foot level in PPG
    units; ``rise, width``: foot-to-peak time and width at half height in s.
    """
    y = sosfiltfilt(butter(3, 12, "low", fs=fs, output="sos"), fill_nans(ppg) * (-1 if inverted else 1))
    dy = np.gradient(y) * fs
    n = len(peaks)
    o = {k: np.full(n, np.nan) for k in LANDMARKS}
    if n < 2:
        return o
    ib = np.r_[np.median(np.diff(peaks)), np.diff(peaks)]
    w = int(0.06 * fs)
    for k, p in enumerate(peaks):
        lo = max(int(p - min(0.55 * fs, 0.75 * ib[k])), 1)
        a, b = max(p - w, 1), min(p + w + 1, len(y) - 1)
        if p - lo < 0.04 * fs or b - a < 0.01 * fs:
            continue
        pk = a + int(np.argmax(y[a:b]))
        if pk <= lo + 0.01 * fs:
            continue
        f = lo + int(np.argmin(y[lo:pk]))
        if pk - f < 0.02 * fs:
            continue
        m = f + int(np.argmax(dy[f:pk]))
        amp = y[pk] - y[f]
        if amp <= 0 or dy[m] <= 0 or m < 2 or m > len(y) - 3:
            continue
        ms = subsample_peak(dy, m)
        level = np.interp(ms, [m - 1, m, m + 1], y[m - 1:m + 2])
        half = y[f] + amp / 2
        up = f + np.flatnonzero((y[f:pk] < half) & (y[f + 1:pk + 1] >= half))
        if len(up):
            c = up[-1]
            o["half"][k] = (c + (half - y[c]) / (y[c + 1] - y[c])) / fs
        down = pk + np.flatnonzero(y[pk:min(pk + int(0.6 * fs), len(y))] < half)
        o["peak"][k] = subsample_peak(y, pk) / fs
        o["slope"][k] = ms / fs
        o["foot"][k] = (ms - (level - y[f]) / dy[m] * fs) / fs
        o["width"][k] = down[0] / fs - o["half"][k] if len(down) else np.nan
        o["amp"][k], o["rise"][k], o["base"][k] = amp, (pk - f) / fs, y[f]
    return o


def edit_intervals(ibi_ms: np.ndarray, tol=0.20, tol_lo=0.10, nsig=4.0, k=11, k_scale=91) -> np.ndarray:
    """NaN for intervals outside 300-2000 ms, more than ``tol`` from the centred k-interval median, or more than ``tol_lo``
    from it and beyond ``nsig`` robust local SDs. The same rule for ECG and PPG."""
    x = np.asarray(ibi_ms, float).copy()
    ok = np.isfinite(x) & (x >= 300) & (x <= 2000)
    med = pd.Series(np.where(ok, x, np.nan)).rolling(k, center=True, min_periods=3).median().to_numpy()
    dev = np.abs(x - med)
    s = 1.4826 * pd.Series(np.where(ok, dev, np.nan)).rolling(k_scale, center=True, min_periods=11).median().to_numpy()
    x[~ok | (dev > tol * med) | ((dev > tol_lo * med) & (dev > nsig * s))] = np.nan
    return x


def running_median(x: np.ndarray, window: int = 61, min_periods: int = 10) -> np.ndarray:
    return pd.Series(x).rolling(window, center=True, min_periods=min_periods).median().to_numpy()


def spurious_pulses(t_s: np.ndarray, amp: np.ndarray) -> np.ndarray:
    """True for a pulse that splits one normal interval into two short ones and is lower than its neighbours."""
    keep = np.ones(len(t_s), bool)
    amp = np.nan_to_num(amp, nan=0.0)
    for _ in range(4):
        idx = np.flatnonzero(keep)
        if len(idx) < 30:
            break
        ib, a = np.diff(t_s[idx]), amp[idx]
        med = pd.Series(np.where(ib > 0.6 * np.median(ib), ib, np.nan)).rolling(31, center=True, min_periods=5).median()
        med = med.interpolate(limit_direction="both").to_numpy()[1:]
        level = pd.Series(a).rolling(15, center=True, min_periods=3).median().to_numpy()
        left, right = ib[:-1], ib[1:]
        hit = ((np.minimum(left, right) < 0.75 * med) & (left + right > 0.75 * med) & (left + right < 1.3 * med)
               & (a[1:-1] < 0.8 * np.maximum(np.maximum(a[:-2], a[2:]), level[1:-1])))
        cand = sorted((a[k] / level[k] if level[k] > 0 else 0, k) for k in np.flatnonzero(hit) + 1)
        if not cand:
            break
        drop = set()
        for _, k in cand:                                        # lowest first; never two neighbours in one pass
            if k - 1 not in drop and k + 1 not in drop:
                drop.add(k)
        keep[idx[list(drop)]] = False
    return ~keep


@dataclass
class PulseTrain:
    """One recording (about five minutes) as the models see it."""
    times_s: np.ndarray        # pulse times (peaks unless another timing point was chosen), spurious ones removed
    ok: np.ndarray             # per interval: usable
    shape: np.ndarray          # (n, 6) deviations of SHAPE from their running medians
    descriptors: np.ndarray    # (12,) shape statistics of the recording (NaN where undefined)
    kept: np.ndarray           # index of each remaining pulse among the detected ones

    @property
    def continuous_s(self) -> np.ndarray:
        """Beat times rebuilt from the usable intervals, the others interpolated: the input of every model."""
        x = np.where(self.ok, np.diff(self.times_s) * 1000, np.nan)
        return np.r_[0, np.cumsum(pd.Series(x).interpolate(limit_direction="both").to_numpy())] / 1000


def _spread(v):
    v = v[np.isfinite(v)] if np.isfinite(v).sum() > 10 else None
    return np.nan if v is None else max(1.4826 * np.median(np.abs(v - np.median(v))), 1e-6)


def _rank_corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 20:
        return 0.0
    return float(np.nan_to_num(np.corrcoef(pd.Series(a[m]).rank(), pd.Series(b[m]).rank())[0, 1]))


def pulse_train(t_s: np.ndarray, landmarks: dict[str, np.ndarray], valid: np.ndarray | None = None,
                min_intervals: int = 60, timing_point: str = "peak") -> PulseTrain | None:
    """Clean a pulse train and measure its shape; ``None`` if fewer than ``min_intervals`` intervals are usable.

    ``valid`` (optional, per pulse): False for pulses that a signal-quality check rejected.
    ``timing_point``: what counts as the time of a pulse: the detected "peak", or "half", "slope" or "foot".
    """
    t_s = np.asarray(t_s, float)
    valid = np.isfinite(landmarks["slope"]) if valid is None else np.asarray(valid, bool)
    kept = np.flatnonzero(~spurious_pulses(t_s, landmarks["amp"]))
    if timing_point != "peak":
        point = np.asarray(landmarks[timing_point], float)
        valid = valid & np.isfinite(point)
        t_s = np.where(np.isfinite(point), point, t_s)
    P, valid, L = t_s[kept], valid[kept], {k: np.asarray(v, float)[kept] for k, v in landmarks.items()}
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        raw = [(L[k] - L["peak"]) * 1000 for k in ("half", "slope", "foot")]
        raw += [np.log(np.maximum(L["amp"], 1e-9)), L["width"] * 1000, L["base"] / np.nanmedian(L["amp"][valid])]
        raw = [np.where(valid, o, np.nan) for o in raw]
        x = np.diff(P) * 1000
        e = edit_intervals(np.where(valid[1:] & valid[:-1], x, np.nan))
        ok = np.isfinite(e)
        if ok.sum() < min_intervals:
            return None
        x_ok = np.where(ok, x, np.nan)
        dx = np.where(ok[1:] & ok[:-1], np.diff(e), np.nan)
        z = [np.log(_spread(np.diff(o))) for o in raw]
        z += [np.log(_spread(np.diff(np.where(ok, np.diff(L[k]) * 1000, np.nan))) / _spread(dx)) for k in ("half", "slope")]
        z += [np.nanmedian(L["rise"][valid]), np.nanmedian(L["width"][valid]),
              _rank_corr(x_ok, np.diff(raw[0])), _rank_corr(x_ok, np.diff(raw[3]))]
        shape = []
        for o in raw:
            v = o - running_median(o, 31, 8)
            s = _spread(v)
            shape.append(np.nan_to_num(np.clip(v, -6 * s, 6 * s)) if np.isfinite(s) else np.zeros(len(P)))
    return PulseTrain(P, ok, np.array(shape).T, np.array(z, float), kept)
