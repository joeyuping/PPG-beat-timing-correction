"""Per-beat PPG-only IBI context features.

Every feature is computed from PPG beat times alone, so the same function is
used for training (clean VitalDB cohort) and for inference (PPG-only).

Default model features (5): the IBIs ending at beat ``i`` (prev), starting at
it (next) and one further out on each side (prev2, next2), each centred on the
segment's median IBI, plus the beat's relative position in the segment. An
ablation over 11 feature sets (``benchmarks/benchmark_models.py ablation``)
showed these 5 match or beat the original 21-feature set; centring and the
position term are the parts that matter.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

_BASE = ["prev", "next", "prev2", "next2", "mean_prev_next", "med3_proxy", "diff_prev", "diff_next",
         "asym_next_minus_prev"]
IBI_COLS = [f"raw_{b}_ms" for b in _BASE]
CENTERED_COLS = [f"{c}_centered" for c in IBI_COLS]
TIME_COLS = ["time_frac", "sin_time_1", "cos_time_1"]
ALL_FEATURES = IBI_COLS + CENTERED_COLS + TIME_COLS  # original 21-feature set
FEATURES = ["raw_prev_ms_centered", "raw_next_ms_centered", "raw_prev2_ms_centered", "raw_next2_ms_centered",
            "time_frac"]


def _columns(t: np.ndarray) -> dict[str, np.ndarray]:
    n = len(t)
    ibi = np.diff(t) * 1000.0
    nan1, nan2 = np.full(1, np.nan), np.full(2, np.nan)
    prev = np.r_[nan1, ibi][:n]
    nxt = np.r_[ibi, nan1][:n]
    prev2 = np.r_[nan2, ibi[:-1]][:n]
    next2 = np.r_[ibi[1:], nan2][:n]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        center = np.nanmedian(prev) if n > 1 else np.nan
        local_mean = np.nanmean(np.vstack([prev, nxt]), axis=0)
        local_med3 = np.nanmedian(np.vstack([prev, local_mean, nxt]), axis=0)
    raw = {
        "raw_prev_ms": prev, "raw_next_ms": nxt, "raw_prev2_ms": prev2, "raw_next2_ms": next2,
        "raw_mean_prev_next_ms": local_mean, "raw_med3_proxy_ms": local_med3,
        "raw_diff_prev_ms": prev - prev2, "raw_diff_next_ms": next2 - nxt,
        "raw_asym_next_minus_prev_ms": nxt - prev,
    }
    cols = dict(raw)
    cols.update({f"{k}_centered": v - center for k, v in raw.items()})
    frac = np.linspace(0.0, 1.0, n)
    cols.update({"time_frac": frac, "sin_time_1": np.sin(2 * np.pi * frac), "cos_time_1": np.cos(2 * np.pi * frac)})
    return cols


def ibi_context_features(ppg_times_s: np.ndarray, columns: list[str] | None = None) -> pd.DataFrame:
    """Feature table (one row per beat) for one segment; ``columns`` defaults to all 21."""
    cols = _columns(np.asarray(ppg_times_s, float))
    return pd.DataFrame({c: cols[c] for c in (columns or ALL_FEATURES)})


def feature_matrix(ppg_times_s: np.ndarray, columns: list[str] = FEATURES) -> np.ndarray:
    """Lean numpy path for inference: ``(n_beats, len(columns))`` array."""
    t = np.asarray(ppg_times_s, float)
    n = len(t)
    ibi = np.diff(t) * 1000.0
    center = np.median(ibi) if len(ibi) else np.nan
    c = ibi - center
    nan1, nan2 = np.full(1, np.nan), np.full(2, np.nan)
    fast = {
        "raw_prev_ms_centered": lambda: np.r_[nan1, c][:n],
        "raw_next_ms_centered": lambda: np.r_[c, nan1][:n],
        "raw_prev2_ms_centered": lambda: np.r_[nan2, c[:-1]][:n],
        "raw_next2_ms_centered": lambda: np.r_[c[1:], nan2][:n],
        "time_frac": lambda: np.linspace(0.0, 1.0, n),
    }
    if all(k in fast for k in columns):
        return np.column_stack([fast[k]() for k in columns])
    return ibi_context_features(t, columns).to_numpy(float)
